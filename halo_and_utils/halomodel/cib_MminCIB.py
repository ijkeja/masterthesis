
from astropy.io import fits
from scipy.interpolate import interp1d
import numpy as np
from scipy import integrate
from scipy.special import erf

# From own modules
from .config import z_arr, freq100, Kc, Om_m, Om_b
from .cosmology import E

"""
Yan without the z-dependent mass parameters
As compared to Abhi: different sigma_M, no magic fsub
"""

# -- CIB model ----------------------------------------------------------
# Sigma Mh
def sigma_Mh(z, tau, sigmaMh0, zc):
    return sigmaMh0 * (1 - tau / zc * np.maximum(0, zc - z))

# Eta
def eta(Mh, z, Meff, eta_max, sigmaMh0, tau, zc):
    Mh = np.atleast_1d(np.asarray(Mh, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))
    log_Mh = np.log(Mh) # (NM,)
    log_Meff = np.log(Meff) # scalar

    # Additional condition
    sigma = np.where(Mh[:, None] < Meff, sigmaMh0, sigma_Mh(z, tau, sigmaMh0, zc)[None, :])

    return eta_max * np.exp(-0.5 * ((log_Mh[:, None] - log_Meff) / sigma)**2) # (NM, Nz)

# -- Additional CIB parameter M_min_HOD_IR -----------------
def N_cenCIB(M, sigma_logM, M_min_CIB):
    return 0.5 * (1 + erf((np.log10(M) - np.log10(M_min_CIB)) / sigma_logM))

# BAR
Mmean_prefac = 46.1 # in Msun/yr
def BAR(Mh, z):
    Mh = np.atleast_1d(np.asarray(Mh, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))
    return Mmean_prefac * (Mh[:, None] / 1e12)**(1.1) * (1 + 1.11 * z[None, :]) * E(z)[None, :] * Om_b / Om_m # (NM, Nz)

# SFR
def SFR(Mh, z, Meff, eta_max, sigmaMh0, tau, zc):
    return eta(Mh, z, Meff, eta_max, sigmaMh0, tau, zc) * BAR(Mh, z) # (NM, Nz)

# SED — path resolved relative to this file so the repo is self-contained
import os as _os
import sys as _sys
_REPO_ROOT = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")
_sys.path.insert(0, _REPO_ROOT)
import paths as _paths
planck_snu_path = _paths.SNU_PATH

def load_planck_seds(z_grid, file_path=None):
    if file_path is None:
        file_path = planck_snu_path
    """
    Load bandpass-filtered Planck HFI SEDs and interpolate to *z_grid*.

    The SEDs are Béthermin et al. galaxy SED templates convolved with
    Planck HFI bandpasses.

    Parameters
    ----------
    z_grid : array_like
        Redshift grid to interpolate onto.

    Returns
    -------
    snu : ndarray, shape (6, n_z)
        Effective SED in Jy/L_sun for 6 Planck channels
        (100, 143, 217, 353, 545, 857 GHz). The 7th channel (3000/IRAS)
        is dropped.
    """
    path = file_path
    with fits.open(path) as hdulist:
        snu_eff = hdulist[0].data   # (7, 210) — 7 freqs × 210 redshifts
        redshifts = hdulist[1].data  # (210,)

    # Interpolate each frequency to z_grid
    f_interp = interp1d(redshifts, snu_eff, kind='linear',
                        bounds_error=False, fill_value='extrapolate')
    snu = f_interp(z_grid)

    # Drop 5th, 6th and 7th frequency (IRAS 3000 GHz, 545, 857))
    return snu[:4, :]
# Not Snu_eff can actually be taken out of the integrals

# Central emissivity (without the chi and a factors)
def dj_central(Mh, z, planck_sed, Meff, eta_max, sigmaMh0, tau, zc, sigma_logM, M_min_CIB):
    SFR_arr = SFR(Mh, z, Meff, eta_max, sigmaMh0, tau, zc) # (NM, Nz)
    NcenCIB_arr = N_cenCIB(Mh, sigma_logM, M_min_CIB) # (NM,)
    SFRc = SFR_arr * NcenCIB_arr[:, None]
    Snu_eff = planck_sed # (Nz,)
    return SFRc/Kc * Snu_eff[None, :] # (NM, Nz)

# Satellite emissivity (without the chi and a factors)
def dNdlnMsubh(M_host, Msubh):
    M_host = np.atleast_1d(np.asarray(M_host, dtype=float))[:, None]
    Msubh = np.atleast_1d(np.asarray(Msubh, dtype=float))[None, :]

    ratio = Msubh / M_host
    return np.squeeze(0.30 * ratio**(-0.7) * np.exp(-9.9 * ratio**2.5))

def dj_sub(Mh, z, planck_sed, Meff, eta_max, sigmaMh0, tau, zc):
    M = np.atleast_1d(np.asarray(Mh, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))

    djsub = np.zeros((M.size, z.size))
    for i, M_host in enumerate(M):
        # Subhalo masses from 1e5 to M_host
        sub_mmin, sub_mmax, n_sub = 1e5, M_host, 100
        sub_m_arr = np.logspace(np.log10(sub_mmin), np.log10(sub_mmax), n_sub)
        sub_lnm_arr = np.log(sub_m_arr)

        # option 1
        SFR_1 = SFR(sub_m_arr, z, Meff, eta_max, sigmaMh0, tau, zc) # (n_sub, Nz)
        # option 2
        SFRparent = SFR(M_host, z, Meff, eta_max, sigmaMh0, tau, zc) # (1, Nz)
        SFRsub = SFRparent * (sub_m_arr[:, None] / M_host) # (n_sub, Nz)
        # pick minimum
        SFR_final = np.minimum(SFR_1, SFRsub) # (n_sub, Nz)

        sub_hmf = dNdlnMsubh(M_host, sub_m_arr) # (n_sub,)

        integrand = sub_hmf[:, None] * SFR_final # (n_sub, Nz)
        integral = integrate.simpson(integrand, x=sub_lnm_arr, axis=0) # (Nz,)
    
        Snu_eff = planck_sed
        djsub[i, :] = integral / Kc * Snu_eff
    return djsub
