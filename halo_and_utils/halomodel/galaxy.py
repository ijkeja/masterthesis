import numpy as np

from scipy.interpolate import PchipInterpolator
from scipy.special import erf
from scipy import integrate

# From own modules
from .config import dNdz_path_blue, HOD_PARS_BLUE
from .config import c_kms, M_arr, lnM_arr
from .cosmology import chi, H

from .halo import dndlnM

# -- Galaxy redshift distribution ------------------------------------------------
dNdz_galaxy_path = dNdz_path_blue
dNdz_galaxy_data = np.loadtxt(dNdz_galaxy_path)
z_dNdz = dNdz_galaxy_data[:, 0]
dNdz = dNdz_galaxy_data[:, 1]

# Interpolate dN/dz function
dNdz_galaxy_interp = PchipInterpolator(z_dNdz, dNdz)

# Normalize dN/dz to obtain n(z)
z_grid_galaxy = np.linspace(1e-6, 4.0, 10000)
nz_galaxy = dNdz_galaxy_interp(z_grid_galaxy)/np.trapezoid(dNdz_galaxy_interp(z_grid_galaxy), z_grid_galaxy)
nz_galaxy_pchip = PchipInterpolator(z_grid_galaxy, nz_galaxy, extrapolate=False)

def nz_galaxy_interp(z):
    y = nz_galaxy_pchip(z)
    return np.where(np.isfinite(y), y, 0.0)

# -- HOD model -------------------------------------------------------------------
M0 = 0.0

def N_cen(M, sigma_logM, M_min_HOD):
    return 0.5 * (1 + erf((np.log10(M) - np.log10(M_min_HOD)) / sigma_logM))

def N_sat(M, alpha_s, M1_prime, sigma_logM, M_min_HOD):
    return N_cen(M, sigma_logM, M_min_HOD) * ((M - M0 )/ M1_prime)**alpha_s

# Galaxy kernel
def W_g(z):
    return H(z)/c_kms * 1/chi(z)**2 * nz_galaxy_interp(z)

# Mean number density of galaxies
def nbar_g(z, sigma_logM, alpha_s, M_min_HOD, M1_prime, M_arr=M_arr, lnM_arr=lnM_arr):
    z = np.atleast_1d(np.asarray(z, dtype=float))
    dn_dlnM_arr = dndlnM(M_arr, z)  # (NM, Nz)
    N_g_arr = N_cen(M_arr, sigma_logM, M_min_HOD) + N_sat(M_arr, alpha_s, M1_prime, sigma_logM, M_min_HOD)  # (NM,)

    integrand = dn_dlnM_arr * N_g_arr[:, None]  # (NM, Nz)
    nbar = integrate.simpson(integrand, x=lnM_arr, axis=0)  # (Nz,)

    return nbar[0] if nbar.size == 1 else nbar