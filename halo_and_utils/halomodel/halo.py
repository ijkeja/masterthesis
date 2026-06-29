from colossus.cosmology import cosmology as col_cosmo
from colossus.lss import mass_function, bias
from colossus.halo import concentration
from colossus.halo import mass_defs

import numpy as np
from scipy.special import sici

# From own modules
from .config import h
from .cosmology import rho_crit

# -- Colossus functions --------------------------------------------------

# Define cosmology (this one is the same as manual values before)
col_cosmo_planck = col_cosmo.setCosmology('planck18')

# Halo mass function (Tinker et al. 2008)
def dndlnM(M, z, mdef='200c'):
    """
    dn/dlnM in (1/Mpc)^3
    """
    M = np.atleast_1d(np.asarray(M, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))
    
    M_h = M * h  # convert to Msun/h

    # As we are doing grids, we need a loop
    hmf_arr = np.zeros((M.size, z.size))
    for i, z_i in enumerate(z):
        hmf_arr[:, i] = mass_function.massFunction(M_h, z_i, mdef=mdef, model='tinker08', q_out='dndlnM')
    return hmf_arr * h**3 # convert to (1/Mpc)^3

# Linear halo bias (Tinker et al. 2010)
def bhalo(M, z, mdef='200c'):
    """
    Tinker10 halo bias (no units)
    """
    M = np.atleast_1d(np.asarray(M, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))

    M_h = M * h  # convert to Msun/h

    # Again grids
    bias_arr = np.zeros((M.size, z.size))
    for i, z_i in enumerate(z):
        bias_arr[:, i] = bias.haloBias(M_h, z_i, mdef=mdef, model='tinker10')
    return bias_arr

# Concentration (Duffy et al. 2008)
def c_delta_c(M, z, mdef='200c'):
    """
    Concentration from Colossus (no units)
    """
    M_h = M * h  # convert to Msun/h
    return concentration.concentration(M_h, mdef, z, model='duffy08')

# Mass definition conversion from M200c to M500c using Colossus
def convert_M200c_to_M500c(M200c, z):
    M200c_h = M200c * h # (NM,)

    NM = len(M200c)
    Nz = len(z)

    M500c_h_grid = np.zeros((NM, Nz))
    r500c_kpch_grid = np.zeros((NM, Nz))
    c500c_grid = np.zeros((NM, Nz))
    c200c_grid = np.zeros((NM, Nz))

    for i, zi in enumerate(z):
        c200c_val = c_delta_c(M200c_h, zi) # (NM,)
        M500c_h, R500c_kpch, c500c_val = mass_defs.changeMassDefinition(M200c_h, c200c_val, zi, '200c', '500c')
        
        M500c_h_grid[:, i] = M500c_h
        r500c_kpch_grid[:, i] = R500c_kpch
        c500c_grid[:, i] = c500c_val
        c200c_grid[:, i] = c200c_val
    return M500c_h_grid/h, r500c_kpch_grid / (h * 1e3), c500c_grid, c200c_grid

# r_delta_c 
def r_delta_c(M, z, Delta=200):
    """
    Radius R_Delta,c for mass M_Delta,c at redshift z.

    Parameters
    ----------
    M : array-like
        Halo mass in Msun. Can be shape (NM,), (NM, Nz), etc.
    z : array-like
        Redshift array, shape (Nz,).
    Delta : float
        Overdensity w.r.t. critical density.

    Returns
    -------
    R : ndarray
        Radius with shape broadcast from M and z.
        If M is (NM,) and z is (Nz,), returns (NM, Nz).
        If M is already (NM, Nz), returns (NM, Nz).
    """
    M = np.asarray(M, dtype=float)
    z = np.asarray(z, dtype=float)

    rho_c = rho_crit(z)  # shape (Nz,)

    if M.ndim == 1:
        M = M[:, None]       # (NM, 1), so it broadcasts with z

    return (3 * M / (4 * np.pi * Delta * rho_c[None, :]))**(1/3)

# Fourier transform u_NFW (taken to be general, leaveing out lambda_nfw)

# Check this tomorrow, but actually you would want every function here with no loops
# Then with precomputing you loop over z (M can stay as a grid)

# def u_NFW(M_arr, z, k):
#     """
#     NFW Fourier profile for a mass array at one redshift and one k.

#     Parameters
#     ----------
#     M_arr : array, shape (NM,)
#     z : float
#     k : float

#     Returns
#     -------
#     u : array, shape (NM,)
#     """
#     M_arr = np.asarray(M_arr, dtype=float) # (NM,)

#     c = np.asarray(c_delta_c(M_arr, z), dtype=float).squeeze()          # (NM,)
#     r_200c = np.asarray(r_delta_c(M_arr, z, Delta=200), dtype=float).squeeze()  # (NM,)

#     rs = r_200c / c # (NM,)
#     mu = k * rs # (NM,)

#     prefac = 1.0 / (np.log(1.0 + c) - c / (1.0 + c)) # (NM,)
#     c_mu = mu * (1.0 + c) # (NM,)

#     Si_mu, Ci_mu = sici(mu)
#     Si_cmu, Ci_cmu = sici(c_mu)

#     u = prefac * (
#         np.sin(mu) * (Si_cmu - Si_mu)
#         + np.cos(mu) * (Ci_cmu - Ci_mu)
#         - np.sin(c * mu) / (mu * (1.0 + c))
#     )

#     return u

def u_NFW(M_arr, z_arr, k_arr):
    out = np.zeros((len(M_arr), len(z_arr))) # (NM, Nz)

    for j, z in enumerate(z_arr):
        M = M_arr # (NM,)
        k = k_arr[j] # scalar

        c = c_delta_c(M, z) # (NM,)
        r = r_delta_c(M, z, Delta=200)[:,0] # (NM,)
        rs = r / c # (NM,)
        mu = k * rs # (NM,)

        prefac = 1.0 / (np.log(1.0 + c) - c / (1.0 + c)) # (NM,)
        mu_c = mu * (1.0 + c) # (NM,)

        Si_mu, Ci_mu = sici(mu)
        Si_muc, Ci_muc = sici(mu_c)

        out[:, j] = prefac * (
            np.sin(mu) * (Si_muc - Si_mu)
            + np.cos(mu) * (Ci_muc - Ci_mu)
            - np.sin(c * mu) / (mu * (1.0 + c))
        )

    return out

# Can you do the above formula but including lambda_nfw=1.80
# def u_NFW(M_arr, z_arr, k_arr, lambda_nfw=1.80):
#     out = np.zeros((len(M_arr), len(z_arr))) # (NM, Nz)

#     for j, z in enumerate(z_arr):
#         M = M_arr # (NM,)
#         k = k_arr[j] # scalar

#         c = c_delta_c(M, z) # (NM,)
#         r = r_delta_c(M, z, Delta=200)[:,0] # (NM,)
#         rs = r / c # (NM,)
#         mu = k * rs # (NM,)

#         prefac = 1.0 / (np.log(1.0 + c) - c / (1.0 + c)) # (NM,)
#         mu_c = mu * (1.0 + c) # (NM,)

#         Si_mu, Ci_mu = sici(mu)
#         Si_muc, Ci_muc = sici(mu_c)

#         out[:, j] = prefac * (
#             np.sin(mu) * (Si_muc - Si_mu)
#             + np.cos(mu) * (Ci_muc - Ci_mu)
#             - lambda_nfw * np.sin(c * mu) / (mu * (1.0 + c))
#         )

#     return out