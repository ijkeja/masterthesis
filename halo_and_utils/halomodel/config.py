import os
import sys
import numpy as np

_HERE      = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.join(_HERE, "..", "..")
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import scipy.constants as const

# -- General ------------------------------------------------------------
freq100, freq143, freq217, freq353 = 0, 1, 2, 3

# -- Physical constants -------------------------------------------------
Kc = 1.0e-10 # Kennicut constant [Msun yr^-1 Lsun^-1]
Tcmb = 2.7255  # CMB temperature [K]
c_kms  = const.c / 1e3  # Speed of light [km/s]

G = const.G  # Gravitational constant [m^3 kg^-1 s^-2]
sigmaT = const.physical_constants['Thomson cross section'][0] # [m^2]
me = const.electron_mass # [kg]

Mpc_to_m = 3.085677581e22
Msun_to_kg = 1.98847e30
eV_to_J = 1.602176634e-19

# -- Grids --------------------------------------------------------------
# Redshift grid
# zmin, zmax, Nz = 0.005, 7.0, 105
zmin, zmax, Nz = 0.005, 7.0, 81 # new
z_arr = np.linspace(zmin, zmax, Nz)

# Halo mass grid (in Msun)
# Mmin, Mmax, NM = 1e10, 1e15, 100
Mmin, Mmax, NM = 1e10, 1e15, 61 # new
M_arr = np.logspace(np.log10(Mmin), np.log10(Mmax), NM)
lnM_arr = np.log(M_arr)

# Ell grid
ellmin, ellmax, Nell = 2, 2499, 50
# ell_arr = np.logspace(np.log10(ellmin), np.log10(ellmax), Nell)
ell_arr = np.arange(ellmin, ellmax + 1)

# -- Cosmology ----------------------------------------------------------
# Cosmological parameters (Planck 2018 + BAO, last column)
Ombh2 = 0.02242
Omch2 = 0.11933
tau = 0.0561
As = np.exp(3.047) * 1e-10
ns = 0.9665

H0 = 67.66  # Hubble constant [km/s/Mpc]
h = H0 / 100.0
Om_lam = 0.6889
Om_m = 0.3111
sigma8 = 0.8102

# Not explicitly from paper, but consistent with Planck 2018
mnu = 0.06 # Total neutrino mass [eV]
k_pivot = 0.05  # Pivot scale for primordial power spectrum [Mpc^-1]
Omk = 0.0 # Curvature density parameter
Om_b = Ombh2 / h**2

# -- CIB parameters -----------------------------------------------------
# 200c mass definition (CIB auto-spectrum)
CIB_PARAMS_200C = {
    'Meff': 5.34372e12,
    'eta_max': 0.5126,
    'sigmaMh0': 1.2483,
    'tau': 0.8255,
}

# 500c mass definition (CIB×tSZ cross)
CIB_PARAMS_500C = {
    'Meff': 6.96252e12,
    'eta_max': 0.4967,
    'sigmaMh0': 1.8074,
    'tau': 1.2017,
}

# Model constants
zc = 1.5
fsub = 0.134 * np.log(10)

# CIB unit conversions
Pl_conv_CIB = np.array([244.1, 371.74, 483.69, 287.45]) # Kcmb to MJy/sr
CIB_to_dimless = 1/(Pl_conv_CIB * Tcmb * 1e6) # Jy/sr to dimensionless

# CIB color corrections
CIB_cc = np.array([1.076, 1.017, 1.119, 1.097])

# -- tSZ parameters -----------------------------------------------------
tSZ_B = 1.5
prefac_y = sigmaT / (me * (c_kms * 1e3)**2) # in m^2 kg^-1
y_conv = eV_to_J * Mpc_to_m**(-2) * Mpc_to_m**3 * 100**3 # To dimensionless

# Arnaud+2010 generalized NFW pressure profile parameters
PRESSURE_PROFILE = {
    'P0': 6.41,
    'c500': 1.81,
    'gamma': 0.31,
    'alpha': 1.33,
    'beta': 4.13,
}

# tSZ grid
# xmin, xmax, Nx = 1e-6, 10.0, 110
xmin, xmax, Nx = 1e-6, 10.0, 62 # new
x_arr = np.logspace(np.log10(xmin), np.log10(xmax), Nx)

# tSZ unit conversions
Pl_conv_tSZ = np.array([-4.031, -2.785, 0.187, 6.205])
y_to_dimless = Pl_conv_tSZ/Tcmb

# -- galaxy parameters ---------------------------------------------------
import paths as _paths
dNdz_path_blue  = _paths.DNDZ_BLUE_PATH
dNdz_path_green = os.path.join(_REPO_ROOT, "data", "unWISE_green_xmatch_dndz.txt")

# HOD model parameters
# Leave out lambda_nfw and M0
HOD_PARS_BLUE = {
    'sigma_logM': 0.02,
    'alpha_s': 1.06,
    'M_min_HOD': 10**11.69/h,
    'M1_prime': 10**12.61/h
}

HOD_PARS_GREEN = {
    'sigma_logM': 0.03,
    'alpha_s': 1.14,
    'M_min_HOD': 10**12.23/h,
    'M1_prime': 10**13.17/h
}