import camb
import numpy as np

# From own modules
from .config import z_arr, zmax, G, Mpc_to_m, Msun_to_kg
from .config import H0, Ombh2, Omch2, mnu, Omk, tau, As, ns, k_pivot, Om_m


# -- CAMB setup ---------------------------------------------------------
kmax = 10.0

pars_camb = camb.CAMBparams()
pars_camb.set_cosmology(H0=H0, ombh2=Ombh2, omch2=Omch2, mnu=mnu, omk=Omk, tau=tau)
pars_camb.InitPower.set_params(As=As, ns=ns, pivot_scalar=k_pivot)
pars_camb.set_matter_power(redshifts=z_arr, kmax=kmax)
results = camb.get_results(pars_camb)
Pk_lin = camb.get_matter_power_interpolator(
    pars_camb, nonlinear=False, hubble_units=False, k_hunit=False,
    kmax=kmax, zmax=zmax
)

# Comoving distance chi(z)
def chi(z):
    return results.comoving_radial_distance(z) # in Mpc

# Hubble parameter H(z)
def H(z):
    return results.hubble_parameter(z) # in km/s/Mpc

# Scale factor a(z)
def a(z):
    return 1.0 / (1.0 + z)

# Evolution factor E(z) = H(z)/H0
def E(z):
    return H(z) / H0

# Omega_m(z)
def Om(z):
    return Om_m * (1 + z)**3 / E(z)**2

# Critical density evolution
def rho_crit(z):
    """
    Compute the critical density at redshift z in units of Msun/Mpc^3.
    """
    return 3 * H(z)**2 / (8 * np.pi * G) * 1e6 * Mpc_to_m / Msun_to_kg