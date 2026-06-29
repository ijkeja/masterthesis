#!/usr/bin/env python3
"""
Joint g × (CIB + tSZ) dynesty fit — cross spectra at 100/143/217/353 GHz.
Free parameters (14):
  CIB  : log10_M_min_CIB [10,13], log10_Meff [10,13], sigmaMh0, eta_max, tau_CIB, zc_CIB
  tSZ  : P0 [0,10], c500, alpha_tsz, beta_tsz   (B=1.25, gamma=0.31 fixed)
  HOD  : log10_M_min_gal [10,13], log10_M1_prime [12,14]
  SN   : log10_SN_217 [-4,1] factor 1e-13; log10_SN_353 [-4,1] factor 1e-12
         No shot noise term for 100 and 143 GHz.
HOD alpha_s=0.4, sigma_logM=1.0 fixed.
nlive = 768 (= 6 × 128, minimum multiple of 128 ≥ 50 × 14 free params).
Fit range: 600-2000 (100/143 GHz), 300-2500 (217/353 GHz).

M500c note: M200c masses are converted to M500c via convert_M200c_to_M500c,
then M_tilde = M500c / B_tsz is applied INSIDE _y_grid (both r500 and pressure
normalisation use M_tilde). This is the correct order.
"""

import numpy as np
import sys
import time
import os
import pymaster as nmt
import healpy as hp
import dynesty
from dynesty import utils as dyfunc

from multiprocessing import Pool
from scipy.linalg import cho_factor, solve_triangular
from scipy import integrate
from scipy.special import sici

# ==============================================================
# IMPORT OWN MODULES
# ==============================================================

_HERE      = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.join(_HERE, "..")
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "halo_and_utils"))
import paths

from halomodel.config import z_arr, M_arr, lnM_arr
from halomodel.config import c_kms, h, H0
from halomodel.config import CIB_cc, CIB_to_dimless, y_to_dimless
from halomodel.config import prefac_y, x_arr, y_conv

from halomodel.cosmology import chi, H, Pk_lin
from halomodel.halo import (
    dndlnM,
    bhalo,
    convert_M200c_to_M500c,
    c_delta_c,
    r_delta_c,
)
from halomodel.galaxy import W_g, nbar_g, N_cen, N_sat
from halomodel.cib_MminCIB import dj_central, dj_sub, load_planck_seds

from utils.configuration import beam_fwhm_arcmin

# ==============================================================
# START
# ==============================================================

print("=== Joint g×(CIB+tSZ) dynesty fit — 16 free params, flat priors ===", flush=True)
t_global_start = time.time()

# ==============================================================
# SETTINGS
# ==============================================================

ellmin, ellmax = 2, 2499
ell_arr        = np.arange(ellmin, ellmax + 1)
ell_log_arr    = np.log(ell_arr)

NELL_MODEL    = 160
ell_model_arr = np.unique(
    np.rint(np.geomspace(ellmin, ellmax, NELL_MODEL)).astype(int)
)
ell_model_log_arr = np.log(ell_model_arr)

freqs       = [0, 1, 2, 3]
freq_labels = ["100", "143", "217", "353"]

NSIDE = 2048

FIT_ELLMIN_BY_FREQ = {"100": 600.0, "143": 600.0, "217": 300.0, "353": 300.0}
FIT_ELLMAX_BY_FREQ = {"100": 2000.0, "143": 2000.0, "217": 2500.0, "353": 2500.0}

# Dynesty settings — overridable from environment
nlive              = int(os.environ.get("DYNESTY_NLIVE",            "768"))
dlogz              = float(os.environ.get("DYNESTY_DLOGZ",          "0.01"))
dynesty_bound      = os.environ.get("DYNESTY_BOUND",                "multi")
dynesty_sample     = os.environ.get("DYNESTY_SAMPLE",               "rslice")
random_seed        = int(os.environ.get("DYNESTY_SEED",             "12345"))
log_every          = int(os.environ.get("DYNESTY_LOG_EVERY",        "25"))
checkpoint_every_s = int(os.environ.get("DYNESTY_CHECKPOINT_EVERY", "300"))

THIS_DIR        = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH     = os.path.join(THIS_DIR, "dyn_blueTnu_cross.npz")
CHECKPOINT_PATH = os.path.join(THIS_DIR, "dyn_blueTnu_cross_checkpoint.pkl")

# ==============================================================
# LOAD JOINT DATA
# ==============================================================

COVARIANCE_PATH = os.path.join(_REPO_ROOT, "measurements_covariance", "gaussian", "blue_cov_gaussian.npz")

cov_data = np.load(COVARIANCE_PATH)
ells_obs = cov_data["ell_eff"]

fit_ell_masks = []
for label in freq_labels:
    mask = (ells_obs >= FIT_ELLMIN_BY_FREQ[label]) & (ells_obs <= FIT_ELLMAX_BY_FREQ[label])
    if not np.any(mask):
        raise ValueError(
            f"No ell bins selected for {label} GHz fitting range "
            f"{FIT_ELLMIN_BY_FREQ[label]:g}-{FIT_ELLMAX_BY_FREQ[label]:g}."
        )
    fit_ell_masks.append(mask)

n_sims = cov_data[f"sims_gT{freq_labels[0]}"].shape[0]

Cl_data_blocks = []
Cl_sims_blocks = []

for i, label in enumerate(freq_labels):
    Cl_obs  = cov_data[f"data_gT{label}"][fit_ell_masks[i]]
    Cl_sims = cov_data[f"sims_gT{label}"][:, fit_ell_masks[i]]
    if Cl_sims.shape[0] != n_sims:
        raise ValueError(f"number of simulations mismatch for {label} GHz")
    Cl_data_blocks.append(Cl_obs)
    Cl_sims_blocks.append(Cl_sims)

Cl_data       = np.concatenate(Cl_data_blocks)
Cl_sims_joint = np.concatenate(Cl_sims_blocks, axis=1)

print(f"Loaded covariance/data from {COVARIANCE_PATH}", flush=True)
for i, label in enumerate(freq_labels):
    print(
        f"  {label} GHz: {fit_ell_masks[i].sum()} ell bins in "
        f"{FIT_ELLMIN_BY_FREQ[label]:g} <= ell_eff <= {FIT_ELLMAX_BY_FREQ[label]:g}",
        flush=True,
    )
print(f"Loaded joint data vector with length {len(Cl_data)}", flush=True)
print(f"Joint sims shape = {Cl_sims_joint.shape}", flush=True)

# ==============================================================
# JOINT COVARIANCE
# ==============================================================

C       = np.cov(Cl_sims_joint, rowvar=False, ddof=1)
n_bins  = len(Cl_data)
hartlap = (n_sims - n_bins - 2) / (n_sims - 1)
C_corr  = C / hartlap

print(f"n_sims = {n_sims}", flush=True)
print(f"n_bins = {n_bins}", flush=True)
print(f"Hartlap factor = {hartlap:.4f}", flush=True)

if hartlap <= 0:
    raise ValueError("Hartlap factor <= 0. Need more simulations or fewer data bins.")

cho = cho_factor(C_corr, lower=True)

# ==============================================================
# WORKSPACES
# ==============================================================

workspace_paths = [paths.WS_PATHS[f] for f in freq_labels]

workspaces = []
for path in workspace_paths:
    ws = nmt.NmtWorkspace()
    ws.read_from(path)
    workspaces.append(ws)

# ==============================================================
# BEAMS AND PIXEL WINDOWS
# ==============================================================

pixwin     = hp.pixwin(NSIDE, lmax=ellmax)
gT_windows = []

for f in freqs:
    beam = hp.gauss_beam(np.radians(beam_fwhm_arcmin[f] / 60.0), lmax=ellmax)
    gT_windows.append(beam * pixwin**2)

# ==============================================================
# PRECOMPUTATIONS
# ==============================================================

print("Starting precomputations...", flush=True)
print(
    f"Theory spectra evaluated on {len(ell_model_arr)} log-spaced ell values "
    f"(requested {NELL_MODEL}, unique after rounding).",
    flush=True,
)
t_pre_start = time.time()

dndlnM_arr = dndlnM(M_arr, z_arr)
bhalo_arr  = bhalo(M_arr, z_arr)

H_arr   = H(z_arr)
chi_arr = chi(z_arr)

fact_zint = chi_arr**2 * c_kms / H_arr
fact_2h   = dndlnM_arr * bhalo_arr

k_model_arr = (ell_model_arr[None, :] + 0.5) / chi_arr[:, None]

Pk_lin_model_arr = Pk_lin.P(z_arr[:, None], np.maximum(k_model_arr, 1e-8), grid=False)

nfw_c_arr = np.zeros((len(M_arr), len(z_arr)), dtype=float)
for iz, z in enumerate(z_arr):
    nfw_c_arr[:, iz] = c_delta_c(M_arr, z)

nfw_r_arr      = r_delta_c(M_arr, z_arr, Delta=200)
nfw_rs_arr     = nfw_r_arr / nfw_c_arr
nfw_prefac_arr = 1.0 / (np.log1p(nfw_c_arr) - nfw_c_arr / (1.0 + nfw_c_arr))

# M500c from M200c (M_tilde = M500c / B_tsz applied inside _y_grid)
M500c_grid, _, _, _ = convert_M200c_to_M500c(M_arr, z_arr)
dA_arr     = chi_arr / (1.0 + z_arr)
h_div      = h / 0.7
x_arr_4d   = x_arr[None, None, None, :]
tsz_x2     = x_arr**2

Wg_arr          = W_g(z_arr)
planck_sed_freq = load_planck_seds(z_arr)

print(f"Precomputations done in {(time.time() - t_pre_start) / 60:.2f} min", flush=True)

# ==============================================================
# FIXED PARAMETERS
# ==============================================================

# HOD — alpha_s and sigma_logM fixed; M_min and M1_prime are free parameters
sigma_logM_fixed = 1.0
alpha_s_fixed    = 0.4

# tSZ — B and gamma fixed
B_tsz_fixed     = 1.25
gamma_tsz_fixed = 0.31

# ── fast lnM integration (lnM_arr is uniformly spaced) ──────────────────────
_DLNM = float(lnM_arr[1] - lnM_arr[0])

def _mint(f):
    """Trapezoidal integral over axis=0 (lnM); lnM_arr must be uniform."""
    return (f[0] * 0.5 + f[1:-1].sum(axis=0) + f[-1] * 0.5) * _DLNM

# ── precompute theta-independent tSZ kernel for _y_grid ─────────────────────
print("Precomputing tSZ sinc kernel ...", flush=True)
_tsz_M500t        = M500c_grid / B_tsz_fixed
_tsz_r500         = r_delta_c(_tsz_M500t, z_arr, Delta=500)       # (NM, Nz)
_tsz_l500         = dA_arr[None, :] / _tsz_r500                   # (NM, Nz)
_tsz_prefac_grid  = (y_conv * prefac_y * 4.0 * np.pi
                     * _tsz_r500 / _tsz_l500**2)                   # (NM, Nz)
_tsz_C_grid_pre   = (
    (1.65 * h_div**2 * (H_arr / H0)**(8.0 / 3.0))[None, :]
    * (h_div * _tsz_M500t / 3.0e14)**(2.0 / 3.0 + 0.12)
)   # (NM, Nz)
# (N_ell, NM, Nz, Nx) — x² × sinc(ell·x/(π·l500)) × C_grid; theta-independent
_tsz_kernel_full  = (
    tsz_x2[None, None, None, :]
    * np.sinc(ell_model_arr[:, None, None, None].astype(float)
              * x_arr[None, None, None, :]
              / (np.pi * _tsz_l500[None, :, :, None]))
    * _tsz_C_grid_pre[None, :, :, None]
)
print(f"tSZ kernel shape: {_tsz_kernel_full.shape}  "
      f"({_tsz_kernel_full.nbytes / 1e6:.0f} MB)", flush=True)

# Fold Simpson weights for x_arr into the kernel so _y_grid needs only a matmul
# (no 311 MB temporary per evaluation → eliminates per-worker memory spike)
_simp_w_x = np.array([float(integrate.simpson(
    (np.arange(len(x_arr)) == i).astype(float), x=x_arr))
    for i in range(len(x_arr))])
_tsz_kernel_weighted = _tsz_kernel_full * _simp_w_x[None, None, None, :]
del _tsz_kernel_full   # free 311 MB; _tsz_kernel_weighted carries the same info


def u_NFW_precomputed(k_arr_z):
    mu   = nfw_rs_arr * k_arr_z[None, :]
    mu_c = mu * (1.0 + nfw_c_arr)
    Si_mu,  Ci_mu  = sici(mu)
    Si_muc, Ci_muc = sici(mu_c)
    return nfw_prefac_arr * (
        np.sin(mu) * (Si_muc - Si_mu)
        + np.cos(mu) * (Ci_muc - Ci_mu)
        - np.sin(nfw_c_arr * mu) / (mu * (1.0 + nfw_c_arr))
    )


def interp_loglog_to_full(values):
    values = np.asarray(values, dtype=float)
    if np.all(values > 0.0):
        return np.exp(np.interp(ell_log_arr, ell_model_log_arr, np.log(values)))
    if np.all(values < 0.0):
        return -np.exp(np.interp(ell_log_arr, ell_model_log_arr, np.log(-values)))
    return np.interp(ell_arr, ell_model_arr, values)


def _y_grid(ells, P0, c500, alpha_tsz, beta_tsz, chunk_size=None):
    """Compton-y profile; uses precomputed Simpson-weighted kernel via matmul (no temp array)."""
    pres_x = (P0 * (c500 * x_arr)**(-gamma_tsz_fixed)
              * (1.0 + (c500 * x_arr)**alpha_tsz)
              ** ((gamma_tsz_fixed - beta_tsz) / alpha_tsz))
    return (_tsz_kernel_weighted @ pres_x) * _tsz_prefac_grid[None, :, :]  # (N_ell, NM, Nz)


# ==============================================================
# THEORY MODEL
# ==============================================================

def model_wrapper(theta):
    (
        log10_M_min_CIB,
        log10_Meff,
        sigmaMh0,
        eta_max,
        tau_CIB,
        zc_CIB,
        P0, c500, alpha_tsz, beta_tsz,
        log10_M_min_gal,
        log10_M1_prime,
        log10_SN_217,
        log10_SN_353,
    ) = theta

    log10_SN  = [log10_SN_217, log10_SN_353]  # only 217/353; no SN for 100/143
    M_min_CIB = 10**log10_M_min_CIB
    Meff      = 10**log10_Meff
    M_min_HOD = 10**log10_M_min_gal
    M1_prime  = 10**log10_M1_prime

    # HOD — M_min and M1_prime free; alpha_s and sigma_logM fixed
    nbar_arr = nbar_g(z_arr, sigma_logM_fixed, alpha_s_fixed, M_min_HOD, M1_prime)
    Ncen_arr = N_cen(M_arr, sigma_logM_fixed, M_min_HOD)
    Nsat_arr = N_sat(M_arr, alpha_s_fixed, M1_prime, sigma_logM_fixed, M_min_HOD)
    c_gal    = Wg_arr[None, :] / nbar_arr[None, :] * Ncen_arr[:, None]

    # CIB emission for all 4 frequencies
    djc_list = [
        dj_central(M_arr, z_arr, planck_sed_freq[f],
                   Meff, eta_max, sigmaMh0, tau_CIB, zc_CIB,
                   sigma_logM_fixed, M_min_CIB)
        for f in freqs
    ]
    djs_list = [
        dj_sub(M_arr, z_arr, planck_sed_freq[f], Meff, eta_max, sigmaMh0, tau_CIB, zc_CIB)
        for f in freqs
    ]

    # tSZ y-profile (vectorised over ell); M_tilde = M500c/B applied inside
    y_grid = _y_grid(ell_model_arr.astype(float), P0, c500, alpha_tsz, beta_tsz)

    # ── vectorised over all ell_model_arr simultaneously ─────────────────────
    # NFW profiles for every model ell at once: (NM, Nz, N_ell)
    _mu   = nfw_rs_arr[:, :, None] * k_model_arr[None, :, :]
    _mu_c = _mu * (1.0 + nfw_c_arr[:, :, None])
    _si_mu,  _ci_mu  = sici(_mu)
    _si_mc, _ci_mc   = sici(_mu_c)
    u_nfw = nfw_prefac_arr[:, :, None] * (
        np.sin(_mu) * (_si_mc - _si_mu)
        + np.cos(_mu) * (_ci_mc - _ci_mu)
        - np.sin(nfw_c_arr[:, :, None] * _mu) / (_mu * (1.0 + nfw_c_arr[:, :, None]))
    )   # (NM, Nz, N_ell)

    s_gal = (Wg_arr[None, :, None] / nbar_arr[None, :, None]
             * Nsat_arr[:, None, None] * u_nfw)           # (NM, Nz, N_ell)
    u_gal = c_gal[:, :, None] + s_gal                    # (NM, Nz, N_ell)
    y_3d  = y_grid.transpose(1, 2, 0)                    # (NM, Nz, N_ell)

    Mint_g       = _mint(fact_2h[:, :, None]    * u_gal)
    Mint_tSZ     = _mint(fact_2h[:, :, None]    * y_3d)
    Mint_gtSZ_1h = _mint(dndlnM_arr[:, :, None] * u_gal * y_3d)
    # all above: (Nz, N_ell)

    Cl_gtSZ_1h = integrate.simpson(
        Mint_gtSZ_1h * fact_zint[:, None], x=z_arr, axis=0)                   # (N_ell,)
    Cl_gtSZ_2h = integrate.simpson(
        Mint_g * Mint_tSZ * fact_zint[:, None] * Pk_lin_model_arr, x=z_arr, axis=0)

    Cl_gCIB_1h = np.zeros((len(freqs), len(ell_model_arr)))
    Cl_gCIB_2h = np.zeros((len(freqs), len(ell_model_arr)))

    for j in range(len(freqs)):
        c_cib = djc_list[j]                                  # (NM, Nz)
        s_cib = djs_list[j][:, :, None] * u_nfw             # (NM, Nz, N_ell)
        u_cib = c_cib[:, :, None] + s_cib
        Mint_gCIB_1h = _mint(
            dndlnM_arr[:, :, None] * (
                c_cib[:, :, None] * s_gal
                + c_gal[:, :, None] * s_cib
                + s_cib * s_gal
            ))                                                # (Nz, N_ell)
        Mint_CIB = _mint(fact_2h[:, :, None] * u_cib)
        Cl_gCIB_1h[j] = integrate.simpson(
            Mint_gCIB_1h * fact_zint[:, None], x=z_arr, axis=0)
        Cl_gCIB_2h[j] = integrate.simpson(
            Mint_g * Mint_CIB * fact_zint[:, None] * Pk_lin_model_arr, x=z_arr, axis=0)

    theory_blocks = []
    for j, f in enumerate(freqs):
        Cl_gCIB = CIB_cc[f] * CIB_to_dimless[f] * interp_loglog_to_full(
            Cl_gCIB_1h[j] + Cl_gCIB_2h[j])
        Cl_gtSZ = y_to_dimless[f] * interp_loglog_to_full(Cl_gtSZ_1h + Cl_gtSZ_2h)

        Cl_gT = np.zeros(ellmax + 1)
        if j < 2:  # 100/143 GHz: no shot noise
            Cl_gT[ellmin:ellmax + 1] = Cl_gCIB + Cl_gtSZ
        else:      # 217/353 GHz: shot noise (217: ×1e-13, 353: ×1e-12)
            sn_factor = 1e-13 if j == 2 else 1e-12
            Cl_gT[ellmin:ellmax + 1] = Cl_gCIB + Cl_gtSZ + 10**log10_SN[j-2] * sn_factor

        Cl_gT_convolved = gT_windows[j] * Cl_gT
        Cl_nm     = Cl_gT_convolved.reshape(1, -1)
        Cl_binned = workspaces[j].decouple_cell(workspaces[j].couple_cell(Cl_nm))[0]

        if len(Cl_binned) != len(ells_obs):
            raise ValueError(
                f"Theory bin count {len(Cl_binned)} does not match "
                f"data bin count {len(ells_obs)} for {freq_labels[j]} GHz"
            )
        theory_blocks.append(Cl_binned[fit_ell_masks[j]])

    return np.concatenate(theory_blocks)

# ==============================================================
# PARAMETERS AND PRIORS
# ==============================================================

parameter_names = np.array([
    "log10_M_min_CIB", "log10_Meff",
    "sigmaMh0", "eta_max", "tau_CIB", "zc_CIB",
    "P0", "c500", "alpha_tsz", "beta_tsz",
    "log10_M_min_gal", "log10_M1_prime",
    "log10_SN_217", "log10_SN_353",
])

physical_parameter_names = np.array([
    "M_min_CIB", "Meff", "sigmaMh0", "eta_max", "tau_CIB", "zc_CIB",
    "P0", "c500", "alpha_tsz", "beta_tsz",
    "M_min_gal", "M1_prime",
    "SN_217", "SN_353",
])

fixed_parameter_names  = np.array(["sigma_logM", "alpha_s", "B_tsz", "gamma_tsz"])
fixed_parameter_values = np.array([sigma_logM_fixed, alpha_s_fixed,
                                    B_tsz_fixed, gamma_tsz_fixed])

# Initial values: CIB/tSZ from ballpark fits; HOD and SN at mid-prior
theta0 = np.array([
    12.5,    # log10_M_min_CIB
    11.985,  # log10_Meff
     2.05,   # sigmaMh0
     0.752,  # eta_max
     0.852,  # tau_CIB
     2.474,  # zc_CIB
     4.299,  # P0
     3.061,  # c500
     0.717,  # alpha_tsz
     2.733,  # beta_tsz
    12.0,    # log10_M_min_gal
    12.5,    # log10_M1_prime
    -2.0,    # log10_SN_217
    -2.0,    # log10_SN_353
], dtype=float)

lower_bounds = np.array([
    10.0,    # log10_M_min_CIB
    10.0,    # log10_Meff
     0.1,    # sigmaMh0
     0.1,    # eta_max
     0.0,    # tau_CIB
     0.5,    # zc_CIB
     0.0,    # P0
     0.0,    # c500
     0.0,    # alpha_tsz
     0.0,    # beta_tsz
    10.0,    # log10_M_min_gal
    10.0,    # log10_M1_prime
    -4.0,    # log10_SN_217
    -4.0,    # log10_SN_353
], dtype=float)

upper_bounds = np.array([
    13.0,    # log10_M_min_CIB
    14.0,    # log10_Meff
     4.0,    # sigmaMh0
     1.0,    # eta_max
     1.0,    # tau_CIB
     3.0,    # zc_CIB
    20.0,    # P0
    10.0,    # c500
    10.0,    # alpha_tsz
    15.0,    # beta_tsz
    13.0,    # log10_M_min_gal
    15.0,    # log10_M1_prime
     1.0,    # log10_SN_217
     1.0,    # log10_SN_353
], dtype=float)

ndim         = len(theta0)   # 14
eval_counter = 0


def theta_to_physical(theta):
    theta = np.asarray(theta)
    return np.array([
        10**theta[0],          # M_min_CIB
        10**theta[1],          # Meff
        theta[2],              # sigmaMh0
        theta[3],              # eta_max
        theta[4],              # tau_CIB
        theta[5],              # zc_CIB
        theta[6],              # P0
        theta[7],              # c500
        theta[8],              # alpha_tsz
        theta[9],              # beta_tsz
        10**theta[10],         # M_min_gal
        10**theta[11],         # M1_prime
        10**theta[12] * 1e-13, # SN_217
        10**theta[13] * 1e-12, # SN_353
    ])


def prior_transform(u):
    return lower_bounds + np.asarray(u) * (upper_bounds - lower_bounds)


def log_likelihood(theta):
    global eval_counter

    t0    = time.time()
    theta = np.asarray(theta)

    if np.any(theta < lower_bounds) or np.any(theta > upper_bounds):
        return -np.inf

    try:
        theory = model_wrapper(theta)

        if theory.shape != Cl_data.shape:
            return -np.inf

        res  = Cl_data - theory
        L, lower = cho
        y    = solve_triangular(L, res, lower=lower)
        chi2 = np.sum(y**2)

        if not np.isfinite(chi2):
            return -np.inf

        logl = -0.5 * chi2   # flat priors — no Gaussian prior term

    except Exception as exc:
        print(f"Model failed: {exc}", flush=True)
        return -np.inf

    eval_counter += 1
    if log_every > 0 and (eval_counter == 1 or eval_counter % log_every == 0):
        dt = time.time() - t0
        print(
            f"[Eval {eval_counter}] time = {dt:.2f} s | "
            f"chi2 = {chi2:.4f} | logl = {logl:.4f} | theta = {np.round(theta, 3)}",
            flush=True,
        )

    return logl


def weighted_quantile(values, quantiles, weights):
    values    = np.asarray(values)
    quantiles = np.asarray(quantiles)
    weights   = np.asarray(weights)
    sorter    = np.argsort(values)
    values    = values[sorter]
    weights   = weights[sorter]
    cdf       = np.cumsum(weights)
    cdf      /= cdf[-1]
    return np.interp(quantiles, cdf, values)


def summarize_weighted_samples(samples, weights):
    q16 = np.zeros(samples.shape[1])
    q50 = np.zeros(samples.shape[1])
    q84 = np.zeros(samples.shape[1])
    for iparam in range(samples.shape[1]):
        q16[iparam], q50[iparam], q84[iparam] = weighted_quantile(
            samples[:, iparam], [0.16, 0.50, 0.84], weights,
        )
    return q16, q50, q84

# ==============================================================
# FIT
# ==============================================================

def main():
    resuming = os.path.exists(CHECKPOINT_PATH)

    print("Starting joint dynesty fit...", flush=True)
    print(f"ndim             = {ndim}", flush=True)
    print(f"nlive            = {nlive}", flush=True)
    print(f"dlogz            = {dlogz}", flush=True)
    print(f"bound            = {dynesty_bound}", flush=True)
    print(f"sample           = {dynesty_sample}", flush=True)
    print(f"random_seed      = {random_seed}", flush=True)
    print(f"checkpoint_every = {checkpoint_every_s} s", flush=True)
    print(f"checkpoint_path  = {CHECKPOINT_PATH}", flush=True)
    print(f"resuming         = {resuming}", flush=True)
    print(f"CPUs requested   = {os.environ.get('SLURM_CPUS_PER_TASK', '1')}", flush=True)
    print(f"Free parameters ({ndim}):", flush=True)
    for name, lo, hi, init in zip(parameter_names, lower_bounds, upper_bounds, theta0):
        print(f"  {name:22s}: [{lo:7.3g}, {hi:7.3g}]  init={init:.4g}", flush=True)
    print("Fixed parameters:", flush=True)
    for name, val in zip(fixed_parameter_names, fixed_parameter_values):
        print(f"  {name:22s} = {val}", flush=True)

    t_fit_start = time.time()
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    rng   = np.random.default_rng(random_seed)

    sampler_kwargs = dict(
        nlive=nlive,
        bound=dynesty_bound,
        sample=dynesty_sample,
        rstate=rng,
    )

    run_nested_kwargs = dict(
        dlogz=dlogz,
        print_progress=True,
        checkpoint_file=CHECKPOINT_PATH,
        checkpoint_every=checkpoint_every_s,
    )

    if nproc > 1:
        with Pool(processes=nproc) as pool:
            if resuming:
                print(f"Restoring sampler from {CHECKPOINT_PATH}", flush=True)
                sampler = dynesty.NestedSampler.restore(CHECKPOINT_PATH, pool=pool)
            else:
                sampler = dynesty.NestedSampler(
                    log_likelihood, prior_transform, ndim,
                    pool=pool, queue_size=nproc, **sampler_kwargs,
                )
            sampler.run_nested(**run_nested_kwargs)
            results = sampler.results
    else:
        if resuming:
            print(f"Restoring sampler from {CHECKPOINT_PATH}", flush=True)
            sampler = dynesty.NestedSampler.restore(CHECKPOINT_PATH)
        else:
            sampler = dynesty.NestedSampler(
                log_likelihood, prior_transform, ndim, **sampler_kwargs,
            )
        sampler.run_nested(**run_nested_kwargs)
        results = sampler.results

    t_fit_end = time.time()

    samples = np.asarray(results.samples)
    logl    = np.asarray(results.logl)
    logwt   = np.asarray(results.logwt)
    logz    = np.asarray(results.logz)
    weights = np.exp(logwt - logz[-1])
    weights /= np.sum(weights)

    theta_lower, theta_median, theta_upper = summarize_weighted_samples(samples, weights)

    theta_equal          = dyfunc.resample_equal(samples, weights, rstate=rng)
    theta_equal_physical = np.array([theta_to_physical(t) for t in theta_equal])

    best_idx              = np.argmax(logl)
    theta_best            = samples[best_idx]
    logl_best             = logl[best_idx]
    chi2_best             = -2.0 * logl_best
    dof                   = len(Cl_data) - ndim
    theta_best_physical   = theta_to_physical(theta_best)
    theta_median_physical = theta_to_physical(theta_median)
    theta_lower_physical  = theta_to_physical(theta_lower)
    theta_upper_physical  = theta_to_physical(theta_upper)
    theta0_physical       = theta_to_physical(theta0)

    print("\n=== JOINT DYNESTY FIT COMPLETE ===", flush=True)
    for i, name in enumerate(parameter_names):
        print(
            f"  {name}: {theta_median[i]:.4f} + {theta_upper[i]-theta_median[i]:.4f}"
            f" - {theta_median[i]-theta_lower[i]:.4f}",
            flush=True,
        )
    print(f"logZ      = {logz[-1]:.6f}", flush=True)
    print(f"logZerr   = {results.logzerr[-1]:.6f}", flush=True)
    print(f"max logl  = {logl_best:.6f}", flush=True)
    print(f"chi2_best = {chi2_best:.4f}", flush=True)
    print(f"dof       = {dof}", flush=True)
    print(f"chi2/dof  = {chi2_best / dof:.4f}", flush=True)

    np.savez(
        OUTPUT_PATH,
        theta_best=theta_best,
        theta_median=theta_median,
        theta_lower=theta_lower,
        theta_upper=theta_upper,
        theta_equal=theta_equal,
        theta_equal_physical=theta_equal_physical,
        samples=samples,
        weights=weights,
        logl=logl,
        logwt=logwt,
        logz=logz,
        logzerr=np.asarray(results.logzerr),
        information=np.asarray(results.information),
        parameter_names=parameter_names,
        physical_parameter_names=physical_parameter_names,
        theta_best_physical=theta_best_physical,
        theta_median_physical=theta_median_physical,
        theta_lower_physical=theta_lower_physical,
        theta_upper_physical=theta_upper_physical,
        theta0_physical=theta0_physical,
        fixed_parameter_names=fixed_parameter_names,
        fixed_parameter_values=fixed_parameter_values,
        covariance_path=COVARIANCE_PATH,
        ell_eff=ells_obs,
        fit_ell_mask_100=fit_ell_masks[0],
        fit_ell_mask_143=fit_ell_masks[1],
        fit_ell_mask_217=fit_ell_masks[2],
        fit_ell_mask_353=fit_ell_masks[3],
        fit_ellmin_100=FIT_ELLMIN_BY_FREQ["100"],
        fit_ellmin_143=FIT_ELLMIN_BY_FREQ["143"],
        fit_ellmin_217=FIT_ELLMIN_BY_FREQ["217"],
        fit_ellmin_353=FIT_ELLMIN_BY_FREQ["353"],
        fit_ellmax_100=FIT_ELLMAX_BY_FREQ["100"],
        fit_ellmax_143=FIT_ELLMAX_BY_FREQ["143"],
        fit_ellmax_217=FIT_ELLMAX_BY_FREQ["217"],
        fit_ellmax_353=FIT_ELLMAX_BY_FREQ["353"],
        theta0=theta0,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        chi2_best=chi2_best,
        dof=dof,
        chi2_dof=chi2_best / dof,
        logl_best=logl_best,
        best_idx=best_idx,
        nlive=nlive,
        dlogz=dlogz,
        dynesty_bound=dynesty_bound,
        dynesty_sample=dynesty_sample,
        random_seed=random_seed,
        niter=results.niter,
        ncall=np.asarray(results.ncall),
        eff=results.eff,
        runtime_fit_min=(t_fit_end - t_fit_start) / 60,
        runtime_total_min=(time.time() - t_global_start) / 60,
    )

    print(f"Saved results to {OUTPUT_PATH}", flush=True)

    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)
        print(f"Removed checkpoint {CHECKPOINT_PATH}", flush=True)

    print(f"Fit runtime:   {(t_fit_end - t_fit_start) / 60:.2f} min", flush=True)
    print(f"Total runtime: {(time.time() - t_global_start) / 60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
