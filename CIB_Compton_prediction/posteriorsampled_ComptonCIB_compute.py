#!/usr/bin/env python3
"""
Posterior-sampled theory spectra for g×CIB353, g×y, g²×CIB353, g²×y.

N_SAMPLES draws from the 90% posterior of FINAL_blueTnu_cross_fixed
→ posterior band on all four theory predictions.

Best-fit coarse computation included for validation of the skew bispectrum
(g²×CIB353, g²×y) against the fine-grid bestfit.

Skew bispectrum settings (same as posteriorsampled_skew_compute.py):
  NELL_SKEW=40, N_INNER=30, N_THETA=30, precomputed geometry (_chunks_c)
  Pool over parameter samples (N_WORKERS=47)

Cross spectrum uses NELL_CROSS=160 log-spaced points (same as fine bestfit).
All 8 posterior params used (including log10_SN_353 for g×CIB353 shot noise).

Output: posteriorsampled_ComptonCIB_theory.npz
"""

import numpy as np, sys, time, os
from scipy import integrate
from scipy.special import sici
from scipy.interpolate import interp1d
from astropy.io import fits
from multiprocessing import Pool

THIS_DIR   = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.join(THIS_DIR, "..")
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "halo_and_utils"))
import paths

from halomodel.config import z_arr, M_arr, lnM_arr, c_kms, h, H0
from halomodel.config import prefac_y, x_arr, y_conv
from halomodel.cosmology import chi, H, Pk_lin
from halomodel.halo import dndlnM, bhalo, c_delta_c, r_delta_c, convert_M200c_to_M500c
from halomodel.galaxy import W_g, nbar_g, N_cen, N_sat
from halomodel.cib_MminCIB import dj_central, dj_sub
from utils.namaster import cmb_windows, gal_window

t0 = time.time()
print("=== posteriorsampled_ComptonCIB_compute.py ===", flush=True)

# ── posterior ──────────────────────────────────────────────────────────────────
FIT_PATH = os.path.join(_REPO_ROOT, "cross_spectra_reduced_fit", "dyn_blueTnu_cross_fixed.npz")
SNU_PATH = paths.SNU_PATH

fit = np.load(FIT_PATH, allow_pickle=True)

(log10_Mmin_CIB_bf, log10_Meff_bf, eta_max_bf,
 P0_bf, c500_bf, beta_tsz_bf, _, log10_SN_353_bf) = fit["theta_best"]

_fixed = dict(zip(fit["fixed_parameter_names"], fit["fixed_parameter_values"]))
sigmaMh0         = float(_fixed["sigmaMh0"])
tau_CIB          = float(_fixed["tau_CIB"])
zc_CIB           = float(_fixed["zc_CIB"])
alpha_tsz        = float(_fixed["alpha_tsz"])
sigma_logM_fixed = float(_fixed["sigma_logM"])
alpha_s_fixed    = float(_fixed["alpha_s"])
log10_M_min_gal  = float(_fixed["log10_M_min_gal"])
log10_M1_prime   = float(_fixed["log10_M1_prime"])
B_TSZ            = float(_fixed["B_tsz"])
GAMMA_TSZ        = float(_fixed["gamma_tsz"])

M_min_gal = 10**log10_M_min_gal
M1_prime  = 10**log10_M1_prime

# Draw N_SAMPLES uniformly from all equal-weighted posterior samples
N_SAMPLES   = 900
RNG_SEED    = 42
samples_all = fit["samples"]
rng         = np.random.default_rng(RNG_SEED)
chosen      = rng.choice(len(samples_all), size=N_SAMPLES, replace=False)
param_samples = samples_all[chosen, :]    # (N_SAMPLES, 8)

print(f"Posterior: drawing {N_SAMPLES} / {len(samples_all)} equal-weighted samples", flush=True)

# ── grid settings ──────────────────────────────────────────────────────────────
LMAX          = 2499
ellmin        = 2
ell_arr_full  = np.arange(ellmin, LMAX + 1)    # 2..2499, (Nell,)
ell_log_arr   = np.log(ell_arr_full.astype(float))

# Cross spectrum (same as fine-grid bestfit)
NELL_CROSS    = 160
ell_model_arr = np.unique(np.rint(np.geomspace(ellmin, LMAX, NELL_CROSS)).astype(int)).astype(float)
ell_model_log = np.log(ell_model_arr)
N_MODEL       = len(ell_model_arr)

# Bispectrum (coarse, same as posteriorsampled_skew_compute.py)
NELL_SKEW_C    = 40
N_INNER_ELL_C  = 30
N_THETA_C      = 30
ELL_CHUNK_SZ_C = 4
N_WORKERS      = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "2")) - 1)

FILTER_ELL_MIN   = 20.0
FILTER_ELL_MAX   = 2499.0
BEAM_FWHM_CIB353 = 5.0    # arcmin (Lenz CIB map)
BEAM_FWHM_Y      = 10.0   # arcmin (Planck NILC y map)

ell_skew_arr_c  = np.unique(np.rint(
    np.geomspace(FILTER_ELL_MIN, LMAX, NELL_SKEW_C)).astype(int)).astype(float)
ell_inner_arr_c = np.logspace(np.log10(FILTER_ELL_MIN), np.log10(FILTER_ELL_MAX), N_INNER_ELL_C)
theta_arr_c     = np.linspace(0.0, np.pi, N_THETA_C)
ln_ell_inner_c  = np.log(ell_inner_arr_c)
cos_th_c        = np.cos(theta_arr_c)
NELL_C          = len(ell_skew_arr_c)

print(f"\nCross grid: {N_MODEL} pts  |  Skew grid: {NELL_C}×{N_INNER_ELL_C}×{N_THETA_C}  "
      f"|  N_WORKERS={N_WORKERS}", flush=True)

# CIB conversion (6-freq Planck, index 3 = 353 GHz)
T_CMB            = 2.7255
Pl_conv_CIB_6    = np.array([244.1, 371.74, 483.69, 287.45, 57.9766, 2.26907])
CIB_to_dimless_6 = 1.0 / (Pl_conv_CIB_6 * T_CMB * 1e6)
CIB_cc_arr_6     = np.array([1.076, 1.017, 1.119, 1.097, 1.068, 0.995])
CIB_FIDX_353     = 3
conv_353         = CIB_cc_arr_6[CIB_FIDX_353] * CIB_to_dimless_6[CIB_FIDX_353]

# ── halo-model precomputations ─────────────────────────────────────────────────
print("\nPrecomputing halo-model arrays ...", flush=True)

dndlnM_arr  = dndlnM(M_arr, z_arr)
bhalo_arr   = bhalo(M_arr, z_arr)
b2_arr      = 0.412 - 2.143*bhalo_arr + 0.929*bhalo_arr**2 + 0.008*bhalo_arr**3
H_arr       = H(z_arr)
chi_arr     = chi(z_arr)
fact_zint   = chi_arr**2 * c_kms / H_arr
fact_zint4d = fact_zint[:, None, None, None]   # (Nz,1,1,1) for bispectrum broadcasting
dA_arr      = chi_arr / (1.0 + z_arr)
h_div       = h / 0.7

nfw_c_arr = np.zeros((len(M_arr), len(z_arr)))
for _iz, _z in enumerate(z_arr):
    nfw_c_arr[:, _iz] = c_delta_c(M_arr, _z)
nfw_r_arr  = r_delta_c(M_arr, z_arr, Delta=200)
nfw_rs_arr = nfw_r_arr / nfw_c_arr
nfw_pf_arr = 1.0 / (np.log1p(nfw_c_arr) - nfw_c_arr / (1.0 + nfw_c_arr))

M500c_grid, _, _, _ = convert_M200c_to_M500c(M_arr, z_arr)
Wg_arr    = W_g(z_arr)

# Fixed HOD
nbar_fix  = nbar_g(z_arr, sigma_logM_fixed, alpha_s_fixed, M_min_gal, M1_prime)
Ncen_fix  = N_cen(M_arr, sigma_logM_fixed, M_min_gal)
Nsat_fix  = N_sat(M_arr, alpha_s_fixed, M1_prime, sigma_logM_fixed, M_min_gal)
c_gal_fix = Wg_arr[None, :] / nbar_fix[None, :] * Ncen_fix[:, None]   # (NM, Nz)

# 6-freq Planck SED (index 3 = 353 GHz)
def _load_seds_6(z_grid):
    with fits.open(SNU_PATH) as hf:
        snu = hf[0].data; z_sed = hf[1].data
    return interp1d(z_sed, snu, kind="linear",
                    bounds_error=False, fill_value="extrapolate")(z_grid)[:6, :]

planck_seds_6 = _load_seds_6(z_arr)


def _u_nfw_nd(k_arr):
    k_arr = np.asarray(k_arr, dtype=float)
    nd    = k_arr.ndim - 1
    xd    = (None,) * nd
    c     = nfw_c_arr[(slice(None), slice(None), *xd)]
    rs    = nfw_rs_arr[(slice(None), slice(None), *xd)]
    mu    = rs * k_arr[None, ...]
    u     = np.ones_like(mu)
    mask  = mu > 0.0
    mu_m  = mu[mask]; c_m = np.broadcast_to(c, mu.shape)[mask]
    pf    = 1.0 / (np.log(1.0 + c_m) - c_m / (1.0 + c_m))
    muc_m = mu_m * (1.0 + c_m)
    si_m,  ci_m  = sici(mu_m)
    si_mc, ci_mc = sici(muc_m)
    u[mask] = pf * (np.sin(mu_m)*(si_mc-si_m) + np.cos(mu_m)*(ci_mc-ci_m)
                    - np.sin(c_m*mu_m)/(mu_m*(1.0+c_m)))
    return u


# ── cross-spectrum precomputations (fixed HOD, all N_MODEL ells at once) ──────
print("  Cross-spectrum precomputations ...", flush=True)

k_model  = (ell_model_arr[None, :] + 0.5) / chi_arr[:, None]          # (Nz, N_MODEL)
Pk_model = Pk_lin.P(z_arr[:, None], np.maximum(k_model, 1e-8), grid=False)  # (Nz, N_MODEL)

ug_fix  = np.zeros((N_MODEL, len(M_arr), len(z_arr)))
sg_fix  = np.zeros_like(ug_fix)
unw_fix = np.zeros_like(ug_fix)
mgg_fix = np.zeros((N_MODEL, len(z_arr)))
for _i in range(N_MODEL):
    k_i  = k_model[:, _i]
    mu   = nfw_rs_arr * k_i[None, :]
    muc  = mu * (1.0 + nfw_c_arr)
    Si1, Ci1 = sici(mu); Si2, Ci2 = sici(muc)
    unw  = nfw_pf_arr * (np.sin(mu)*(Si2-Si1) + np.cos(mu)*(Ci2-Ci1)
                         - np.sin(nfw_c_arr*mu)/(mu*(1.0+nfw_c_arr)))
    sg   = Wg_arr[None,:] / nbar_fix[None,:] * Nsat_fix[:,None] * unw
    unw_fix[_i] = unw
    sg_fix[_i]  = sg
    ug_fix[_i]  = c_gal_fix + sg
    mgg_fix[_i] = integrate.simpson(dndlnM_arr * bhalo_arr * ug_fix[_i], x=lnM_arr, axis=0)

# Window functions for cross spectra
lmax_win    = LMAX + 10
w_g_arr     = gal_window(lmax=lmax_win)(np.arange(LMAX + 1, dtype=float))
w_cib_arr   = cmb_windows(BEAM_FWHM_CIB353, lmax=lmax_win)(np.arange(LMAX + 1, dtype=float))
w_y_arr     = cmb_windows(BEAM_FWHM_Y,       lmax=lmax_win)(np.arange(LMAX + 1, dtype=float))
w_g_cross   = w_g_arr[ellmin:]
w_cib_cross = w_cib_arr[ellmin:]
w_y_cross   = w_y_arr[ellmin:]

# ── tSZ precomputations (ell-independent parts, reused in _build_y_grid) ──────
_M500t_pre  = M500c_grid / B_TSZ
_r500_pre   = r_delta_c(_M500t_pre, z_arr, Delta=500)
_l500_pre   = dA_arr[None, :] / _r500_pre
_prefac_tsz = y_conv * prefac_y * 4.0 * np.pi * _r500_pre / _l500_pre**2
_tsz_C_pre  = ((1.65 * h_div**2 * (H_arr/H0)**(8./3.))[None, :]
               * (h_div * _M500t_pre / 3.0e14)**(2./3. + 0.12))


def _build_y_grid(P0_s, c500_s, beta_tsz_s, ells, chunk_size=16):
    """Compton-y profile for given ell array. Returns (N_ell, NM, Nz)."""
    pres_x = (P0_s * (c500_s * x_arr)**(-GAMMA_TSZ)
              * (1.0 + (c500_s * x_arr)**alpha_tsz)
              ** ((GAMMA_TSZ - beta_tsz_s) / alpha_tsz))
    pres_g = _tsz_C_pre[:, :, None] * pres_x[None, None, :]
    out = []
    for _s in range(0, len(ells), chunk_size):
        ec   = np.asarray(ells[_s:_s+chunk_size], dtype=float)
        val  = ec[:, None, None, None] * x_arr[None, None, None, :] / _l500_pre[None, :, :, None]
        intg = x_arr[None, None, None, :]**2 * np.sinc(val/np.pi) * pres_g[None, :, :, :]
        out.append(integrate.simpson(intg, x=x_arr, axis=3) * _prefac_tsz[None, :, :])
    return np.concatenate(out, axis=0)   # (N_ell, NM, Nz)


# ── bispectrum k1 precomputations ─────────────────────────────────────────────
print("  Bispectrum k1 precomputations ...", flush=True)

k1_arr_c  = ell_inner_arr_c[None, :] / chi_arr[:, None]     # (Nz, N_inner)
Pk1_pre_c = Pk_lin.P(z_arr[:, None], np.maximum(k1_arr_c, 1e-8), grid=False)

u_nfw_k1_c = _u_nfw_nd(k1_arr_c)                              # (NM, Nz, N_inner)
ug_k1_3d_c = (Wg_arr[None, :, None] / nbar_fix[None, :, None]
               * (Ncen_fix[:, None, None] + Nsat_fix[:, None, None] * u_nfw_k1_c))
ug_k1_5d_c = ug_k1_3d_c[:, :, :, None, None]                 # (NM, Nz, N_inner, 1, 1)

dn_5d = dndlnM_arr[:, :, None, None, None]
b1_5d = bhalo_arr[:, :,  None, None, None]
b2_5d = b2_arr[:,   :,  None, None, None]

_DLNM = float(lnM_arr[1] - lnM_arr[0])

def _mint(f):
    return (f[0] * 0.5 + f[1:-1].sum(axis=0) + f[-1] * 0.5) * _DLNM

I_b1g1_pre_c = _mint(dn_5d * b1_5d * ug_k1_5d_c)   # (Nz, N_inner, 1, 1)
I_b2g1_pre_c = _mint(dn_5d * b2_5d * ug_k1_5d_c)

# Window functions for skew grid
gal_lmax_c        = int(np.ceil(np.max(ell_skew_arr_c) + np.max(ell_inner_arr_c))) + 10
cmb_lmax_c        = int(np.ceil(np.max(ell_skew_arr_c))) + 10
win_g_fn_c        = gal_window(lmax=gal_lmax_c)
win_cib353_skew_c = cmb_windows(BEAM_FWHM_CIB353, lmax=cmb_lmax_c)(ell_skew_arr_c)  # (NELL_C,)
win_y_skew_c      = cmb_windows(BEAM_FWHM_Y,       lmax=cmb_lmax_c)(ell_skew_arr_c)
w_g_k1_c          = win_g_fn_c(ell_inner_arr_c)[:, None, None]   # (N_inner, 1, 1)

print(f"  Precomputations done in {time.time()-t0:.1f} s", flush=True)


def _F2(k1, k2, k3):
    with np.errstate(divide="ignore", invalid="ignore"):
        cos12 = (k3**2 - k1**2 - k2**2) / (2.0*k1*k2)
        val   = 5./7. + 0.5*cos12*(k1/k2 + k2/k1) + 2./7.*cos12**2
    return np.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)


# ── precompute bispectrum geometry (_chunks_c) ─────────────────────────────────
# All geometry depends only on cosmology + fixed HOD (not on CIB/tSZ params),
# so it is computed once and inherited by all workers via fork.
print("\nPrecomputing bispectrum geometry (_chunks_c) ...", flush=True)
t_geo = time.time()

_chunks_c = []
for cs in range(0, NELL_C, ELL_CHUNK_SZ_C):
    ce      = min(cs + ELL_CHUNK_SZ_C, NELL_C)
    Ell     = ell_skew_arr_c[cs:ce]
    N_chunk = ce - cs

    ell2   = np.sqrt(Ell[None, None, :]**2 + ell_inner_arr_c[:, None, None]**2
                     + 2.0*Ell[None, None, :]*ell_inner_arr_c[:, None, None]*cos_th_c[None, :, None])
    k2_arr = ell2[None, :, :, :] / chi_arr[:, None, None, None]  # (Nz, N_inner, N_theta, chunk)
    k3_c   = Ell[None, :] / chi_arr[:, None]                      # (Nz, chunk)
    k1_bc  = k1_arr_c[:, :, None, None]                           # (Nz, N_inner, 1, 1)

    Pk2_c = Pk_lin.P(z_arr[:, None, None, None], np.maximum(k2_arr, 1e-8), grid=False)
    Pk1_c = np.broadcast_to(Pk1_pre_c[:, :, None, None], k2_arr.shape).copy()
    Pk3_c = np.broadcast_to(
        Pk_lin.P(z_arr[:, None], np.maximum(k3_c, 1e-8), grid=False)[:, None, None, :],
        k2_arr.shape).copy()

    F2_123 = _F2(k1_bc, k2_arr, k3_c[:, None, None, :])
    F2_132 = _F2(k1_bc, k3_c[:, None, None, :], k2_arr)
    F2_231 = _F2(k2_arr, k3_c[:, None, None, :], k1_bc)

    u_nfw_k2 = _u_nfw_nd(k2_arr)
    u_nfw_k3 = _u_nfw_nd(k3_c)
    ell2_filt = (ell2 >= FILTER_ELL_MIN) & (ell2 <= FILTER_ELL_MAX)
    w_g_ell2  = win_g_fn_c(ell2) * ell2_filt

    ug_k2 = (Wg_arr[None, :, None, None, None] / nbar_fix[None, :, None, None, None]
             * (Ncen_fix[:, None, None, None, None]
                + Nsat_fix[:, None, None, None, None] * u_nfw_k2))
    del u_nfw_k2

    I_b1g2 = _mint(dn_5d * b1_5d * ug_k2)
    I_g1g2 = _mint(dn_5d * ug_k1_5d_c * ug_k2)
    I_b2g2 = _mint(dn_5d * b2_5d * ug_k2)

    _chunks_c.append(dict(
        Ell=Ell, slice=slice(cs, ce),
        Pk1=Pk1_c, Pk2=Pk2_c, Pk3=Pk3_c,
        F2_123=F2_123, F2_132=F2_132, F2_231=F2_231,
        ug_k2=ug_k2, u_nfw_k3=u_nfw_k3,
        I_b1g2=I_b1g2, I_g1g2=I_g1g2, I_b2g2=I_b2g2,
        w_g_ell2=w_g_ell2,
    ))
    print(f"  chunk [{cs}:{ce}]  Ell={Ell[0]:.0f}–{Ell[-1]:.0f}", flush=True)

print(f"Geometry done in {time.time()-t_geo:.1f} s", flush=True)


# ── interpolation helpers ──────────────────────────────────────────────────────
def _interp_cross(cl_model):
    v = np.asarray(cl_model, dtype=float)
    if np.all(v > 0):
        return np.exp(np.interp(ell_log_arr, ell_model_log, np.log(v)))
    if np.all(v < 0):
        return -np.exp(np.interp(ell_log_arr, ell_model_log, np.log(-v)))
    return np.interp(ell_arr_full.astype(float), ell_model_arr, v)


def _interp_skew(vals):
    log_sk = np.log(ell_skew_arr_c)
    if np.all(vals > 0):
        return np.exp(np.interp(ell_log_arr, log_sk, np.log(vals)))
    if np.all(vals < 0):
        return -np.exp(np.interp(ell_log_arr, log_sk, np.log(-vals)))
    return np.interp(ell_arr_full.astype(float), ell_skew_arr_c, vals)


# ── per-sample worker ──────────────────────────────────────────────────────────
def _compute_one_sample(args):
    """
    Compute all 4 spectra for one parameter set.
    Geometry (_chunks_c, ug_fix, mgg_fix, etc.) is inherited via fork.
    Per-sample cost: CIB profiles, tSZ y-grids (cross + skew), mass integrals.
    """
    sample_idx, params_8 = args
    (log10_Mmin_CIB_s, log10_Meff_s, eta_max_s,
     P0_s, c500_s, beta_tsz_s, _, log10_SN_353_s) = params_8

    M_min_CIB_s = 10**log10_Mmin_CIB_s
    Meff_s_val  = 10**log10_Meff_s

    # CIB profiles at 353 GHz
    djc_353 = dj_central(M_arr, z_arr, planck_seds_6[CIB_FIDX_353],
                          Meff_s_val, eta_max_s, sigmaMh0, tau_CIB, zc_CIB,
                          sigma_logM_fixed, M_min_CIB_s)
    djs_353 = dj_sub(M_arr, z_arr, planck_seds_6[CIB_FIDX_353],
                     Meff_s_val, eta_max_s, sigmaMh0, tau_CIB, zc_CIB)

    # tSZ profiles on cross and skew grids
    y_cross = _build_y_grid(P0_s, c500_s, beta_tsz_s, ell_model_arr)   # (N_MODEL, NM, Nz)
    y_skew  = _build_y_grid(P0_s, c500_s, beta_tsz_s, ell_skew_arr_c)  # (NELL_C, NM, Nz)

    # ── g×CIB353 (vectorised over N_MODEL ells) ────────────────────────────────
    # djs_unw: (N_MODEL, NM, Nz)
    djs_unw  = djs_353[None, :, :] * unw_fix
    mcib     = integrate.simpson(
        dndlnM_arr[None,:,:] * bhalo_arr[None,:,:] * (djc_353[None,:,:] + djs_unw),
        x=lnM_arr, axis=1)                                              # (N_MODEL, Nz)
    int_1h_z = integrate.simpson(
        dndlnM_arr[None,:,:] * (djc_353[None,:,:]*sg_fix + djs_unw*ug_fix),
        x=lnM_arr, axis=1)                                              # (N_MODEL, Nz)
    Cl_gCIB_1h = integrate.simpson(int_1h_z * fact_zint[None,:], x=z_arr, axis=1)
    Cl_gCIB_2h = integrate.simpson(
        mgg_fix * mcib * fact_zint[None,:] * Pk_model.T, x=z_arr, axis=1)

    cl_sig       = _interp_cross(Cl_gCIB_1h + Cl_gCIB_2h) * conv_353 + 10**log10_SN_353_s * 1e-12
    th_gCIB353_s = cl_sig * w_g_cross * w_cib_cross                    # (Nell,)

    # ── g×y (vectorised over N_MODEL ells) ─────────────────────────────────────
    Mint_gy = integrate.simpson(
        dndlnM_arr[None,:,:] * ug_fix * y_cross, x=lnM_arr, axis=1)   # (N_MODEL, Nz)
    Mint_y  = integrate.simpson(
        dndlnM_arr[None,:,:] * bhalo_arr[None,:,:] * y_cross, x=lnM_arr, axis=1)
    Cl_gy_1h = integrate.simpson(Mint_gy * fact_zint[None,:], x=z_arr, axis=1)
    Cl_gy_2h = integrate.simpson(
        mgg_fix * Mint_y * fact_zint[None,:] * Pk_model.T, x=z_arr, axis=1)

    cl_gy   = _interp_cross(Cl_gy_1h + Cl_gy_2h)
    th_gy_s = cl_gy * w_g_cross * w_y_cross                            # (Nell,)

    # ── g²×CIB353 and g²×y (bispectrum, _chunks_c loop) ───────────────────────
    raw_CIB353_s = np.zeros(NELL_C)
    raw_y_s      = np.zeros(NELL_C)

    for ch in _chunks_c:
        sl       = ch['slice']
        Pk1      = ch['Pk1']
        Pk2      = ch['Pk2']
        Pk3      = ch['Pk3']
        F2_123   = ch['F2_123']
        F2_132   = ch['F2_132']
        F2_231   = ch['F2_231']
        ug_k2_ch = ch['ug_k2']
        u_nfw_k3 = ch['u_nfw_k3']
        I_b1g2   = ch['I_b1g2']
        I_g1g2   = ch['I_g1g2']
        I_b2g2   = ch['I_b2g2']
        w_g_ell2 = ch['w_g_ell2']

        I_b1g1 = np.broadcast_to(I_b1g1_pre_c, I_b1g2.shape)
        I_b2g1 = np.broadcast_to(I_b2g1_pre_c, I_b2g2.shape)

        def _bspec_for_u_T(u_T):
            """u_T: (NM, Nz, 1, 1, chunk). Returns (chunk,)."""
            I_1h   = _mint(dn_5d * ug_k1_5d_c * ug_k2_ch * u_T)
            I_b1T3 = _mint(dn_5d * b1_5d * u_T)
            I_g1T3 = _mint(dn_5d * ug_k1_5d_c * u_T)
            I_g2T3 = _mint(dn_5d * ug_k2_ch * u_T)
            I_b2T3 = _mint(dn_5d * b2_5d * u_T)
            B_tot = (
                I_1h
                + I_g1g2 * I_b1T3 * Pk3
                + I_g1T3 * I_b1g2 * Pk2
                + I_g2T3 * I_b1g1 * Pk1
                + 2*I_b1g1 * I_b1g2 * I_b1T3 * F2_123 * Pk1 * Pk2
                + 2*I_b1g1 * I_b1T3 * I_b1g2 * F2_132 * Pk1 * Pk3
                + 2*I_b1g2 * I_b1T3 * I_b1g1 * F2_231 * Pk2 * Pk3
                + I_b1g1 * I_b1g2 * I_b2T3 * Pk1 * Pk2
                + I_b1g1 * I_b1T3 * I_b2g2 * Pk1 * Pk3
                + I_b1g2 * I_b1T3 * I_b2g1 * Pk2 * Pk3
            )
            I_z    = integrate.simpson(fact_zint4d * B_tot, x=z_arr, axis=0)
            intg   = ell_inner_arr_c[:, None, None]**2 * w_g_k1_c * w_g_ell2 * I_z
            el_int = integrate.simpson(intg, x=ln_ell_inner_c, axis=0)
            return (1.0/(2.0*np.pi**2)) * integrate.simpson(el_int, x=theta_arr_c, axis=0)

        # Compton-y
        utSZ_k3 = y_skew[sl].transpose(1, 2, 0)   # (NM, Nz, chunk)
        raw_y_s[sl] = _bspec_for_u_T(utSZ_k3[:, :, None, None, :])

        # CIB353
        uCIB_k3 = conv_353 * (djc_353[:, :, None] + djs_353[:, :, None] * u_nfw_k3)
        raw_CIB353_s[sl] = _bspec_for_u_T(uCIB_k3[:, :, None, None, :])

    # Apply beam windows to skew spectra
    th_g2CIB353_s = raw_CIB353_s * win_cib353_skew_c   # (NELL_C,)
    th_g2y_s      = raw_y_s      * win_y_skew_c         # (NELL_C,)

    print(f"  sample {sample_idx:3d}  elapsed {time.time()-t0:.0f}s", flush=True)
    return sample_idx, th_gCIB353_s, th_gy_s, th_g2CIB353_s, th_g2y_s


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    # ── 1. Best-fit coarse ──────────────────────────────────────────────────────
    print("\n--- Best-fit coarse computation ---", flush=True)
    t_bf = time.time()
    bf_params = np.array([log10_Mmin_CIB_bf, log10_Meff_bf, eta_max_bf,
                          P0_bf, c500_bf, beta_tsz_bf, 0.0, log10_SN_353_bf])
    _, bf_gCIB353, bf_gy, bf_g2CIB353_raw, bf_g2y_raw = _compute_one_sample((-1, bf_params))
    print(f"  Best-fit coarse done in {(time.time()-t_bf)/60:.1f} min", flush=True)

    # ── 2. Posterior sampling ───────────────────────────────────────────────────
    print(f"\n--- Posterior sampling: {N_SAMPLES} samples, {N_WORKERS} workers ---", flush=True)
    t_ps = time.time()

    sample_args      = [(i, param_samples[i]) for i in range(N_SAMPLES)]
    all_gCIB353      = np.zeros((N_SAMPLES, len(ell_arr_full)))
    all_gy           = np.zeros((N_SAMPLES, len(ell_arr_full)))
    all_g2CIB353_raw = np.zeros((N_SAMPLES, NELL_C))
    all_g2y_raw      = np.zeros((N_SAMPLES, NELL_C))

    with Pool(N_WORKERS) as pool:
        for si, r_gCIB, r_gy, r_g2CIB, r_g2y in pool.map(_compute_one_sample, sample_args):
            all_gCIB353[si]      = r_gCIB
            all_gy[si]           = r_gy
            all_g2CIB353_raw[si] = r_g2CIB
            all_g2y_raw[si]      = r_g2y

    print(f"Posterior sampling done in {(time.time()-t_ps)/60:.1f} min", flush=True)

    # ── 3. Interpolate skew spectra to full ell grid ────────────────────────────
    bf_g2CIB353 = _interp_skew(bf_g2CIB353_raw)
    bf_g2y      = _interp_skew(bf_g2y_raw)

    all_g2CIB353 = np.zeros((N_SAMPLES, len(ell_arr_full)))
    all_g2y      = np.zeros((N_SAMPLES, len(ell_arr_full)))
    for si in range(N_SAMPLES):
        all_g2CIB353[si] = _interp_skew(all_g2CIB353_raw[si])
        all_g2y[si]      = _interp_skew(all_g2y_raw[si])

    # ── 4. Save ─────────────────────────────────────────────────────────────────
    out_path = os.path.join(THIS_DIR, "posteriorsampled_ComptonCIB_theory.npz")
    np.savez_compressed(
        out_path,
        ell_arr            = ell_arr_full.astype(int),
        ell_model_arr      = ell_model_arr.astype(int),
        ell_skew_arr_c     = ell_skew_arr_c,
        sample_params      = param_samples,
        n_samples          = np.array(N_SAMPLES),
        # Best-fit coarse
        th_bf_gCIB353      = bf_gCIB353,
        th_bf_gy           = bf_gy,
        th_bf_g2CIB353_raw = bf_g2CIB353_raw,
        th_bf_g2CIB353     = bf_g2CIB353,
        th_bf_g2y_raw      = bf_g2y_raw,
        th_bf_g2y          = bf_g2y,
        # Posterior samples
        th_samples_gCIB353  = all_gCIB353,
        th_samples_gy       = all_gy,
        th_samples_g2CIB353 = all_g2CIB353,
        th_samples_g2y      = all_g2y,
    )
    print(f"\nSaved {out_path}", flush=True)
    print(f"Total wall time: {(time.time()-t0)/60:.1f} min", flush=True)
