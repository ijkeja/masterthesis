#!/usr/bin/env python3
"""
Posterior-sampled skew spectra (g²×T_nu) for 100/143/217/353 GHz.

Does two things:
  1. Best-fit coarse-grid computation (for validation against fine-grid result)
  2. N_SAMPLES draws from the 90% posterior → skew spectra for each
     → posterior band on the theory prediction

Key speedups vs previous version:
  - Coarser grids: NELL=40, N_INNER=30, N_THETA=30 (grid volume 36k vs 216k)
  - All bispectrum geometry (k2, u_nfw_k2, ug_k2, Pk, F2, I_b1g2/g1g2/b2g2)
    is precomputed ONCE in _chunks_c before Pool starts, since it only depends
    on the ell/theta/chi grid and the fixed HOD (not on CIB/tSZ params).
  - Per-sample workers only compute CIB profiles + tSZ y-grid + the mass
    integrals that involve u_T (the T-field profile), then assemble B_tot.
  - Fast trapezoidal mass integration (_mint) instead of integrate.simpson.
  - Parallelism: Pool over parameter samples.

Output: posteriorsampled_skew_theory.npz
"""

import numpy as np, sys, time, os
from scipy import integrate
from scipy.special import sici
from multiprocessing import Pool

THIS_DIR   = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.join(THIS_DIR, "..")
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "halo_and_utils"))
import paths

from halomodel.config import z_arr, M_arr, lnM_arr, c_kms, h, H0
from halomodel.config import CIB_cc, CIB_to_dimless, y_to_dimless
from halomodel.config import prefac_y, x_arr, y_conv
from halomodel.cosmology import chi, H, Pk_lin
from halomodel.halo import dndlnM, bhalo, c_delta_c, r_delta_c, convert_M200c_to_M500c
from halomodel.galaxy import W_g, nbar_g, N_cen, N_sat
from halomodel.cib_MminCIB import dj_central, dj_sub, load_planck_seds
from utils.namaster import cmb_windows, gal_window
from utils.configuration import beam_fwhm_arcmin

t0 = time.time()
print("=== posteriorsampled_skew_compute.py ===", flush=True)

# ── posterior / best-fit parameters ───────────────────────────────────────────
FIT_PATH = os.path.join(_REPO_ROOT, "cross_spectra_reduced_fit", "dyn_blueTnu_cross_fixed.npz")
fit = np.load(FIT_PATH, allow_pickle=True)

(log10_Mmin_CIB_bf, log10_Meff_bf, eta_max_bf,
 P0_bf, c500_bf, beta_tsz_bf, *_) = fit["theta_best"]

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
param_samples = samples_all[chosen, :6]    # (N_SAMPLES, 6): skip SN_217/SN_353

print(f"Posterior: drawing {N_SAMPLES} / {len(samples_all)} equal-weighted samples", flush=True)

# ── grid settings ──────────────────────────────────────────────────────────────
LMAX          = 2499
ellmin         = 2
ell_arr_full   = np.arange(ellmin, LMAX + 1)
ell_log_arr    = np.log(ell_arr_full)

NELL_SKEW_C    = 40
N_INNER_ELL_C  = 30
N_THETA_C      = 30
ELL_CHUNK_SZ_C = 4
N_WORKERS      = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "2")) - 1)

ell_skew_arr_c  = np.unique(np.rint(np.geomspace(20.0, LMAX, NELL_SKEW_C)).astype(int)).astype(float)
ell_inner_arr_c = np.logspace(np.log10(20.0), np.log10(2499.0), N_INNER_ELL_C)
theta_arr_c     = np.linspace(0.0, np.pi, N_THETA_C)
ln_ell_inner_c  = np.log(ell_inner_arr_c)
cos_th_c        = np.cos(theta_arr_c)
NELL_C          = len(ell_skew_arr_c)

freqs       = [0, 1, 2, 3]
freq_labels = ["100", "143", "217", "353"]
N_FREQS     = 4

print(f"\nGrids: NELL={NELL_C}  N_INNER={N_INNER_ELL_C}  "
      f"N_THETA={N_THETA_C}  CHUNK_SZ={ELL_CHUNK_SZ_C}  N_WORKERS={N_WORKERS}", flush=True)

# ── halo-model precomputations ─────────────────────────────────────────────────
print("\nPrecomputing halo-model arrays ...", flush=True)

H_arr       = H(z_arr)
chi_arr     = chi(z_arr)
fact_zint   = chi_arr**2 * c_kms / H_arr
fact_zint4d = fact_zint[:, None, None, None]   # (Nz, 1, 1, 1) for broadcasting
dA_arr      = chi_arr / (1.0 + z_arr)
h_div       = h / 0.7

dndlnM_arr = dndlnM(M_arr, z_arr)
bhalo_arr  = bhalo(M_arr, z_arr)
b2_arr     = 0.412 - 2.143*bhalo_arr + 0.929*bhalo_arr**2 + 0.008*bhalo_arr**3

nfw_c_arr = np.zeros((len(M_arr), len(z_arr)))
for _iz, _z in enumerate(z_arr):
    nfw_c_arr[:, _iz] = c_delta_c(M_arr, _z)
nfw_r_arr  = r_delta_c(M_arr, z_arr, Delta=200)
nfw_rs_arr = nfw_r_arr / nfw_c_arr

M500c_grid, _, _, _ = convert_M200c_to_M500c(M_arr, z_arr)
Wg_arr      = W_g(z_arr)
planck_seds = load_planck_seds(z_arr)

# Fixed HOD
nbar_fix = nbar_g(z_arr, sigma_logM_fixed, alpha_s_fixed, M_min_gal, M1_prime)
Ncen_fix = N_cen(M_arr, sigma_logM_fixed, M_min_gal)
Nsat_fix = N_sat(M_arr, alpha_s_fixed, M1_prime, sigma_logM_fixed, M_min_gal)

# k1 arrays (coarse inner ell grid)
k1_arr_c  = ell_inner_arr_c[None, :] / chi_arr[:, None]     # (Nz, N_inner)
Pk1_pre_c = Pk_lin.P(z_arr[:, None], np.maximum(k1_arr_c, 1e-8), grid=False)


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


# Galaxy profile on k1 (fixed HOD)
u_nfw_k1_c  = _u_nfw_nd(k1_arr_c)                              # (NM, Nz, N_inner)
ug_k1_3d_c  = (Wg_arr[None, :, None] / nbar_fix[None, :, None]
                * (Ncen_fix[:, None, None] + Nsat_fix[:, None, None] * u_nfw_k1_c))
ug_k1_5d_c  = ug_k1_3d_c[:, :, :, None, None]                 # (NM, Nz, N_inner, 1, 1)

# 5D broadcast views of halo-model arrays (zero-copy)
dn_5d = dndlnM_arr[:, :, None, None, None]
b1_5d = bhalo_arr[:, :,  None, None, None]
b2_5d = b2_arr[:,   :,  None, None, None]

# Fast trapezoidal mass integrator (lnM_arr must be uniformly spaced)
_DLNM = float(lnM_arr[1] - lnM_arr[0])

def _mint(f):
    return (f[0] * 0.5 + f[1:-1].sum(axis=0) + f[-1] * 0.5) * _DLNM

# Module-level k1 integrals (fixed HOD, broadcast into chunk shapes later)
I_b1g1_pre_c = _mint(dn_5d * b1_5d * ug_k1_5d_c)             # (Nz, N_inner, 1, 1)
I_b2g1_pre_c = _mint(dn_5d * b2_5d * ug_k1_5d_c)             # (Nz, N_inner, 1, 1)

# Window functions (coarse grid)
gal_lmax_c    = int(np.ceil(np.max(ell_skew_arr_c) + np.max(ell_inner_arr_c))) + 10
cmb_lmax_c    = int(np.ceil(np.max(ell_skew_arr_c))) + 10
win_g_fn_c    = gal_window(lmax=gal_lmax_c)
win_cmb_arr_c = np.array([cmb_windows(beam_fwhm_arcmin[f], lmax=cmb_lmax_c)(ell_skew_arr_c)
                           for f in freqs])                    # (N_FREQS, NELL_C)
w_g_k1_c      = win_g_fn_c(ell_inner_arr_c)[:, None, None]   # (N_inner, 1, 1)

print(f"  Halo-model precomputations done in {time.time()-t0:.1f} s", flush=True)


def _F2(k1, k2, k3):
    with np.errstate(divide="ignore", invalid="ignore"):
        cos12 = (k3**2 - k1**2 - k2**2) / (2.0*k1*k2)
        val   = 5./7. + 0.5*cos12*(k1/k2 + k2/k1) + 2./7.*cos12**2
    return np.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)


# ── precompute all bispectrum geometry, stored in _chunks_c ───────────────────
# Everything here is independent of CIB/tSZ params and fixed HOD,
# so it is computed once and inherited by all workers via fork.
print("\nPrecomputing bispectrum geometry (_chunks_c) ...", flush=True)
t_geo = time.time()

_chunks_c = []
for cs in range(0, NELL_C, ELL_CHUNK_SZ_C):
    ce      = min(cs + ELL_CHUNK_SZ_C, NELL_C)
    Ell     = ell_skew_arr_c[cs:ce]           # (chunk,)
    N_chunk = ce - cs

    # ell2: (N_inner, N_theta, chunk)
    ell2 = np.sqrt(Ell[None, None, :]**2 + ell_inner_arr_c[:, None, None]**2
                   + 2.0*Ell[None, None, :]*ell_inner_arr_c[:, None, None]*cos_th_c[None, :, None])

    k2_arr = ell2[None, :, :, :] / chi_arr[:, None, None, None]  # (Nz, N_inner, N_theta, chunk)
    k3_c   = Ell[None, :] / chi_arr[:, None]                      # (Nz, chunk)
    k1_bc  = k1_arr_c[:, :, None, None]                           # (Nz, N_inner, 1, 1)

    Pk2_c = Pk_lin.P(z_arr[:, None, None, None],
                      np.maximum(k2_arr, 1e-8), grid=False)        # (Nz, N_inner, N_theta, chunk)
    Pk1_c = np.broadcast_to(Pk1_pre_c[:, :, None, None],
                              k2_arr.shape).copy()                  # (Nz, N_inner, N_theta, chunk)
    Pk3_c = np.broadcast_to(
        Pk_lin.P(z_arr[:, None], np.maximum(k3_c, 1e-8),
                  grid=False)[:, None, None, :],
        k2_arr.shape).copy()

    F2_123 = _F2(k1_bc, k2_arr, k3_c[:, None, None, :])
    F2_132 = _F2(k1_bc, k3_c[:, None, None, :], k2_arr)
    F2_231 = _F2(k2_arr, k3_c[:, None, None, :], k1_bc)

    u_nfw_k2 = _u_nfw_nd(k2_arr)              # (NM, Nz, N_inner, N_theta, chunk)
    u_nfw_k3 = _u_nfw_nd(k3_c)                # (NM, Nz, chunk)
    ell2_filt = (ell2 >= 20.0) & (ell2 <= 2499.0)
    w_g_ell2  = win_g_fn_c(ell2) * ell2_filt  # (N_inner, N_theta, chunk)

    # Galaxy profile at k2 — fixed HOD means this never changes
    ug_k2 = (Wg_arr[None, :, None, None, None] / nbar_fix[None, :, None, None, None]
             * (Ncen_fix[:, None, None, None, None]
                + Nsat_fix[:, None, None, None, None] * u_nfw_k2))
    del u_nfw_k2

    # Precomputed mass integrals that don't involve u_T (fixed HOD)
    I_b1g2 = _mint(dn_5d * b1_5d * ug_k2)           # (Nz, N_inner, N_theta, chunk)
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

print(f"Geometry precomputation done in {time.time()-t_geo:.1f} s", flush=True)


# ── tSZ y-grid builder (still per sample; not precomputed) ────────────────────
def _build_y_skew_grid_coarse(P0_s, c500_s, beta_tsz_s):
    """Returns (NELL_C, NM, Nz)."""
    _M500t  = M500c_grid / B_TSZ
    _r500   = r_delta_c(_M500t, z_arr, Delta=500)
    _l500   = dA_arr[None, :] / _r500
    _prefac = y_conv * prefac_y * 4.0 * np.pi * _r500 / _l500**2
    _tsz_C  = ((1.65 * h_div**2 * (H_arr / H0)**(8./3.))[None, :]
                * (h_div * _M500t / 3.0e14)**(2./3. + 0.12))
    _pres_x = (P0_s * (c500_s * x_arr)**(-GAMMA_TSZ)
               * (1.0 + (c500_s * x_arr)**alpha_tsz)
               ** ((GAMMA_TSZ - beta_tsz_s) / alpha_tsz))
    _pres_g = _tsz_C[:, :, None] * _pres_x[None, None, :]
    chunks  = []
    for _s in range(0, NELL_C, 8):
        _ec   = ell_skew_arr_c[_s:_s+8]
        _sa   = _ec[:, None, None, None] * x_arr[None, None, None, :] / _l500[None, :, :, None]
        _intg = x_arr[None, None, None, :]**2 * np.sinc(_sa/np.pi) * _pres_g[None, :, :, :]
        chunks.append(integrate.simpson(_intg, x=x_arr, axis=3) * _prefac[None, :, :])
    return np.concatenate(chunks, axis=0)   # (NELL_C, NM, Nz)


# ── per-sample worker ──────────────────────────────────────────────────────────
def _compute_one_sample(args):
    """
    Compute coarse-grid total skew for one parameter set.
    All geometry (_chunks_c, ug_k1_5d_c, dn_5d, etc.) is inherited via fork.
    Per-sample cost: CIB profiles + tSZ y-grid + u_T mass integrals.
    """
    sample_idx, params_6 = args
    log10_Mmin_CIB_s, log10_Meff_s, eta_max_s, P0_s, c500_s, beta_tsz_s = params_6

    M_min_CIB_s = 10**log10_Mmin_CIB_s
    Meff_s_val  = 10**log10_Meff_s

    djc_s = [dj_central(M_arr, z_arr, planck_seds[f],
                         Meff_s_val, eta_max_s, sigmaMh0, tau_CIB, zc_CIB,
                         sigma_logM_fixed, M_min_CIB_s)
             for f in freqs]
    djs_s = [dj_sub(M_arr, z_arr, planck_seds[f],
                     Meff_s_val, eta_max_s, sigmaMh0, tau_CIB, zc_CIB)
             for f in freqs]

    y_grid_s = _build_y_skew_grid_coarse(P0_s, c500_s, beta_tsz_s)  # (NELL_C, NM, Nz)

    raw_CIB_s = np.zeros((N_FREQS, NELL_C))
    raw_tSZ_s = np.zeros(NELL_C)
    tSZ_done  = False

    for ch in _chunks_c:
        sl       = ch['slice']
        Pk1      = ch['Pk1']        # (Nz, N_inner, N_theta, chunk)
        Pk2      = ch['Pk2']
        Pk3      = ch['Pk3']
        F2_123   = ch['F2_123']
        F2_132   = ch['F2_132']
        F2_231   = ch['F2_231']
        ug_k2    = ch['ug_k2']      # (NM, Nz, N_inner, N_theta, chunk)
        u_nfw_k3 = ch['u_nfw_k3']  # (NM, Nz, chunk)
        I_b1g2   = ch['I_b1g2']    # (Nz, N_inner, N_theta, chunk)
        I_g1g2   = ch['I_g1g2']
        I_b2g2   = ch['I_b2g2']
        w_g_ell2 = ch['w_g_ell2']  # (N_inner, N_theta, chunk)

        I_b1g1 = np.broadcast_to(I_b1g1_pre_c, I_b1g2.shape)
        I_b2g1 = np.broadcast_to(I_b2g1_pre_c, I_b2g2.shape)

        utSZ_k3 = y_grid_s[sl].transpose(1, 2, 0)   # (NM, Nz, chunk)

        def _bspec_for_u_T(u_T):
            """
            u_T: (NM, Nz, 1, 1, chunk) — combined CIB+tSZ (or raw tSZ) profile.
            Returns skew_chunk of shape (chunk,).
            """
            I_1h   = _mint(dn_5d * ug_k1_5d_c * ug_k2 * u_T)  # (Nz, Ni, Nt, chunk)
            I_b1T3 = _mint(dn_5d * b1_5d * u_T)                # (Nz, 1,  1,  chunk)
            I_g1T3 = _mint(dn_5d * ug_k1_5d_c * u_T)           # (Nz, Ni, 1,  chunk)
            I_g2T3 = _mint(dn_5d * ug_k2 * u_T)                # (Nz, Ni, Nt, chunk)
            I_b2T3 = _mint(dn_5d * b2_5d * u_T)                # (Nz, 1,  1,  chunk)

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

        # tSZ: raw (no y_to_dimless, no CMB window — applied at assembly)
        u_tSZ = utSZ_k3[:, :, None, None, :]
        raw_tSZ_s[sl] = _bspec_for_u_T(u_tSZ)

        # CIB per frequency
        for fi, f in enumerate(freqs):
            uCIB = (CIB_cc[f] * CIB_to_dimless[f]
                    * (djc_s[fi][:, :, None] + djs_s[fi][:, :, None] * u_nfw_k3))
            raw_CIB_s[fi, sl] = _bspec_for_u_T(uCIB[:, :, None, None, :])

    # Apply CMB window and frequency conversion
    result = np.zeros((N_FREQS, NELL_C))
    for fi in range(N_FREQS):
        result[fi] = (raw_CIB_s[fi] + raw_tSZ_s * y_to_dimless[fi]) * win_cmb_arr_c[fi]

    print(f"  sample {sample_idx:3d}  elapsed {time.time()-t0:.0f}s", flush=True)
    return sample_idx, result, raw_CIB_s, raw_tSZ_s


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── 1. Best-fit coarse ────────────────────────────────────────────────────
    print(f"\n--- Best-fit coarse computation ---", flush=True)
    t_bf = time.time()
    bf_params = np.array([log10_Mmin_CIB_bf, log10_Meff_bf, eta_max_bf,
                           P0_bf, c500_bf, beta_tsz_bf])
    _, bf_total, bf_raw_CIB, bf_raw_tSZ = _compute_one_sample((-1, bf_params))

    bf_CIB = np.zeros((N_FREQS, NELL_C))
    bf_tSZ = np.zeros((N_FREQS, NELL_C))
    for fi in range(N_FREQS):
        bf_CIB[fi] = bf_raw_CIB[fi] * win_cmb_arr_c[fi]
        bf_tSZ[fi] = bf_raw_tSZ * y_to_dimless[fi] * win_cmb_arr_c[fi]
    print(f"  Best-fit coarse done in {(time.time()-t_bf)/60:.1f} min", flush=True)

    # ── 2. Posterior sampling ─────────────────────────────────────────────────
    print(f"\n--- Posterior sampling: {N_SAMPLES} samples, {N_WORKERS} workers ---",
          flush=True)
    t_ps = time.time()

    sample_args   = [(i, param_samples[i]) for i in range(N_SAMPLES)]
    all_total_raw = np.zeros((N_SAMPLES, N_FREQS, NELL_C))

    with Pool(N_WORKERS) as pool:
        for si, result, _, __ in pool.map(_compute_one_sample, sample_args):
            all_total_raw[si] = result

    print(f"Posterior sampling done in {(time.time()-t_ps)/60:.1f} min", flush=True)

    # ── 3. Interpolate to full ell grid ───────────────────────────────────────
    log_skew_c = np.log(ell_skew_arr_c)

    def _interp_smooth(vals):
        if np.all(vals > 0):
            return np.exp(np.interp(ell_log_arr, log_skew_c, np.log(vals)))
        if np.all(vals < 0):
            return -np.exp(np.interp(ell_log_arr, log_skew_c, np.log(-vals)))
        return np.interp(ell_arr_full, ell_skew_arr_c, vals)

    bf_total_smooth = {lbl: _interp_smooth(bf_total[fi])  for fi, lbl in enumerate(freq_labels)}
    bf_CIB_smooth   = {lbl: _interp_smooth(bf_CIB[fi])    for fi, lbl in enumerate(freq_labels)}
    bf_tSZ_smooth   = {lbl: _interp_smooth(bf_tSZ[fi])    for fi, lbl in enumerate(freq_labels)}

    samples_smooth = {}
    for fi, lbl in enumerate(freq_labels):
        arr = np.zeros((N_SAMPLES, len(ell_arr_full)))
        for si in range(N_SAMPLES):
            arr[si] = _interp_smooth(all_total_raw[si, fi])
        samples_smooth[lbl] = arr

    # ── 4. Save ───────────────────────────────────────────────────────────────
    out_path = os.path.join(THIS_DIR, "posteriorsampled_skew_theory.npz")
    np.savez_compressed(
        out_path,
        ell_skew_arr_c = ell_skew_arr_c,
        ell_arr        = ell_arr_full.astype(int),
        sample_params  = param_samples,
        n_samples      = np.array(N_SAMPLES),
        **{f"th_bf_coarse_{lbl}_raw":    bf_total[fi]         for fi, lbl in enumerate(freq_labels)},
        **{f"th_bf_coarse_{lbl}":        bf_total_smooth[lbl] for lbl in freq_labels},
        **{f"th_bf_coarseCIB_{lbl}_raw": bf_CIB[fi]          for fi, lbl in enumerate(freq_labels)},
        **{f"th_bf_coarseCIB_{lbl}":     bf_CIB_smooth[lbl]  for lbl in freq_labels},
        **{f"th_bf_coarsetSZ_{lbl}_raw": bf_tSZ[fi]          for fi, lbl in enumerate(freq_labels)},
        **{f"th_bf_coarsetSZ_{lbl}":     bf_tSZ_smooth[lbl]  for lbl in freq_labels},
        **{f"th_samples_{lbl}":          samples_smooth[lbl]  for lbl in freq_labels},
    )
    print(f"\nSaved {out_path}", flush=True)
    print(f"Total wall time: {(time.time()-t0)/60:.1f} min", flush=True)
