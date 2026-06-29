#!/usr/bin/env python3
"""
Plot dynesty results for the joint g×(CIB+tSZ) fit (10 free params).
  HOD fixed; free: 6 CIB + 4 tSZ (no shot noise)
  Data: g×T at 100/143/217/353 GHz, ell 600-2500

Produces:
  1. 4 spectra + normalised residuals
  2. Corner plot (posterior)
  3. Trace plot
  4. Chi2 contribution per frequency (bar chart)
"""

import os
os.environ["PATH"] = ("/cvmfs/hpc.rug.nl/versions/2023.01/rocky8/x86_64/amd/zen3/software/"
                      "texlive/20230313-GCC-11.3.0/bin/x86_64-linux:" + os.environ.get("PATH", ""))
import sys

_HERE      = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.join(_HERE, "..")
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "halo_and_utils"))
import paths

import corner
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.cm as cm
from matplotlib.colors import LogNorm
import numpy as np
import healpy as hp
from scipy import integrate
from scipy.special import sici
from scipy.linalg import cho_factor, solve_triangular
from scipy.stats import gaussian_kde
import pymaster as nmt

from halomodel.config import z_arr, M_arr, lnM_arr, c_kms, h, H0
from halomodel.config import CIB_cc, CIB_to_dimless, y_to_dimless
from halomodel.config import prefac_y, x_arr, y_conv
from halomodel.cosmology import chi, H, Pk_lin
from halomodel.halo import dndlnM, bhalo, c_delta_c, r_delta_c, convert_M200c_to_M500c
from halomodel.galaxy import W_g, nbar_g, N_cen, N_sat
from halomodel.cib_MminCIB import dj_central, dj_sub, load_planck_seds
from utils.configuration import beam_fwhm_arcmin

matplotlib.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 15,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

# ── paths ──────────────────────────────────────────────────────────────────────
THIS_DIR = _HERE
FIT_PATH = os.path.join(THIS_DIR, "dyn_blueTnu_cross.npz")
COV_PATH = os.path.join(_REPO_ROOT, "measurements_covariance", "gaussian", "blue_cov_gaussian.npz")
OUT_DIR  = THIS_DIR

freq_labels = ["100", "143", "217", "353"]
WS_PATHS    = [paths.WS_PATHS[f] for f in freq_labels]
freqs       = [0, 1, 2, 3]

CORNER_COLOR = "steelblue"
COLORS = {"100": "darkblue", "143": "darkorange", "217": "tab:green", "353": "tab:red"}
FREQ_COLORS  = [COLORS[f] for f in freq_labels]   # kept for chi2/trace panels
# 100/143 have negative values → symlog; 217/353 all-positive → log
YSCALE = {"100": "symlog", "143": "symlog", "217": "log", "353": "log"}
SYMLOG_LINTHRESH = 1e-15

# Permutation from sampled order (CIB,tSZ,gal,SN) → display order (gal,CIB,tSZ,SN)
_PARAM_ORDER = [10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13]

PARAM_LABELS = [
    # gal
    r"$\log_{10} M_\mathrm{min}^\mathrm{gal}$",  r"$\log_{10}M_1'$",
    # CIB
    r"$\log_{10} M_\mathrm{min}^\mathrm{CIB}$", r"$\log_{10}M_\mathrm{peak}$",
    r"$\sigma_M^\mathrm{CIB}$",                  r"$\eta_{\max}$",
    r"$\tau$",                                    r"$z_c$",
    # tSZ
    r"$P_0$",                                     r"$c_{500}$",
    r"$\alpha$",                                  r"$\beta$",
    # SN
    r"$\log_{10}(10^{-13}\,A^\mathrm{SN}_\mathrm{217})$",
    r"$\log_{10}(10^{-12}\,A^\mathrm{SN}_\mathrm{353})$",
]

# ── model settings ─────────────────────────────────────────────────────────────
LMAX = 2499; ellmin = 2; NELL = 160; NSIDE = 2048
B_tsz_fixed     = 1.25
gamma_tsz_fixed = 0.31
sigma_logM_fixed = 1.0
alpha_s_fixed    = 0.4

ell_arr         = np.arange(ellmin, LMAX+1)
ell_log_arr     = np.log(ell_arr)
ell_model_arr   = np.unique(np.rint(np.geomspace(ellmin, LMAX, NELL)).astype(int)).astype(float)
ell_model_log   = np.log(ell_model_arr)
N_MODEL         = len(ell_model_arr)


def savefig(fig, base, dpi=200):
    path = base + ".pdf"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    png = base + ".png"
    if os.path.exists(png):
        os.remove(png)
    print(f"Saved {path}", flush=True)


def posterior_range_table(samples, qlo=0.001, qhi=0.999, pad=0.18):
    ranges = []
    for i in range(samples.shape[1]):
        lo = np.quantile(samples[:, i], qlo)
        hi = np.quantile(samples[:, i], qhi)
        p  = pad * (hi - lo)
        ranges.append((lo - p, hi + p))
    return ranges


def replace_diagonal_with_kde(fig, samples, ranges):
    ndim = samples.shape[1]
    axes = np.array(fig.axes).reshape((ndim, ndim))
    for i in range(ndim):
        ax = axes[i, i]
        xlabel = ax.get_xlabel(); title = ax.get_title()
        xmin, xmax = ranges[i]
        xgrid = np.linspace(xmin, xmax, 500)
        ax.cla()
        try:
            kde = gaussian_kde(samples[:, i])
            d   = kde(xgrid)
            ax.plot(xgrid, d, color=CORNER_COLOR, lw=1.5)
            ax.set_ylim(0, d.max() * 1.18)
        except Exception:
            pass
        ax.set_xlim(xmin, xmax); ax.set_yticks([])
        ax.set_xlabel(xlabel); ax.set_title(title, fontsize=7)


# ── halo model precomputation ──────────────────────────────────────────────────
print("Starting precomputations ...", flush=True)
dndlnM_arr = dndlnM(M_arr, z_arr); bhalo_arr = bhalo(M_arr, z_arr)
H_arr      = H(z_arr); chi_arr = chi(z_arr)
fact_zint  = chi_arr**2 * c_kms / H_arr
fact_2h    = dndlnM_arr * bhalo_arr

nfw_c_arr = np.zeros((len(M_arr), len(z_arr)))
for iz, z in enumerate(z_arr):
    nfw_c_arr[:, iz] = c_delta_c(M_arr, z)
nfw_r_arr      = r_delta_c(M_arr, z_arr, Delta=200)
nfw_rs_arr     = nfw_r_arr / nfw_c_arr
nfw_prefac_arr = 1.0 / (np.log1p(nfw_c_arr) - nfw_c_arr/(1.0+nfw_c_arr))

M500c_grid, _, _, _ = convert_M200c_to_M500c(M_arr, z_arr)
dA_arr    = chi_arr / (1.0 + z_arr)
h_div     = h / 0.7
x_arr_4d  = x_arr[None, None, None, :]
tsz_x2    = x_arr**2

k_model_arr      = (ell_model_arr[None,:]+0.5) / chi_arr[:,None]
Pk_lin_model_arr = Pk_lin.P(z_arr[:,None], np.maximum(k_model_arr, 1e-8), grid=False)
Wg_arr           = W_g(z_arr)
planck_sed_freq  = load_planck_seds(z_arr)

# Window functions (beam × pixwin)
pixwin   = hp.pixwin(NSIDE, lmax=LMAX)
gT_windows = []
for f in freqs:
    beam = hp.gauss_beam(np.radians(beam_fwhm_arcmin[f]/60.0), lmax=LMAX)
    gT_windows.append(beam * pixwin**2)

# Load workspaces
workspaces = []
for path in WS_PATHS:
    ws = nmt.NmtWorkspace(); ws.read_from(path)
    workspaces.append(ws)

print("Precomputations done.", flush=True)


def u_NFW_precomputed(k_arr_z):
    mu   = nfw_rs_arr * k_arr_z[None,:]
    mu_c = mu * (1.0 + nfw_c_arr)
    Si_mu,  Ci_mu  = sici(mu)
    Si_muc, Ci_muc = sici(mu_c)
    return nfw_prefac_arr * (
        np.sin(mu)*(Si_muc-Si_mu) + np.cos(mu)*(Ci_muc-Ci_mu)
        - np.sin(nfw_c_arr*mu) / (mu*(1.0+nfw_c_arr)))


def interp_loglog_to_full(values):
    values = np.asarray(values, dtype=float)
    if np.all(values > 0.0):
        return np.exp(np.interp(ell_log_arr, ell_model_log, np.log(values)))
    if np.all(values < 0.0):
        return -np.exp(np.interp(ell_log_arr, ell_model_log, np.log(-values)))
    return np.interp(ell_arr, ell_model_arr, values)


def _y_grid(ells, P0, c500, alpha_tsz, beta_tsz, chunk_size=16):
    M500t  = M500c_grid / B_tsz_fixed
    r500   = r_delta_c(M500t, z_arr, Delta=500)
    l500   = dA_arr[None,:] / r500
    prefac = y_conv * prefac_y * 4.0 * np.pi * r500 / (l500**2)
    pres_x = (P0 * (c500 * x_arr)**(-gamma_tsz_fixed)
              * (1.0 + (c500 * x_arr)**alpha_tsz)
              ** ((gamma_tsz_fixed - beta_tsz) / alpha_tsz))
    tsz_C_grid = (
        (1.65 * h_div**2 * (H_arr/H0)**(8.0/3.0))[None,:]
        * (h_div * M500t / 3.0e14)**(2.0/3.0 + 0.12)
    )
    pres_g = tsz_C_grid[:,:,None] * pres_x[None,None,:]
    out = []
    for s in range(0, len(ells), chunk_size):
        ec   = ells[s:s+chunk_size]
        val  = ec[:,None,None,None] * x_arr_4d / l500[None,:,:,None]
        sinc = np.sinc(val / np.pi)
        intg = tsz_x2[None,None,None,:] * sinc * pres_g[None,:,:,:]
        out.append(integrate.simpson(intg, x=x_arr, axis=3) * prefac[None,:,:])
    return np.concatenate(out, axis=0)  # (N_ell, NM, Nz)


def model_wrapper(theta):
    (log10_M_min_CIB, log10_Meff, sigmaMh0, eta_max, tau_CIB, zc_CIB,
     P0, c500, alpha_tsz, beta_tsz,
     log10_M_min_gal, log10_M1_prime,
     log10_SN_217, log10_SN_353) = theta

    log10_SN  = [log10_SN_217, log10_SN_353]  # only 217/353
    M_min_CIB = 10**log10_M_min_CIB
    Meff      = 10**log10_Meff
    M_min_HOD = 10**log10_M_min_gal
    M1_prime  = 10**log10_M1_prime

    nbar_arr = nbar_g(z_arr, sigma_logM_fixed, alpha_s_fixed, M_min_HOD, M1_prime)
    Ncen_arr = N_cen(M_arr, sigma_logM_fixed, M_min_HOD)
    Nsat_arr = N_sat(M_arr, alpha_s_fixed, M1_prime, sigma_logM_fixed, M_min_HOD)
    c_gal    = Wg_arr[None,:] / nbar_arr[None,:] * Ncen_arr[:,None]

    # CIB emission per frequency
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

    # tSZ y-profile grid
    y_grid = _y_grid(ell_model_arr.astype(float), P0, c500, alpha_tsz, beta_tsz)

    Cl_gCIB_1h = [np.zeros(N_MODEL) for _ in freqs]
    Cl_gCIB_2h = [np.zeros(N_MODEL) for _ in freqs]
    Cl_gtSZ_1h  = np.zeros(N_MODEL)
    Cl_gtSZ_2h  = np.zeros(N_MODEL)

    for i in range(N_MODEL):
        k     = k_model_arr[:,i]
        u_nfw = u_NFW_precomputed(k)
        s_gal = Wg_arr[None,:] / nbar_arr[None,:] * Nsat_arr[:,None] * u_nfw
        u_gal = c_gal + s_gal
        y     = y_grid[i]

        Mint_g       = integrate.simpson(fact_2h * u_gal,        x=lnM_arr, axis=0)
        Mint_tSZ     = integrate.simpson(fact_2h * y,             x=lnM_arr, axis=0)
        Mint_gtSZ_1h = integrate.simpson(dndlnM_arr * u_gal * y, x=lnM_arr, axis=0)
        pk = Pk_lin_model_arr[:,i]
        Cl_gtSZ_1h[i] = integrate.simpson(Mint_gtSZ_1h * fact_zint, x=z_arr)
        Cl_gtSZ_2h[i] = integrate.simpson(Mint_g * Mint_tSZ * fact_zint * pk, x=z_arr)

        for j in range(len(freqs)):
            c_cib = djc_list[j]
            s_cib = djs_list[j] * u_nfw
            Mint_gCIB_1h = integrate.simpson(
                dndlnM_arr * (c_cib*s_gal + c_gal*s_cib + s_cib*s_gal),
                x=lnM_arr, axis=0)
            Mint_CIB = integrate.simpson(fact_2h * (c_cib+s_cib), x=lnM_arr, axis=0)
            Cl_gCIB_1h[j][i] = integrate.simpson(Mint_gCIB_1h * fact_zint, x=z_arr)
            Cl_gCIB_2h[j][i] = integrate.simpson(Mint_g * Mint_CIB * fact_zint * pk, x=z_arr)

    out = {}
    for j, f in enumerate(freqs):
        lbl = freq_labels[j]
        Cl_gCIB = CIB_cc[f] * CIB_to_dimless[f] * interp_loglog_to_full(
            Cl_gCIB_1h[j] + Cl_gCIB_2h[j])
        Cl_gtSZ = y_to_dimless[f] * interp_loglog_to_full(Cl_gtSZ_1h + Cl_gtSZ_2h)

        Cl_gT = np.zeros(LMAX+1)
        Cl_gT[ellmin:LMAX+1] = Cl_gCIB + Cl_gtSZ
        Cl_gT_conv = gT_windows[j] * Cl_gT
        if j < 2:  # 100/143 GHz: no shot noise
            out[lbl] = Cl_gT_conv[ellmin:]
        else:      # 217/353 GHz
            sn_factor = 1e-13 if j == 2 else 1e-12  # 217: 1e-13, 353: 1e-12
            out[lbl] = Cl_gT_conv[ellmin:] + 10**log10_SN[j-2] * sn_factor
    return out


# ── load fit results ───────────────────────────────────────────────────────────
print("Loading fit results ...", flush=True)
fit = np.load(FIT_PATH, allow_pickle=True)

theta_best   = fit["theta_best"]
theta_median = fit["theta_median"]
theta_lower  = fit["theta_lower"]
theta_upper  = fit["theta_upper"]
theta_equal  = fit["theta_equal"]
samples      = fit["samples"]
logl         = fit["logl"]
logwt        = fit["logwt"]
logz         = fit["logz"]
logzerr      = fit["logzerr"]
nlive        = int(fit["nlive"])
chi2_best    = float(fit["chi2_best"])
dof          = int(fit["dof"])
ell_eff      = fit["ell_eff"]
ndim         = samples.shape[1]

fit_masks = {
    "100": fit["fit_ell_mask_100"],
    "143": fit["fit_ell_mask_143"],
    "217": fit["fit_ell_mask_217"],
    "353": fit["fit_ell_mask_353"],
}

# ── load covariance + data ─────────────────────────────────────────────────────
cov_data = np.load(COV_PATH)
ells_obs = cov_data["ell_eff"]
n_sims   = cov_data[f"sims_gT{freq_labels[0]}"].shape[0]

data_all  = {lbl: cov_data[f"data_gT{lbl}"] for lbl in freq_labels}
sims_all  = {lbl: cov_data[f"sims_gT{lbl}"]  for lbl in freq_labels}

# Joint covariance
sims_joint = np.concatenate(
    [sims_all[lbl][:, fit_masks[lbl]] for lbl in freq_labels], axis=1)
C       = np.cov(sims_joint, rowvar=False, ddof=1)
n_bins  = sims_joint.shape[1]
hartlap = (n_sims - n_bins - 2) / (n_sims - 1)
C_corr  = C / hartlap
cho     = cho_factor(C_corr, lower=True)
print(f"n_sims={n_sims}, n_bins={n_bins}, Hartlap={hartlap:.4f}", flush=True)

n_per = {lbl: int(fit_masks[lbl].sum()) for lbl in freq_labels}

# Per-frequency sigma from simulations — all ell bins (for plotting)
sigma_disp = {}
n_f = {lbl: int(fit_masks[lbl].sum()) for lbl in freq_labels}
cum = 0
for lbl in freq_labels:
    nf = n_f[lbl]
    # error bars use raw sample covariance diagonal
    sd_all  = np.std(sims_all[lbl], axis=0, ddof=1)
    sigma_disp[lbl] = sd_all
    cum += nf

# ── compute best-fit theory ────────────────────────────────────────────────────
print("Computing best-fit theory ...", flush=True)
th_best   = model_wrapper(theta_best)
th_median = model_wrapper(theta_median)

data_vec = np.concatenate([data_all[lbl][fit_masks[lbl]] for lbl in freq_labels])
th_vec   = np.concatenate([np.interp(ells_obs[fit_masks[lbl]], ell_arr, th_best[lbl])
                            for lbl in freq_labels])
res_vec  = data_vec - th_vec
y_vec    = solve_triangular(cho[0], res_vec, lower=cho[1])
chi2_check = float(np.sum(y_vec**2))
print(f"chi2 = {chi2_check:.1f}  dof = {dof}  chi2/dof = {chi2_check/dof:.3f}", flush=True)

# Per-frequency chi2 (block-diagonal, using Hartlap-corrected blocks)
chi2_per_freq = {}
cum = 0
for lbl in freq_labels:
    nf = n_f[lbl]
    C_block  = C_corr[cum:cum+nf, cum:cum+nf]
    th_fit   = np.interp(ells_obs[fit_masks[lbl]], ell_arr, th_best[lbl])
    r_block  = data_all[lbl][fit_masks[lbl]] - th_fit
    y_block  = solve_triangular(cho_factor(C_block, lower=True)[0], r_block, lower=True)
    chi2_per_freq[lbl] = float(np.sum(y_block**2))
    cum += nf

print("\nPer-frequency chi2 (block-diagonal):", flush=True)
for lbl in freq_labels:
    nf = n_f[lbl]
    c2 = chi2_per_freq[lbl]
    print(f"  {lbl} GHz: chi2 = {c2:.1f} / {nf} bins  (chi2/bin = {c2/nf:.2f})", flush=True)

print("\nParameter summary (median ± 1-sigma):", flush=True)
for label, med, lo, hi in zip(PARAM_LABELS, theta_median[_PARAM_ORDER], theta_lower[_PARAM_ORDER], theta_upper[_PARAM_ORDER]):
    plain = label.replace("$","").replace("\\","").replace("{","").replace("}","")
    print(f"  {plain:35s}: {med:.4f}  +{hi-med:.4f}  -{med-lo:.4f}", flush=True)
print(f"\nlogZ = {logz[-1]:.3f} +/- {logzerr[-1]:.3f}", flush=True)
print(f"chi2_best/dof = {chi2_best:.1f}/{dof} = {chi2_best/dof:.3f}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1. SPECTRA + RESIDUALS — 2 rows × 4 cols (top: spectra, bottom: residuals)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting spectra ...", flush=True)

from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
fig = plt.figure(figsize=(12, 14))
_outer  = GridSpec(2, 1, figure=fig, hspace=0.22)
_gs_top = GridSpecFromSubplotSpec(2, 2, subplot_spec=_outer[0], height_ratios=[3, 1.2], hspace=0.08)
_gs_bot = GridSpecFromSubplotSpec(2, 2, subplot_spec=_outer[1], height_ratios=[3, 1.2], hspace=0.08)
axes = np.empty((4, 2), dtype=object)
for _c in range(2):
    axes[0, _c] = fig.add_subplot(_gs_top[0, _c])
    axes[1, _c] = fig.add_subplot(_gs_top[1, _c])
    axes[2, _c] = fig.add_subplot(_gs_bot[0, _c])
    axes[3, _c] = fig.add_subplot(_gs_bot[1, _c])

# top group: 100/143 (rows 0-1), bottom group: 217/353 (rows 2-3)
layout = {"100": (0, 1, 0), "143": (0, 1, 1), "217": (2, 3, 0), "353": (2, 3, 1)}

for lbl in freq_labels:
    row_top, row_res, col = layout[lbl]
    color  = COLORS[lbl]
    ax_top = axes[row_top, col]
    ax_res = axes[row_res, col]
    msk    = fit_masks[lbl]
    nf     = n_f[lbl]
    d      = data_all[lbl]
    sd     = sigma_disp[lbl]
    th_smooth = th_best[lbl]
    th_at_data = np.interp(ells_obs, ell_arr, th_smooth)
    pull   = np.where((sd > 0), (d - th_at_data) / sd, np.nan)

    _dw = 0.5 * (ells_obs[1] - ells_obs[0])
    ell_lo = float(ells_obs[msk][0]) - _dw
    ell_hi = float(ells_obs[msk][-1]) + _dw

    ax_top.axvspan(ell_lo, ell_hi, color="0.9", alpha=0.7, label="fit range", zorder=0)
    ax_top.errorbar(ells_obs, d, yerr=sd,
                    fmt="o", ms=3.5, capsize=2,
                    color=color, alpha=0.85, label="data", zorder=2)
    ax_top.plot(ell_arr, th_smooth,
                color="black", lw=1.5, ls="-", label="best-fit", zorder=3)

    if YSCALE[lbl] == "symlog":
        ax_top.set_yscale("symlog", linthresh=SYMLOG_LINTHRESH)
    else:
        ax_top.set_yscale("log")
    ax_top.set_xlim(0, 2500)
    if col == 0:
        ax_top.set_ylabel(r"$C_\ell$", fontsize=16)
    ax_top.set_title(rf"$g \times T_{{{lbl}}}$", fontsize=16)
    ax_top.tick_params(labelbottom=False)
    ax_top.grid(alpha=0.25)
    ax_top.legend(fontsize=13)

    ax_res.axvspan(ell_lo, ell_hi, color="0.9", alpha=0.7, zorder=0)
    ax_res.axhline(0, color="black", lw=1.0, zorder=2)
    ax_res.plot(ells_obs, pull,
                "o", ms=3.5, color=color, alpha=0.85, zorder=3)
    ax_res.set_xlabel(r"$\ell$", fontsize=16)
    if col == 0:
        ax_res.set_ylabel(r"$(d - m)\,/\,\sigma$", fontsize=15)
    ax_res.set_xlim(0, 2500)
    ax_res.set_ylim(-4.5, 4.5)
    ax_res.yaxis.set_major_locator(ticker.MultipleLocator(2))
    ax_res.grid(alpha=0.25)

savefig(fig, os.path.join(OUT_DIR, "dyn_blueTnu_cross_spectra"))
plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 2. TRACE PLOT
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting trace ...", flush=True)

iters   = np.arange(len(samples))
weights = np.exp(logwt - logwt.max()); weights /= weights.sum()
cmap    = matplotlib.colormaps["plasma"]
w_min   = max(weights[weights > 0].min(), weights.max() * 1e-4)
norm    = LogNorm(vmin=w_min, vmax=weights.max())

n_rows = 2 + ndim
fig, axes = plt.subplots(n_rows, 1, figsize=(13, 2.5*n_rows), sharex=True)
fig.subplots_adjust(hspace=0.12, right=0.88)

axes[0].plot(iters, logl, color="steelblue", lw=0.4, alpha=0.8, rasterized=True)
axes[0].set_ylabel(r"$\ln\mathcal{L}$", fontsize=9)
axes[0].set_title(
    rf"Dynesty trace — g$\times T_\nu$ (CIB+tSZ), {ndim} params, nlive={nlive},"
    rf" $\chi^2/\nu={chi2_best/dof:.2f}$", fontsize=10)
axes[0].grid(alpha=0.2)

axes[1].plot(iters, logz, c="k", lw=1.0)
axes[1].fill_between(iters, logz-logzerr, logz+logzerr, color="k", alpha=0.2)
axes[1].axhline(logz[-1], c="tab:red", lw=0.8, ls="--",
                label=rf"$\ln Z={logz[-1]:.2f}$")
axes[1].set_ylabel(r"$\ln Z$", fontsize=9)
axes[1].legend(fontsize=8, loc="lower right"); axes[1].grid(alpha=0.2)

for i, (ax, plabel) in enumerate(zip(axes[2:], PARAM_LABELS)):
    ax.scatter(iters, samples[:, _PARAM_ORDER[i]], c=weights, cmap=cmap, norm=norm,
               s=0.5, alpha=0.7, linewidths=0, rasterized=True)
    ax.set_ylabel(plabel, fontsize=8); ax.grid(alpha=0.2)
axes[-1].set_xlabel("Dead-point index", fontsize=9)

sm = cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cb = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01)
cb.set_label("Posterior weight", fontsize=8)

savefig(fig, os.path.join(OUT_DIR, "dyn_blueTnu_cross_trace"))
plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 3. CORNER PLOT
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting corner ...", flush=True)

samples_eq = theta_equal[:, _PARAM_ORDER]
ranges     = posterior_range_table(samples_eq)

fig_c = corner.corner(
    samples_eq, labels=PARAM_LABELS, range=ranges,
    show_titles=False,
    label_kwargs={"fontsize": 18},
    color=CORNER_COLOR, levels=(0.393, 0.865),
    fill_contours=True, plot_datapoints=False, plot_density=False,
    smooth=1.0, smooth1d=0.8,
)
for ax in fig_c.axes:
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(True)
replace_diagonal_with_kde(fig_c, samples_eq, ranges)

ca = np.array(fig_c.axes).reshape((ndim, ndim))
for i in range(ndim):
    for j in range(ndim):
        if j > i: continue
        if j > 0: ca[i,j].tick_params(labelleft=False)
        if i < ndim-1: ca[i,j].tick_params(labelbottom=False)
        ca[i,j].xaxis.set_major_locator(ticker.MaxNLocator(nbins=3, prune="both"))
        ca[i,j].yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, prune="both"))
        ca[i,j].tick_params(axis="x", labelrotation=0)
        ca[i,j].tick_params(axis="y", labelrotation=0)
ca[0, 0].yaxis.set_visible(False)
fig_c.subplots_adjust(hspace=0, wspace=0)

savefig(fig_c, os.path.join(OUT_DIR, "dyn_blueTnu_cross_corner"), dpi=150)
plt.close(fig_c)

print("\nDone.", flush=True)
