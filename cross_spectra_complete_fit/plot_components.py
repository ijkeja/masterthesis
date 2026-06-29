#!/usr/bin/env python3
"""
2×2 spectra figure showing CIB (dashed) and tSZ (dotted) contributions
alongside the total best-fit and the data, for the noshot dynesty run.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import healpy as hp
from scipy import integrate
from scipy.special import sici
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
    "legend.fontsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

THIS_DIR = _HERE
FIT_PATH = os.path.join(THIS_DIR, "dyn_blueTnu_cross.npz")
COV_PATH = os.path.join(_REPO_ROOT, "measurements_covariance", "gaussian", "blue_cov_gaussian.npz")
OUT_DIR  = THIS_DIR

freq_labels = ["100", "143", "217", "353"]
WS_PATHS    = [paths.WS_PATHS[f] for f in freq_labels]
freqs       = [0, 1, 2, 3]
COLORS      = {"100": "darkblue", "143": "darkorange", "217": "tab:green", "353": "tab:red"}
SYMLOG_LINTHRESH = 1e-15

# ── precomputation (mirrors plot_dyn_blueTnu_cross_noshot.py exactly) ──────────
LMAX = 2499; ellmin = 2; NELL = 160; NSIDE = 2048
B_tsz_fixed      = 1.25
gamma_tsz_fixed  = 0.31
sigma_logM_fixed = 1.0
alpha_s_fixed    = 0.4

ell_arr       = np.arange(ellmin, LMAX+1)
ell_log_arr   = np.log(ell_arr)
ell_model_arr = np.unique(np.rint(np.geomspace(ellmin, LMAX, NELL)).astype(int)).astype(float)
ell_model_log = np.log(ell_model_arr)
N_MODEL       = len(ell_model_arr)

print("Note: redshifts have been re-sorted (earliest first)", flush=True)
if z_arr[0] > z_arr[-1]:
    z_arr = z_arr[::-1]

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

pixwin = hp.pixwin(NSIDE, lmax=LMAX)
gT_windows = []
for f in freqs:
    beam = hp.gauss_beam(np.radians(beam_fwhm_arcmin[f]/60.0), lmax=LMAX)
    gT_windows.append(beam * pixwin**2)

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
    return np.concatenate(out, axis=0)


def model_components(theta):
    """Returns dict per freq with 'total', 'CIB', 'tSZ' smooth curves at ell_arr."""
    (log10_M_min_CIB, log10_Meff, sigmaMh0, eta_max, tau_CIB, zc_CIB,
     P0, c500, alpha_tsz, beta_tsz,
     log10_M_min_gal, log10_M1_prime,
     log10_SN_217, log10_SN_353) = theta

    log10_SN  = [log10_SN_217, log10_SN_353]
    M_min_CIB = 10**log10_M_min_CIB
    Meff      = 10**log10_Meff
    M_min_HOD = 10**log10_M_min_gal
    M1_prime  = 10**log10_M1_prime

    nbar_arr = nbar_g(z_arr, sigma_logM_fixed, alpha_s_fixed, M_min_HOD, M1_prime)
    Ncen_arr = N_cen(M_arr, sigma_logM_fixed, M_min_HOD)
    Nsat_arr = N_sat(M_arr, alpha_s_fixed, M1_prime, sigma_logM_fixed, M_min_HOD)
    c_gal    = Wg_arr[None,:] / nbar_arr[None,:] * Ncen_arr[:,None]

    djc_list = [dj_central(M_arr, z_arr, planck_sed_freq[f],
                            Meff, eta_max, sigmaMh0, tau_CIB, zc_CIB,
                            sigma_logM_fixed, M_min_CIB) for f in freqs]
    djs_list = [dj_sub(M_arr, z_arr, planck_sed_freq[f],
                        Meff, eta_max, sigmaMh0, tau_CIB, zc_CIB) for f in freqs]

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
        Cl_gCIB_full = CIB_cc[f] * CIB_to_dimless[f] * interp_loglog_to_full(
            Cl_gCIB_1h[j] + Cl_gCIB_2h[j])
        Cl_gtSZ_full = y_to_dimless[f] * interp_loglog_to_full(Cl_gtSZ_1h + Cl_gtSZ_2h)

        sn_offset = 0.0 if j < 2 else 10**log10_SN[j-2] * 1e-13

        Cl_total = np.zeros(LMAX+1)
        Cl_cib   = np.zeros(LMAX+1)
        Cl_tsz   = np.zeros(LMAX+1)
        Cl_total[ellmin:LMAX+1] = Cl_gCIB_full + Cl_gtSZ_full
        Cl_cib[ellmin:LMAX+1]   = Cl_gCIB_full
        Cl_tsz[ellmin:LMAX+1]   = Cl_gtSZ_full

        out[lbl] = {
            "total": gT_windows[j] * Cl_total + sn_offset,
            "CIB":   gT_windows[j] * Cl_cib   + sn_offset,
            "tSZ":   gT_windows[j] * Cl_tsz,
        }
        # trim to ell_arr
        for k in out[lbl]:
            out[lbl][k] = out[lbl][k][ellmin:]
    return out


# ── load fit + data ────────────────────────────────────────────────────────────
print("Loading fit results ...", flush=True)
fit = np.load(FIT_PATH, allow_pickle=True)
theta_best = fit["theta_best"]
fit_masks  = {
    "100": fit["fit_ell_mask_100"],
    "143": fit["fit_ell_mask_143"],
    "217": fit["fit_ell_mask_217"],
    "353": fit["fit_ell_mask_353"],
}

cov_data   = np.load(COV_PATH)
ells_obs   = cov_data["ell_eff"]
data_all   = {lbl: cov_data[f"data_gT{lbl}"] for lbl in freq_labels}
sims_all   = {lbl: cov_data[f"sims_gT{lbl}"]  for lbl in freq_labels}
sigma_disp = {lbl: np.std(sims_all[lbl], axis=0, ddof=1) for lbl in freq_labels}

# ── evaluate components at best-fit ───────────────────────────────────────────
print("Computing components at best-fit ...", flush=True)
comp = model_components(theta_best)

# ── 2×2 figure ────────────────────────────────────────────────────────────────
print("Plotting ...", flush=True)
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, lbl in zip(axes.flatten(), freq_labels):
    color = COLORS[lbl]
    msk   = fit_masks[lbl]
    d     = data_all[lbl]
    sd    = sigma_disp[lbl]
    c     = comp[lbl]

    _dw    = 0.5 * (ells_obs[1] - ells_obs[0])
    ell_lo = float(ells_obs[msk][0]) - _dw
    ell_hi = float(ells_obs[msk][-1]) + _dw

    ax.axvspan(ell_lo, ell_hi, color="0.9", alpha=0.7, zorder=0)

    # data
    ax.errorbar(ells_obs, d, yerr=sd,
                fmt="o", ms=3.5, capsize=2,
                color=color, alpha=0.85, label="data", zorder=2)

    # total, CIB, tSZ
    ax.plot(ell_arr, c["total"], color="black",      lw=1.8, ls="-",  label="total",   zorder=5)
    ax.plot(ell_arr, c["CIB"],   color="gray",  lw=1.4, ls="--", label="CIB",     zorder=4)
    ax.plot(ell_arr, c["tSZ"],   color="gray",  lw=1.4, ls=":",  label="tSZ",     zorder=4)

    if lbl in ("100", "143"):
        ax.set_yscale("symlog", linthresh=SYMLOG_LINTHRESH)
        ax.axhline(0, color="0.6", lw=0.8, ls="-", zorder=1)
    else:
        ax.set_yscale("log")

    ax.set_xlim(0, 2600)
    ax.set_xlabel(r"$\ell$", fontsize=15)
    ax.set_ylabel(rf"$C_\ell^{{gT_{{{lbl}}}}}$", fontsize=15)
    ax.set_title(f"{lbl} GHz", fontsize=15)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.25)

fig.tight_layout()
out_base = os.path.join(OUT_DIR, "dyn_blueTnu_cross_components")
fig.savefig(out_base + ".pdf", dpi=200, bbox_inches="tight")
print(f"Saved {out_base}.pdf", flush=True)
plt.close(fig)
print("Done.", flush=True)
