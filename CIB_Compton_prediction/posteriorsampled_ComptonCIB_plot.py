#!/usr/bin/env python3
"""
Two plots for posterior-sampled ComptonCIB spectra.

Plot 1 — posteriorsampled_ComptonCIB_validation.pdf
  Coarse-grid best-fit vs fine-grid best-fit for g²×CIB353 and g²×y.
  1×2 panels confirming coarse ≈ fine for the skew bispectrum.

Plot 2 — posteriorsampled_ComptonCIB_fixed.pdf
  Data + fine-grid best-fit + 68% posterior band (16th–84th pct).
  2×2 panels: g×CIB353 | g×y | g²×CIB353 | g²×y.

Reads:
  posteriorsampled_ComptonCIB_theory.npz  (from posteriorsampled_ComptonCIB_compute.py)
  theory_spectra_fixed.npz               (fine-grid best-fit, same folder)
  measurement / covariance files          (standard paths)
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

os.environ["PATH"] = (
    "/cvmfs/hpc.rug.nl/versions/2023.01/rocky8/x86_64/amd/zen3/software/"
    "texlive/20230313-GCC-11.3.0/bin/x86_64-linux:" + os.environ.get("PATH", "")
)

THIS_DIR   = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.join(THIS_DIR, "..")

PS_PATH        = os.path.join(THIS_DIR, "posteriorsampled_ComptonCIB_theory.npz")
FINE_PATH      = os.path.join(THIS_DIR, "theory_spectra_fixed.npz")

MEAS_CIB_PATH  = os.path.join(_REPO_ROOT, "data", "fiducials_CIB_covariance.npz")
MEAS_Y_PATH    = os.path.join(_REPO_ROOT, "data", "fiducials_Compton_covariance.npz")
MEAS_SKEW_PATH = os.path.join(THIS_DIR, "measurements_skew_spectra.npz")
COV_CIB_PATH   = os.path.join(THIS_DIR, "covariance_CIBfit.npz")
COV_Y_PATH     = os.path.join(THIS_DIR, "covariance_tSZfit.npz")
COV_SKEW_PATH  = os.path.join(THIS_DIR, "covariance_skew.npz")

for p in (PS_PATH, FINE_PATH, MEAS_CIB_PATH, MEAS_Y_PATH, MEAS_SKEW_PATH,
          COV_CIB_PATH, COV_Y_PATH, COV_SKEW_PATH):
    if not os.path.exists(p):
        sys.exit(f"ERROR: {p} not found.")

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

# ── load theory ────────────────────────────────────────────────────────────────
ps   = np.load(PS_PATH)
fine = np.load(FINE_PATH)

ell_arr        = ps["ell_arr"].astype(float)
ell_skew_arr_c = ps["ell_skew_arr_c"]

ell_fine       = fine["ell_arr"].astype(float)

# Fine-grid best-fit — totals
th_fine_gCIB353    = fine["th_gCIB353"]
th_fine_gy         = fine["th_gy"]
th_fine_g2CIB353   = fine["th_g2CIB353"]
th_fine_g2y        = fine["th_g2y"]

# Fine-grid best-fit — components
th_fine_gCIB353_1h  = fine["th_gCIB353_1h"]
th_fine_gCIB353_2h  = fine["th_gCIB353_2h"]
th_fine_gCIB353_SN  = th_fine_gCIB353 - th_fine_gCIB353_1h - th_fine_gCIB353_2h
th_fine_gy_1h       = fine["th_gy_1h"]
th_fine_gy_2h       = fine["th_gy_2h"]
th_fine_g2CIB353_1h = fine["th_g2CIB353_1h"]
th_fine_g2CIB353_2h = fine["th_g2CIB353_2h"]
th_fine_g2CIB353_3h = fine["th_g2CIB353_3h"]
th_fine_g2y_1h      = fine["th_g2y_1h"]
th_fine_g2y_2h      = fine["th_g2y_2h"]
th_fine_g2y_3h      = fine["th_g2y_3h"]

# Coarse best-fit
th_bf_g2CIB353     = ps["th_bf_g2CIB353"]
th_bf_g2y          = ps["th_bf_g2y"]

# Posterior samples
th_samp_gCIB353    = ps["th_samples_gCIB353"]    # (N_SAMPLES, Nell)
th_samp_gy         = ps["th_samples_gy"]
th_samp_g2CIB353   = ps["th_samples_g2CIB353"]
th_samp_g2y        = ps["th_samples_g2y"]

# ── load measurements and covariances ─────────────────────────────────────────
meas_cib  = np.load(MEAS_CIB_PATH)
meas_y    = np.load(MEAS_Y_PATH)
meas_skew = np.load(MEAS_SKEW_PATH)
cov_cib   = np.load(COV_CIB_PATH)
cov_y     = np.load(COV_Y_PATH)
cov_skew  = np.load(COV_SKEW_PATH)

ells_cross = meas_cib["ell_eff"]
ells_skew  = meas_skew["ell_eff"]

# g×CIB353 (analytic covariance; g×353 is index 4)
n_bins_cib = int(cov_cib["n_bins"])
C_gcib     = cov_cib["cov"][4*n_bins_cib:, 4*n_bins_cib:][:n_bins_cib, :n_bins_cib]
sigma_gcib = np.sqrt(np.diag(C_gcib))
data_gcib  = meas_cib["Cl_gcib353"]

# g×y (analytic covariance; gy is index 1)
n_bins_y = int(cov_y["n_bins"])
C_gy     = cov_y["cov"][n_bins_y:, n_bins_y:]
sigma_gy = np.sqrt(np.diag(C_gy))
data_gy  = meas_y["Cl_gy"]

# g²×CIB353 and g²×y
sigma_g2cib = cov_skew["sigma_g2cib353"]
data_g2cib  = meas_skew["Cl_g2cib353"]
sigma_g2y   = cov_skew["sigma_g2y"]
data_g2y    = meas_skew["Cl_g2y"]

# ── ell masks ─────────────────────────────────────────────────────────────────
skew_mask   = ell_arr >= ell_skew_arr_c[0]
ell_skew    = ell_arr[skew_mask]
ell_fine_m  = ell_fine >= ell_skew_arr_c[0]  # same mask applied to fine ell grid
ell_fine_sk = ell_fine[ell_fine_m]

# ══════════════════════════════════════════════════════════════════════════════
# Plot 1: validation — coarse vs fine best-fit for g²×CIB353 and g²×y
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting validation ...", flush=True)
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))

panels_v = [
    (axes1[0], th_bf_g2CIB353[skew_mask], th_fine_g2CIB353[ell_fine_m],
     "log", r"$g^2 \times \mathrm{CIB}_{353}$"),
    (axes1[1], th_bf_g2y[skew_mask],      th_fine_g2y[ell_fine_m],
     "log", r"$g^2 \times y$"),
]
for ax, coarse_vals, fine_vals, yscale, title in panels_v:
    ax.plot(ell_fine_sk,  fine_vals,   color="grey", lw=1.8, ls="-",  label=r"fine ($N_\ell=250$)")
    ax.plot(ell_skew,     coarse_vals, color="royalblue", lw=1.8, ls="--", label=r"coarse ($N_\ell=40$)")
    ax.set_yscale(yscale)
    ax.set_xlim(int(ell_skew_arr_c[0]), 2500)
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$C_\ell$")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.25)

fig1.tight_layout()
out1 = os.path.join(THIS_DIR, "posteriorsampled_ComptonCIB_validation.pdf")
fig1.savefig(out1, dpi=200, bbox_inches="tight")
plt.close(fig1)
print(f"Saved {out1}", flush=True)

# ══════════════════════════════════════════════════════════════════════════════
# Plot 2: data + fine best-fit + 68% posterior band (2×2)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting posterior band figure ...", flush=True)

fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
(axTL, axTR), (axBL, axBR) = axes2

# ── top-left: g×CIB353 ────────────────────────────────────────────────────────
pct16_gCIB = np.percentile(th_samp_gCIB353, 16, axis=0)
pct84_gCIB = np.percentile(th_samp_gCIB353, 84, axis=0)
axTL.fill_between(ell_arr, pct16_gCIB, pct84_gCIB,
                  color="cyan", alpha=0.35, label=r"68\% posterior band", zorder=1)
axTL.plot(ell_fine, th_fine_gCIB353,    color="grey", lw=2.0, ls="-",  label=r"Total",      zorder=3)
axTL.plot(ell_fine, th_fine_gCIB353_1h, color="grey", lw=1.4, ls="--", label=r"1-halo",     zorder=3)
axTL.plot(ell_fine, th_fine_gCIB353_2h, color="grey", lw=1.4, ls=":",  label=r"2-halo",     zorder=3)
axTL.plot(ell_fine, th_fine_gCIB353_SN, color="grey", lw=1.4, ls="-.", label=r"shot noise", zorder=3)
axTL.errorbar(ells_cross, data_gcib, yerr=sigma_gcib,
              fmt="o", ms=4.5, capsize=2.5, lw=0.8,
              color="indianred", alpha=0.85, label="data", zorder=4)
axTL.set_title(r"$g \times \mathrm{CIB}_{353}$")
axTL.set_yscale("log")
axTL.set_xlim(0, 2500)
axTL.set_ylabel(r"$C_\ell$")
axTL.set_xlabel(r"$\ell$")
axTL.legend()
axTL.grid(alpha=0.25)

# ── top-right: g×y ────────────────────────────────────────────────────────────
pct16_gy = np.percentile(th_samp_gy, 16, axis=0)
pct84_gy = np.percentile(th_samp_gy, 84, axis=0)
axTR.fill_between(ell_arr, pct16_gy, pct84_gy,
                  color="cyan", alpha=0.35, label=r"68\% posterior band", zorder=1)
axTR.plot(ell_fine, th_fine_gy,    color="grey", lw=2.0, ls="-",  label=r"Total",  zorder=3)
axTR.plot(ell_fine, th_fine_gy_1h, color="grey", lw=1.4, ls="--", label=r"1-halo", zorder=3)
axTR.plot(ell_fine, th_fine_gy_2h, color="grey", lw=1.4, ls=":",  label=r"2-halo", zorder=3)
axTR.errorbar(ells_cross, data_gy, yerr=sigma_gy,
              fmt="o", ms=4.5, capsize=2.5, lw=0.8,
              color="rebeccapurple", alpha=0.85, label="data", zorder=4)
axTR.set_title(r"$g \times y$")
axTR.set_yscale("log")
axTR.set_xlim(0, 2500)
axTR.set_xlabel(r"$\ell$")
axTR.legend()
axTR.grid(alpha=0.25)

# ── bottom-left: g²×CIB353 ────────────────────────────────────────────────────
pct16_g2CIB = np.percentile(th_samp_g2CIB353[:, skew_mask], 16, axis=0)
pct84_g2CIB = np.percentile(th_samp_g2CIB353[:, skew_mask], 84, axis=0)
axBL.fill_between(ell_skew, pct16_g2CIB, pct84_g2CIB,
                  color="cyan", alpha=0.35, label=r"68\% posterior band", zorder=1)
axBL.plot(ell_fine_sk, th_fine_g2CIB353[ell_fine_m],    color="grey", lw=2.0, ls="-",  label=r"Total",  zorder=3)
axBL.plot(ell_fine_sk, th_fine_g2CIB353_1h[ell_fine_m], color="grey", lw=1.4, ls="--", label=r"1-halo", zorder=3)
axBL.plot(ell_fine_sk, th_fine_g2CIB353_2h[ell_fine_m], color="grey", lw=1.4, ls=":",  label=r"2-halo", zorder=3)
axBL.plot(ell_fine_sk, th_fine_g2CIB353_3h[ell_fine_m], color="grey", lw=1.4, ls="-.", label=r"3-halo", zorder=3)
axBL.errorbar(ells_skew, data_g2cib, yerr=sigma_g2cib,
              fmt="o", ms=4.5, capsize=2.5, lw=0.8,
              color="indianred", alpha=0.85, label="data", zorder=4)
axBL.set_title(r"$g^2 \times \mathrm{CIB}_{353}$")
axBL.set_yscale("log")
axBL.set_xlim(int(ell_skew_arr_c[0]), 2500)
axBL.set_xlabel(r"$\ell$")
axBL.set_ylabel(r"$C_\ell$")
axBL.legend()
axBL.grid(alpha=0.25)

# ── bottom-right: g²×y ────────────────────────────────────────────────────────
pct16_g2y = np.percentile(th_samp_g2y[:, skew_mask], 16, axis=0)
pct84_g2y = np.percentile(th_samp_g2y[:, skew_mask], 84, axis=0)
axBR.fill_between(ell_skew, pct16_g2y, pct84_g2y,
                  color="cyan", alpha=0.35, label=r"68\% posterior band", zorder=1)
axBR.plot(ell_fine_sk, th_fine_g2y[ell_fine_m],    color="grey", lw=2.0, ls="-",  label=r"Total",  zorder=3)
axBR.plot(ell_fine_sk, th_fine_g2y_1h[ell_fine_m], color="grey", lw=1.4, ls="--", label=r"1-halo", zorder=3)
axBR.plot(ell_fine_sk, th_fine_g2y_2h[ell_fine_m], color="grey", lw=1.4, ls=":",  label=r"2-halo", zorder=3)
axBR.plot(ell_fine_sk, th_fine_g2y_3h[ell_fine_m], color="grey", lw=1.4, ls="-.", label=r"3-halo", zorder=3)
axBR.errorbar(ells_skew, data_g2y, yerr=sigma_g2y,
              fmt="o", ms=4.5, capsize=2.5, lw=0.8,
              color="rebeccapurple", alpha=0.85, label="data", zorder=4)
axBR.set_title(r"$g^2 \times y$")
axBR.set_yscale("log")
axBR.set_xlim(int(ell_skew_arr_c[0]), 2500)
axBR.set_xlabel(r"$\ell$")
axBR.legend()
axBR.grid(alpha=0.25)

fig2.tight_layout()
fig2.subplots_adjust(hspace=0.35)
out2 = os.path.join(THIS_DIR, "posteriorsampled_ComptonCIB_fixed.pdf")
fig2.savefig(out2, dpi=200, bbox_inches="tight")
plt.close(fig2)
print(f"Saved {out2}", flush=True)

print("\nDone.", flush=True)
