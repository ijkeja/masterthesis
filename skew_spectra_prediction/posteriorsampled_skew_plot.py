#!/usr/bin/env python3
"""
Two plots for the posterior-sampled skew spectra:

Plot 1 — posteriorsampled_skew_validation.pdf
  Coarse-grid best-fit vs fine-grid best-fit (from bestfit_skew/),
  2×2 figure, one panel per frequency. Checks how well coarse ≈ fine.

Plot 2 — posteriorsampled_skew_fixed.pdf
  Data + best-fit fine-grid curve + 90% posterior band (5th–95th pct),
  2×2 figure, one panel per frequency.

Reads:
  posteriorsampled_skew_theory.npz   (from posteriorsampled_skew_compute.py)
  bestfit_skew_theory_fixed.npz      (fine-grid best-fit, from bestfit_skew/)
  blue_cov_gaussian.npz              (data + simulations for error bars)
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["PATH"] = (
    "/cvmfs/hpc.rug.nl/versions/2023.01/rocky8/x86_64/amd/zen3/software/"
    "texlive/20230313-GCC-11.3.0/bin/x86_64-linux:" + os.environ.get("PATH", "")
)

THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT  = os.path.join(THIS_DIR, "..")
PS_PATH     = os.path.join(THIS_DIR, "posteriorsampled_skew_theory.npz")
FINE_PATH   = os.path.join(THIS_DIR, "bestfit_skew_theory_fixed.npz")
COV_PATH    = os.path.join(_REPO_ROOT, "measurements_covariance", "gaussian", "blue_cov_gaussian.npz")

for p in (PS_PATH, FINE_PATH, COV_PATH):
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

freq_labels = ["100", "143", "217", "353"]

# ── load data ─────────────────────────────────────────────────────────────────
ps_npz   = np.load(PS_PATH)
fine_npz = np.load(FINE_PATH)
cov_data = np.load(COV_PATH)

ell_arr        = ps_npz["ell_arr"].astype(float)
ell_skew_arr_c = ps_npz["ell_skew_arr_c"]

# Fine-grid best-fit
ell_arr_fine  = fine_npz["ell_arr"].astype(float)
ell_skew_fine = fine_npz["ell_skew_arr"]
th_fine_total = {lbl: fine_npz[f"th_g2T{lbl}"]   for lbl in freq_labels}
th_fine_CIB   = {lbl: fine_npz[f"th_g2CIB{lbl}"] for lbl in freq_labels}
th_fine_tSZ   = {lbl: fine_npz[f"th_g2tSZ{lbl}"] for lbl in freq_labels}

# Coarse-grid best-fit
th_coarse_total = {lbl: ps_npz[f"th_bf_coarse_{lbl}"]    for lbl in freq_labels}
th_coarse_CIB   = {lbl: ps_npz[f"th_bf_coarseCIB_{lbl}"] for lbl in freq_labels}
th_coarse_tSZ   = {lbl: ps_npz[f"th_bf_coarsetSZ_{lbl}"] for lbl in freq_labels}

# Posterior samples (N_SAMPLES × Nell)
th_samples = {lbl: ps_npz[f"th_samples_{lbl}"] for lbl in freq_labels}

# Data
ell_eff  = cov_data["ell_eff"]
data     = {lbl: cov_data[f"data_g2T{lbl}"] for lbl in freq_labels}
sigma    = {lbl: np.std(cov_data[f"sims_g2T{lbl}"], axis=0, ddof=1) for lbl in freq_labels}

# ell masks (don't plot constant-extrapolated region below first computed ell)
fine_mask   = ell_arr_fine >= ell_skew_fine[0]
coarse_mask = ell_arr       >= ell_skew_arr_c[0]
ell_th_fine   = ell_arr_fine[fine_mask]
ell_th_coarse = ell_arr[coarse_mask]

COLORS           = {"100": "darkblue", "143": "darkorange", "217": "darkgreen", "353": "darkred"}
YSCALE           = {"100": "symlog",   "143": "symlog",     "217": "log",       "353": "log"}
SYMLOG_LINTHRESH = 1e-15

# ── Plot 1: validation (coarse vs fine best-fit) ───────────────────────────────
fig1, axes1 = plt.subplots(2, 2, figsize=(14, 10))
ax_list1    = [axes1[0, 0], axes1[0, 1], axes1[1, 0], axes1[1, 1]]

for i, (ax, lbl) in enumerate(zip(ax_list1, freq_labels)):
    col = COLORS[lbl]

    ax.plot(ell_th_fine,   th_fine_total[lbl][fine_mask],
            color="grey", lw=1.8, ls="-",  label=r"fine grid ($N_\ell=250$)")
    ax.plot(ell_th_fine,   th_fine_CIB[lbl][fine_mask],
            color="grey", lw=1.2, ls="--", alpha=0.7)
    ax.plot(ell_th_fine,   th_fine_tSZ[lbl][fine_mask],
            color="grey", lw=1.2, ls=":",  alpha=0.7)

    ax.plot(ell_th_coarse, th_coarse_total[lbl][coarse_mask],
            color=col, lw=1.8, ls="-",  label=r"coarse grid ($N_\ell=60$)")
    ax.plot(ell_th_coarse, th_coarse_CIB[lbl][coarse_mask],
            color=col, lw=1.2, ls="--", alpha=0.7)
    ax.plot(ell_th_coarse, th_coarse_tSZ[lbl][coarse_mask],
            color=col, lw=1.2, ls=":",  alpha=0.7)

    if YSCALE[lbl] == "symlog":
        ax.set_yscale("symlog", linthresh=SYMLOG_LINTHRESH)
    else:
        ax.set_yscale("log")
    ax.set_xlim(int(ell_skew_arr_c[0]), 2500)
    ax.set_xlabel(r"$\ell$")
    if i % 2 == 0:
        ax.set_ylabel(r"$C_\ell$")
    ax.set_title(r"$g^2 \times T_{" + lbl + r"}$ — coarse vs fine grid")
    ax.grid(alpha=0.25)
    if i == 0:
        # Add legend entries for solid/dashed/dotted meaning
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], color="grey", lw=1.8, ls="-",  label=r"fine, total"),
            Line2D([0], [0], color="grey", lw=1.2, ls="--", label=r"fine, CIB"),
            Line2D([0], [0], color="grey", lw=1.2, ls=":",  label=r"fine, tSZ"),
            Line2D([0], [0], color=col,   lw=1.8, ls="-",  label=r"coarse, total"),
            Line2D([0], [0], color=col,   lw=1.2, ls="--", label=r"coarse, CIB"),
            Line2D([0], [0], color=col,   lw=1.2, ls=":",  label=r"coarse, tSZ"),
        ]
        ax.legend(handles=handles, fontsize=11, ncol=2)

fig1.tight_layout()
out1 = os.path.join(THIS_DIR, "posteriorsampled_skew_validation.pdf")
fig1.savefig(out1, dpi=200, bbox_inches="tight")
plt.close(fig1)
print(f"Saved {out1}", flush=True)

# ── Plot 2: data + fine best-fit + posterior band ──────────────────────────────
fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
ax_list2    = [axes2[0, 0], axes2[0, 1], axes2[1, 0], axes2[1, 1]]

for i, (ax, lbl) in enumerate(zip(ax_list2, freq_labels)):
    col = COLORS[lbl]

    # Posterior band (16th–84th percentile across samples → 68% credible interval)
    samp  = th_samples[lbl][:, coarse_mask]    # (N_SAMPLES, Nell_masked)
    pct16 = np.percentile(samp, 16, axis=0)
    pct84 = np.percentile(samp, 84, axis=0)

    # For symlog panels we have sign changes — plot band in absolute value isn't clean,
    # so just fill_between directly (works for signed values too)
    ax.fill_between(ell_th_coarse, pct16, pct84,
                    color="cyan", alpha=0.35, label=r"68\% posterior band", zorder=1)

    # Fine-grid best-fit curves
    ax.plot(ell_th_fine, th_fine_total[lbl][fine_mask],
            color="grey", lw=2.0, ls="-",  label=r"$g^2\times T$",            zorder=3)
    ax.plot(ell_th_fine, th_fine_CIB[lbl][fine_mask],
            color="grey", lw=1.4, ls="--", label=r"$g^2\times\mathrm{CIB}$",  zorder=3)
    ax.plot(ell_th_fine, th_fine_tSZ[lbl][fine_mask],
            color="grey", lw=1.4, ls=":",  label=r"$g^2\times\mathrm{tSZ}$",  zorder=3)

    # Data
    ax.errorbar(ell_eff, data[lbl], yerr=sigma[lbl],
                fmt="o", ms=3.5, capsize=2, color=col,
                alpha=0.85, label="data", zorder=4)

    if YSCALE[lbl] == "symlog":
        ax.set_yscale("symlog", linthresh=SYMLOG_LINTHRESH)
    else:
        ax.set_yscale("log")
    ax.set_xlim(int(ell_skew_arr_c[0]), 2500)
    ax.set_xlabel(r"$\ell$")
    if i % 2 == 0:
        ax.set_ylabel(r"$C_\ell$")
    ax.set_title(r"$g^2 \times T_{" + lbl + r"}$")
    ax.grid(alpha=0.25)

    if i == 0:
        ax.legend(fontsize=12)

fig2.tight_layout()
out2 = os.path.join(THIS_DIR, "posteriorsampled_skew_fixed.pdf")
fig2.savefig(out2, dpi=200, bbox_inches="tight")
plt.close(fig2)
print(f"Saved {out2}", flush=True)
