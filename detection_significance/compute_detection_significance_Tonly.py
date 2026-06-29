#!/usr/bin/env python3
"""
Detection significance for blue x Planck cross-spectra and skew-spectra.

Covariance: Tonly (CMB + noise only, no galaxy signal) from blue_cov_Tonly.npz
for ALL spectra.  The sims contain only Planck-like CMB+noise realisations
crossed with the real galaxy map, so the covariance reflects the null
hypothesis (no galaxy signal) — the cleanest measure of detection significance.

Outputs:
  - Individual significance: gT and g2T for each of the 4 frequencies
  - Joint cross significance (all 4 gT frequencies)
  - Joint skew significance (all 4 g2T frequencies)

chi2 = C_hat^T . Cov_inv . C_hat   (null hypothesis: no signal)
SNR  = sqrt(chi2)
sigma via asymptotic log-space chi2 -> Gaussian conversion (~1% accurate)
Hartlap correction applied.
"""

import os
import sys
import numpy as np
from scipy.special import gammaincc, gammaln

# ── Resolve repo root ─────────────────────────────────────────────────────────
_HERE      = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.join(_HERE, "..")
sys.path.insert(0, _REPO_ROOT)

# ============================================================
# Paths
# ============================================================
COV_TONLY   = os.path.join(_REPO_ROOT, "measurements_covariance", "tonly", "blue_cov_Tonly.npz")
OUTPUT_DIR  = _HERE
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "detection_significance_Tonly.txt")

FREQS = ["100", "143", "217", "353"]


# ============================================================
# Helpers
# ============================================================

def chi2_to_sigma(chi2_val, dof):
    """Convert chi2 to Gaussian-equivalent sigma via log-space p-value."""
    log_p = np.log(gammaincc(dof / 2.0, chi2_val / 2.0))
    if not np.isfinite(log_p):
        a = dof / 2.0
        x = chi2_val / 2.0
        log_p = (a - 1.0) * np.log(x) - x - gammaln(a)
    return float(np.sqrt(-2.0 * log_p - np.log(2.0 * np.pi)))


def compute_significance(data_vec, sims_mat):
    """
    Returns (SNR, sigma, chi2_val, hartlap).
    sims_mat shape: (n_sims, n_bins).
    """
    n_s, n_b = sims_mat.shape
    C = np.cov(sims_mat, rowvar=False, ddof=1)
    hartlap = (n_s - n_b - 2) / (n_s - 1)
    if hartlap <= 0:
        raise ValueError(f"Hartlap <= 0: need more sims (n_sims={n_s}, n_bins={n_b})")
    C_inv = np.linalg.inv(C / hartlap)
    chi2_val = float(data_vec @ C_inv @ data_vec)
    return np.sqrt(chi2_val), chi2_to_sigma(chi2_val, n_b), chi2_val, hartlap


def load_tonly():
    """Load data and sims from blue_cov_Tonly.npz."""
    d = np.load(COV_TONLY)
    ells     = d["ell_eff"]
    data_gT  = {f: d[f"data_gT{f}"]  for f in FREQS}
    data_g2T = {f: d[f"data_g2T{f}"] for f in FREQS}
    sims_gT  = {f: d[f"sims_gT{f}"]  for f in FREQS}
    sims_g2T = {f: d[f"sims_g2T{f}"] for f in FREQS}
    return ells, data_gT, data_g2T, sims_gT, sims_g2T


# ============================================================
# Main
# ============================================================

def main():
    ells, data_gT, data_g2T, sims_gT, sims_g2T = load_tonly()

    n_bins = len(ells)
    n_sims = sims_gT["100"].shape[0]

    lines = []
    W = 72

    def hr(char="="):
        lines.append(char * W)

    def section(title):
        hr()
        lines.append(f"  {title}")
        hr()

    def blank():
        lines.append("")

    # ---- Header ----
    hr()
    lines.append("  Detection Significance: blue x Planck")
    lines.append("  Covariance: Tonly (CMB+noise only, no galaxy signal)")
    hr()
    blank()
    lines.append(f"  ell range : {ells[0]:.1f} – {ells[-1]:.1f}  ({n_bins} bandpowers)")
    lines.append(f"  N_sims    : {n_sims}")
    blank()
    lines.append("  chi2  = C_hat^T . Cov_hartlap_inv . C_hat  (null: no signal)")
    lines.append("  SNR   = sqrt(chi2)")
    lines.append("  sigma via asymptotic log-space chi2->Gaussian conversion")
    blank()

    col_hdr = f"  {'Spectrum':<20}  {'SNR':>8}  {'sigma':>8}  {'chi2':>10}  {'dof':>5}  {'Hartlap':>8}"

    # --------------------------------------------------------
    # INDIVIDUAL — CROSS-SPECTRA
    # --------------------------------------------------------
    section("CROSS-SPECTRA  (gT = blue x Planck frequency map)")
    blank()
    lines.append(col_hdr)
    hr("-")

    gT_res = {}
    for freq in FREQS:
        snr, sig, c2, hl = compute_significance(data_gT[freq], sims_gT[freq])
        gT_res[freq] = (snr, sig, c2, hl)
        lines.append(
            f"  gT  {freq} GHz           {snr:8.2f}  {sig:8.2f}  {c2:10.1f}  {n_bins:5d}  {hl:8.4f}"
        )

    # ---- Joint cross ----
    d_joint_gT = np.concatenate([data_gT[f] for f in FREQS])
    s_joint_gT = np.concatenate([sims_gT[f] for f in FREQS], axis=1)
    snr_jgT, sig_jgT, c2_jgT, hl_jgT = compute_significance(d_joint_gT, s_joint_gT)
    hr("-")
    lines.append(
        f"  JOINT gT (all freqs)  {snr_jgT:8.2f}  {sig_jgT:8.2f}  {c2_jgT:10.1f}  {4*n_bins:5d}  {hl_jgT:8.4f}"
    )
    blank()

    # --------------------------------------------------------
    # INDIVIDUAL — SKEW-SPECTRA
    # --------------------------------------------------------
    section("SKEW-SPECTRA  (g2T = blue^2 x Planck frequency map)")
    blank()
    lines.append(col_hdr)
    hr("-")

    g2T_res = {}
    for freq in FREQS:
        snr, sig, c2, hl = compute_significance(data_g2T[freq], sims_g2T[freq])
        g2T_res[freq] = (snr, sig, c2, hl)
        lines.append(
            f"  g2T {freq} GHz           {snr:8.2f}  {sig:8.2f}  {c2:10.1f}  {n_bins:5d}  {hl:8.4f}"
        )

    # ---- Joint skew ----
    d_joint_g2T = np.concatenate([data_g2T[f] for f in FREQS])
    s_joint_g2T = np.concatenate([sims_g2T[f] for f in FREQS], axis=1)
    snr_jg2T, sig_jg2T, c2_jg2T, hl_jg2T = compute_significance(d_joint_g2T, s_joint_g2T)
    hr("-")
    lines.append(
        f"  JOINT g2T (all freqs) {snr_jg2T:8.2f}  {sig_jg2T:8.2f}  {c2_jg2T:10.1f}  {4*n_bins:5d}  {hl_jg2T:8.4f}"
    )
    blank()

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------
    section("SUMMARY")
    blank()
    lines.append(col_hdr)
    hr("-")
    for freq in FREQS:
        snr, sig, c2, hl = gT_res[freq]
        lines.append(
            f"  gT  {freq} GHz           {snr:8.2f}  {sig:8.2f}  {c2:10.1f}  {n_bins:5d}  {hl:8.4f}"
        )
    hr("-")
    for freq in FREQS:
        snr, sig, c2, hl = g2T_res[freq]
        lines.append(
            f"  g2T {freq} GHz           {snr:8.2f}  {sig:8.2f}  {c2:10.1f}  {n_bins:5d}  {hl:8.4f}"
        )
    hr("-")
    lines.append(
        f"  JOINT gT  (all freqs) {snr_jgT:8.2f}  {sig_jgT:8.2f}  {c2_jgT:10.1f}  {4*n_bins:5d}  {hl_jgT:8.4f}"
    )
    lines.append(
        f"  JOINT g2T (all freqs) {snr_jg2T:8.2f}  {sig_jg2T:8.2f}  {c2_jg2T:10.1f}  {4*n_bins:5d}  {hl_jg2T:8.4f}"
    )
    blank()
    hr()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    text = "\n".join(lines) + "\n"
    with open(OUTPUT_FILE, "w") as f:
        f.write(text)

    print(text)
    print(f"Written to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
