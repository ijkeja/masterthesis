"""
Central data-path configuration.

Edit the variables in the USER CONFIGURATION section to point to wherever
you have stored the downloaded data files (see data/README.md).
All analysis scripts import this module; you only need to edit it here.
"""

import os

# ── Repository root ────────────────────────────────────────────────────────────
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(REPO_ROOT, "data")

# ══════════════════════════════════════════════════════════════════════════════
# USER CONFIGURATION — set these to match your local data storage
# ══════════════════════════════════════════════════════════════════════════════

# Base directory for large downloaded FITS maps (Planck + unWISE)
# On Habrok this is the scratch filesystem; change for your system.
_DATA_BASE = "/scratch/s3392538/data"

# Base directory for Planck FFP10 CMB+noise simulations
# These are shared on Habrok at /scratch/hb-CosmoGroup/CMB_freq_sims/
_SIM_BASE = "/scratch/hb-CosmoGroup/CMB_freq_sims"

# ══════════════════════════════════════════════════════════════════════════════
# DERIVED PATHS — do not edit below unless your directory layout differs
# ══════════════════════════════════════════════════════════════════════════════

# Planck HFI frequency maps (PR3, full-mission)
CMB_MAP_PATHS = {
    "100": os.path.join(_DATA_BASE, "Planck", "HFI_SkyMap_100_2048_R3.01_full.fits"),
    "143": os.path.join(_DATA_BASE, "Planck", "HFI_SkyMap_143_2048_R3.01_full.fits"),
    "217": os.path.join(_DATA_BASE, "Planck", "HFI_SkyMap_217_2048_R3.01_full.fits"),
    "353": os.path.join(_DATA_BASE, "Planck", "HFI_SkyMap_353-psb_2048_R3.01_full.fits"),
}

# CMB common mask (PR3)
CMB_MASK_PATH = os.path.join(_DATA_BASE, "Planck", "COM_Mask_CMB-common-Mask-Int_2048_R3.00.fits")

# unWISE blue-sample maps and weights
BLUE_MAP_PATH     = os.path.join(_DATA_BASE, "galaxy", "blue", "numcounts_map1_2048-r1-v2_flag.fits")
BLUE_WEIGHTS_PATH1 = os.path.join(_DATA_BASE, "galaxy", "blue", "blue_star_weights.fits")
BLUE_WEIGHTS_PATH2 = os.path.join(_DATA_BASE, "galaxy", "blue", "blue_w2_5sig_weights.fits")
UNWISE_MASK_PATH  = os.path.join(_DATA_BASE, "galaxy", "mask_unWISE_full_v10.fits")

# Planck FFP10 simulation directories and filename patterns
CMB_SIM_CONFIG = {
    "100": {
        "sim_base":       os.path.join(_SIM_BASE, "freq100"),
        "cmb_pattern":    "febecop_ffp10_lensed_scl_cmb_100_mc_{tag4}.fits",
        "noise_pattern":  "ffp10_noise_100_full_map_mc_0{tag4}.fits",
    },
    "143": {
        "sim_base":       os.path.join(_SIM_BASE, "freq143"),
        "cmb_pattern":    "febecop_ffp10_lensed_scl_cmb_143_mc_{tag4}.fits",
        "noise_pattern":  "ffp10_noise_143_full_map_mc_0{tag4}.fits",
    },
    "217": {
        "sim_base":       os.path.join(_SIM_BASE, "freq217"),
        "cmb_pattern":    "febecop_ffp10_lensed_scl_cmb_217_mc_{tag4}.fits",
        "noise_pattern":  "ffp10_noise_217_full_map_mc_0{tag4}.fits",
    },
    "353": {
        "sim_base":       os.path.join(_SIM_BASE, "freq353"),
        "cmb_pattern":    "febecop_ffp10_lensed_scl_cmb_353_mc_{tag4}.fits",
        "noise_pattern":  "ffp10_noise_353_full_map_mc_0{tag4}.fits",
    },
}

# Pre-computed NaMaster mode-coupling workspaces (included in the repo)
_WS_DIR = os.path.join(REPO_ROOT, "measurements_covariance", "workspaces")
WS_PATHS = {
    "100": os.path.join(_WS_DIR, "ws_bluex100_cross.fits"),
    "143": os.path.join(_WS_DIR, "ws_bluex143_cross.fits"),
    "217": os.path.join(_WS_DIR, "ws_bluex217_cross.fits"),
    "353": os.path.join(_WS_DIR, "ws_bluex353_cross.fits"),
}

# Fiducial / smoothed spectra (small npz files, included in the repo)
FIDUCIALS_Tnu  = os.path.join(DATA_DIR, "fiducials_Tnu_covariance.npz")
FIDUCIALS_Compton = os.path.join(DATA_DIR, "fiducials_Compton_covariance.npz")
FIDUCIALS_CIB  = os.path.join(DATA_DIR, "fiducials_CIB_covariance.npz")

# Small data files included in the repo
SNU_PATH              = os.path.join(DATA_DIR, "filtered_snu_planck.fits")
DNDZ_BLUE_PATH        = os.path.join(DATA_DIR, "unWISE_blue_xmatch_dndz.txt")
