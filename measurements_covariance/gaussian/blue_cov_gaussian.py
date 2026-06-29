#!/usr/bin/env python3

import os
import sys
from multiprocessing import Pool

import healpy as hp
import numpy as np
import pymaster as nmt

# ── Resolve repo root and import paths.py ────────────────────────────────────
_HERE      = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.join(_HERE, "..", "..")
sys.path.insert(0, _REPO_ROOT)
import paths

# =========================================================
# Settings
# =========================================================
T_CMB = 2.7255
LMAX = 2499
NSIDE = 2048

FILTER_ELL_MIN = 20   # bandpass applied to a_lm^g before squaring for skew
FILTER_ELL_MAX = LMAX  # = 2499

SIM_IDS = np.arange(300)
NSIMS = len(SIM_IDS)
FREQUENCIES = ("100", "143", "217", "353")

SPECTRUM_PAIRS = (
    ("100", "100"), ("100", "143"), ("100", "217"), ("100", "353"),
    ("143", "143"), ("143", "217"), ("143", "353"),
    ("217", "217"), ("217", "353"),
    ("353", "353"),
)

OUTDIR  = _HERE
OUTPATH = os.path.join(OUTDIR, "blue_cov_gaussian.npz")

# Fiducial spectra — combined file in data/; see data/README.md
FILEPATH_COVARIANCE_SPECTRA = paths.FIDUCIALS_Tnu
FILEPATH_TT_FIDS            = paths.FIDUCIALS_Tnu
FILEPATH_MEAN_PLANCK_SIM_TT = os.path.join(_HERE, "mean_planck_sim_TT.npz")

WS_PATHS    = paths.WS_PATHS
FREQ_CONFIG = {
    freq: {
        "data_map":      paths.CMB_MAP_PATHS[freq],
        "sim_base":      paths.CMB_SIM_CONFIG[freq]["sim_base"],
        "cmb_pattern":   paths.CMB_SIM_CONFIG[freq]["cmb_pattern"],
        "noise_pattern": paths.CMB_SIM_CONFIG[freq]["noise_pattern"],
    }
    for freq in FREQUENCIES
}

CMB_MASK_PATH    = paths.CMB_MASK_PATH
BLUE_MAP_PATH    = paths.BLUE_MAP_PATH
BLUE_WEIGHTS_PATH1 = paths.BLUE_WEIGHTS_PATH1
BLUE_WEIGHTS_PATH2 = paths.BLUE_WEIGHTS_PATH2
UNWISE_MASK_PATH = paths.UNWISE_MASK_PATH


# =========================================================
# Utilities
# =========================================================
def compute_master(field1, field2, workspace):
    cl_coupled = nmt.compute_coupled_cell(field1, field2)
    cl_decoupled = workspace.decouple_cell(cl_coupled)
    return cl_decoupled[0]


def make_scalar_field(mask, map_arr):
    return nmt.NmtField(mask, [map_arr], lmax=LMAX, lite=True)


def make_blue_delta_map():
    blue_map = hp.read_map(BLUE_MAP_PATH, field=0, dtype=np.float64)
    blue_weights1 = hp.read_map(BLUE_WEIGHTS_PATH1, field=0, dtype=np.float64)
    blue_weights2 = hp.read_map(BLUE_WEIGHTS_PATH2, field=0, dtype=np.float64)
    blue_mask = hp.read_map(UNWISE_MASK_PATH, field=0, dtype=np.float64)

    nside_map = hp.get_nside(blue_map)
    blue_weights1 = hp.ud_grade(blue_weights1, nside_out=nside_map)
    blue_weights2 = hp.ud_grade(blue_weights2, nside_out=nside_map)

    pix_area = hp.nside2pixarea(nside_map, degrees=False)
    weighted = blue_map * blue_weights1 * blue_weights2
    dens = weighted / pix_area

    omega_eff = np.sum(blue_mask) * pix_area
    nbar = np.sum(weighted * blue_mask) / omega_eff

    delta = np.zeros_like(dens, dtype=np.float64)
    delta[blue_mask > 0] = dens[blue_mask > 0] / nbar - 1.0

    return blue_mask, delta


def prepare_masks(cmbT_mask):
    masks = {}
    for freq in FREQUENCIES:
        raw = hp.read_map(FREQ_CONFIG[freq]["data_map"], field=0, dtype=np.float64)
        valid = ((raw != hp.UNSEEN) & np.isfinite(raw)).astype(np.float64)
        masks[freq] = cmbT_mask * valid
    return masks


def make_bandpass_filter():
    f = np.zeros(LMAX + 1, dtype=np.float64)
    f[FILTER_ELL_MIN:FILTER_ELL_MAX + 1] = 1.0
    return f


def make_filtered_delta_sq(delta, blue_mask, bandpass):
    alm = hp.map2alm(delta, lmax=LMAX)
    alm_filtered = hp.almxfl(alm, bandpass)
    delta_filt = hp.alm2map(alm_filtered, nside=NSIDE, lmax=LMAX)
    delta_filt[blue_mask == 0] = 0.0
    return delta_filt ** 2


def get_ell_eff():
    edges = np.arange(100, 2501, 100)
    bins = nmt.NmtBin.from_edges(edges[:-1], edges[1:])
    return bins.get_effective_ells()


def load_workspaces():
    workspaces = {}
    for freq in FREQUENCIES:
        ws = nmt.NmtWorkspace()
        ws.read_from(WS_PATHS[freq])
        workspaces[freq] = ws
    return workspaces


def build_data_cls(blue_mask, delta, delta_filt_sq, masks, workspaces):
    field_g = make_scalar_field(blue_mask, delta)
    field_g2 = make_scalar_field(blue_mask, delta_filt_sq)

    data_cross = {}
    data_skew = {}
    for freq in FREQUENCIES:
        raw = hp.read_map(FREQ_CONFIG[freq]["data_map"], field=0, dtype=np.float64)
        valid = ((raw != hp.UNSEEN) & np.isfinite(raw)).astype(np.float64)
        t_map = raw / T_CMB
        t_map[valid == 0] = 0.0
        field_T = make_scalar_field(masks[freq], t_map)
        data_cross[freq] = compute_master(field_g, field_T, workspaces[freq])
        data_skew[freq] = compute_master(field_g2, field_T, workspaces[freq])

    return data_cross, data_skew


def load_joint_signal_cls():
    spectra = np.load(FILEPATH_COVARIANCE_SPECTRA)
    cls = [
        spectra["Cl_s100s100"][: LMAX + 1],
        spectra["Cl_s100s143"][: LMAX + 1],
        spectra["Cl_s100s217"][: LMAX + 1],
        spectra["Cl_s100s353"][: LMAX + 1],
        spectra["cl_bluex100_fid"][: LMAX + 1],
        spectra["Cl_s143s143"][: LMAX + 1],
        spectra["Cl_s143s217"][: LMAX + 1],
        spectra["Cl_s143s353"][: LMAX + 1],
        spectra["cl_bluex143_fid"][: LMAX + 1],
        spectra["Cl_s217s217"][: LMAX + 1],
        spectra["Cl_s217s353"][: LMAX + 1],
        spectra["cl_bluex217_fid"][: LMAX + 1],
        spectra["Cl_s353s353"][: LMAX + 1],
        spectra["cl_bluex353_fid"][: LMAX + 1],
        spectra["cl_blue_auto_fid"][: LMAX + 1],
    ]
    return [np.asarray(cl, dtype=np.float64) for cl in cls]


def regularize_residual_tt_covariance(residual):
    residual = np.asarray(residual, dtype=np.float64).copy()
    nfreq = len(FREQUENCIES)
    clipped_auto = 0
    clipped_eig = 0

    for ell in range(LMAX + 1):
        cov = residual[:, :, ell]
        cov = 0.5 * (cov + cov.T)

        for i in range(nfreq):
            if cov[i, i] < 0.0:
                cov[i, i] = 0.0
                clipped_auto += 1

        eigvals, eigvecs = np.linalg.eigh(cov)
        if np.any(eigvals < 0.0):
            eigvals = np.clip(eigvals, 0.0, None)
            cov = (eigvecs * eigvals) @ eigvecs.T
            cov = 0.5 * (cov + cov.T)
            clipped_eig += 1

        residual[:, :, ell] = cov

    print(
        f"Regularized residual TT: clipped {clipped_auto} negative autos, "
        f"projected {clipped_eig} ell matrices to PSD",
        flush=True,
    )
    return residual


def load_foreground_residual_cls():
    tt_fids = np.load(FILEPATH_TT_FIDS)
    planck_tt_means = np.load(FILEPATH_MEAN_PLANCK_SIM_TT)
    signal_cls = np.load(FILEPATH_COVARIANCE_SPECTRA)

    residual = np.zeros((len(FREQUENCIES), len(FREQUENCIES), LMAX + 1), dtype=np.float64)

    for freq_i, freq_j in SPECTRUM_PAIRS:
        i = FREQUENCIES.index(freq_i)
        j = FREQUENCIES.index(freq_j)

        cl_residual = (
            tt_fids[f"cl_T{freq_i}T{freq_j}_fid"][: LMAX + 1]
            - planck_tt_means[f"mean_TT_{freq_i}x{freq_j}"][: LMAX + 1]
            - signal_cls[f"Cl_s{freq_i}s{freq_j}"][: LMAX + 1]
        )
        cl_residual = np.asarray(cl_residual, dtype=np.float64)
        cl_residual[~np.isfinite(cl_residual)] = 0.0
        residual[i, j] = cl_residual
        residual[j, i] = cl_residual

    residual = regularize_residual_tt_covariance(residual)

    return [
        residual[0, 0], residual[0, 1], residual[0, 2], residual[0, 3],
        residual[1, 1], residual[1, 2], residual[1, 3],
        residual[2, 2], residual[2, 3],
        residual[3, 3],
    ]


def read_planck_sim_alms(sim_number):
    tag4 = f"{sim_number:04d}"
    planck_alms = {}
    for freq in FREQUENCIES:
        cfg = FREQ_CONFIG[freq]
        sim_cmb = hp.read_map(
            os.path.join(cfg["sim_base"], cfg["cmb_pattern"].format(tag4=tag4)),
            field=0, dtype=np.float64,
        )
        sim_noise = hp.read_map(
            os.path.join(cfg["sim_base"], cfg["noise_pattern"].format(tag4=tag4)),
            field=0, dtype=np.float64,
        )
        sim_full = (sim_cmb + sim_noise) / T_CMB
        sim_full[~np.isfinite(sim_full)] = 0.0
        sim_full[WORKER_MASKS[freq] == 0] = 0.0
        planck_alms[freq] = hp.map2alm(sim_full, lmax=LMAX)
    return planck_alms


# =========================================================
# Globals for workers
# =========================================================
WORKER_BLUE_MASK = None
WORKER_MASKS = None
WORKER_WORKSPACES = None
WORKER_JOINT_SIGNAL_CLS = None
WORKER_RESIDUAL_TT_CLS = None
WORKER_BANDPASS = None


def init_worker(blue_mask, masks, workspaces, joint_signal_cls, residual_tt_cls, bandpass):
    global WORKER_BLUE_MASK, WORKER_MASKS, WORKER_WORKSPACES
    global WORKER_JOINT_SIGNAL_CLS, WORKER_RESIDUAL_TT_CLS, WORKER_BANDPASS
    WORKER_BLUE_MASK = blue_mask
    WORKER_MASKS = masks
    WORKER_WORKSPACES = workspaces
    WORKER_JOINT_SIGNAL_CLS = joint_signal_cls
    WORKER_RESIDUAL_TT_CLS = residual_tt_cls
    WORKER_BANDPASS = bandpass

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def run_one_sim(sim_number):
    planck_alms = read_planck_sim_alms(sim_number)

    # Joint draw of (signal T for each freq, galaxy) + residual T — same seed as gaussian3
    np.random.seed(12345 + sim_number)
    alm_s100, alm_s143, alm_s217, alm_s353, alm_g = hp.synalm(
        WORKER_JOINT_SIGNAL_CLS, lmax=LMAX, new=False
    )
    alm_F100, alm_F143, alm_F217, alm_F353 = hp.synalm(
        WORKER_RESIDUAL_TT_CLS, lmax=LMAX, new=False
    )

    signal_alms  = {"100": alm_s100, "143": alm_s143, "217": alm_s217, "353": alm_s353}
    residual_alms = {"100": alm_F100, "143": alm_F143, "217": alm_F217, "353": alm_F353}

    # Build T_mock maps: planck + signal + residual (same as gaussian3)
    sim_maps = {}
    for freq in FREQUENCIES:
        alm_T_mock = planck_alms[freq] + signal_alms[freq] + residual_alms[freq]
        t_map = hp.alm2map(alm_T_mock, nside=NSIDE, lmax=LMAX)
        t_map[~np.isfinite(t_map)] = 0.0
        t_map[WORKER_MASKS[freq] == 0] = 0.0
        sim_maps[freq] = t_map

    # Cross: use galaxy alm as-is -> map
    galaxy_map = hp.alm2map(alm_g, nside=NSIDE, lmax=LMAX)
    galaxy_map[~np.isfinite(galaxy_map)] = 0.0
    field_g = make_scalar_field(WORKER_BLUE_MASK, galaxy_map)

    # Skew: filter galaxy alm before squaring
    alm_g_filtered = hp.almxfl(alm_g, WORKER_BANDPASS)
    galaxy_map_filt = hp.alm2map(alm_g_filtered, nside=NSIDE, lmax=LMAX)
    galaxy_map_filt[~np.isfinite(galaxy_map_filt)] = 0.0
    galaxy_map_filt[WORKER_BLUE_MASK == 0] = 0.0
    field_g2 = make_scalar_field(WORKER_BLUE_MASK, galaxy_map_filt ** 2)

    cross_cls = {}
    skew_cls = {}
    for freq in FREQUENCIES:
        field_T = make_scalar_field(WORKER_MASKS[freq], sim_maps[freq])
        cross_cls[freq] = compute_master(field_g, field_T, WORKER_WORKSPACES[freq])
        skew_cls[freq] = compute_master(field_g2, field_T, WORKER_WORKSPACES[freq])

    return sim_number, cross_cls, skew_cls


# =========================================================
# Main
# =========================================================
def main():
    os.makedirs(OUTDIR, exist_ok=True)

    print("Loading masks and galaxy map", flush=True)
    cmbT_mask = hp.read_map(CMB_MASK_PATH, field=0, dtype=np.float64)
    blue_mask, delta = make_blue_delta_map()
    masks = prepare_masks(cmbT_mask)

    print("Building bandpass filter and filtered delta_g^2 for data", flush=True)
    bandpass = make_bandpass_filter()
    delta_filt_sq = make_filtered_delta_sq(delta, blue_mask, bandpass)

    print("Loading workspaces", flush=True)
    workspaces = load_workspaces()

    print("Computing data spectra", flush=True)
    ell_eff = get_ell_eff()
    data_cross, data_skew = build_data_cls(blue_mask, delta, delta_filt_sq, masks, workspaces)

    print("Loading joint signal CLs", flush=True)
    joint_signal_cls = load_joint_signal_cls()
    print("Loading and regularizing foreground residual TT CLs", flush=True)
    residual_tt_cls = load_foreground_residual_cls()

    outputs = {"ell_eff": ell_eff}
    for freq in FREQUENCIES:
        outputs[f"data_gT{freq}"] = data_cross[freq]
        outputs[f"data_g2T{freq}"] = data_skew[freq]
        outputs[f"sims_gT{freq}"] = np.zeros((NSIMS, len(ell_eff)), dtype=np.float64)
        outputs[f"sims_g2T{freq}"] = np.zeros((NSIMS, len(ell_eff)), dtype=np.float64)

    ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    print(f"Using {ncpu} CPU(s), running {NSIMS} sims", flush=True)

    with Pool(
        processes=ncpu,
        initializer=init_worker,
        initargs=(blue_mask, masks, workspaces, joint_signal_cls, residual_tt_cls, bandpass),
        maxtasksperchild=10,
    ) as pool:
        for j, (sim_number, cross_cls, skew_cls) in enumerate(
            pool.imap_unordered(run_one_sim, SIM_IDS, chunksize=1),
            start=1,
        ):
            for freq in FREQUENCIES:
                outputs[f"sims_gT{freq}"][sim_number] = cross_cls[freq]
                outputs[f"sims_g2T{freq}"][sim_number] = skew_cls[freq]

            if j % 10 == 0:
                print(f"Processed {j} / {NSIMS} sims; latest sim {sim_number:04d}", flush=True)

    np.savez(OUTPATH, **outputs)
    print(f"Saved {OUTPATH}", flush=True)
    print("Keys:", ", ".join(outputs.keys()), flush=True)


if __name__ == "__main__":
    main()
