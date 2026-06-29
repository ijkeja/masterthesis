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

FILTER_ELL_MIN = 20   # bandpass applied to delta_g before squaring for skew
FILTER_ELL_MAX = LMAX  # = 2499

SIM_IDS = np.arange(300)
NSIMS = len(SIM_IDS)
FREQUENCIES = ("100", "143", "217", "353")

OUTDIR  = _HERE
OUTPATH = os.path.join(OUTDIR, "blue_cov_Tonly.npz")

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


def load_workspaces():
    workspaces = {}
    for freq in FREQUENCIES:
        ws = nmt.NmtWorkspace()
        ws.read_from(WS_PATHS[freq])
        workspaces[freq] = ws
    return workspaces


def get_ell_eff():
    edges = np.arange(100, 2501, 100)
    bins = nmt.NmtBin.from_edges(edges[:-1], edges[1:])
    return bins.get_effective_ells()


def build_data_cls(blue_mask, delta, delta_filt_sq, masks, workspaces):
    field_g = nmt.NmtField(blue_mask, [delta], lmax=LMAX, lite=True)
    field_g2 = nmt.NmtField(blue_mask, [delta_filt_sq], lmax=LMAX, lite=True)

    data_cross = {}
    data_skew = {}
    for freq in FREQUENCIES:
        raw = hp.read_map(FREQ_CONFIG[freq]["data_map"], field=0, dtype=np.float64)
        valid = ((raw != hp.UNSEEN) & np.isfinite(raw)).astype(np.float64)
        t_map = raw / T_CMB
        t_map[valid == 0] = 0.0
        field_T = nmt.NmtField(masks[freq], [t_map], lmax=LMAX, lite=True)
        data_cross[freq] = compute_master(field_g, field_T, workspaces[freq])
        data_skew[freq] = compute_master(field_g2, field_T, workspaces[freq])

    return field_g, field_g2, data_cross, data_skew


# =========================================================
# Globals for workers
# =========================================================
WORKER_FIELD_G = None
WORKER_FIELD_G2 = None
WORKER_WORKSPACES = None
WORKER_MASKS = None


def init_worker(field_g, field_g2, workspaces, masks):
    global WORKER_FIELD_G, WORKER_FIELD_G2, WORKER_WORKSPACES, WORKER_MASKS
    WORKER_FIELD_G = field_g
    WORKER_FIELD_G2 = field_g2
    WORKER_WORKSPACES = workspaces
    WORKER_MASKS = masks

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def run_one_sim(task):
    sim_number, freq = task
    cfg = FREQ_CONFIG[freq]
    tag4 = f"{sim_number:04d}"

    sim_cmb = hp.read_map(
        os.path.join(cfg["sim_base"], cfg["cmb_pattern"].format(tag4=tag4)),
        field=0, dtype=np.float64,
    )
    sim_noise = hp.read_map(
        os.path.join(cfg["sim_base"], cfg["noise_pattern"].format(tag4=tag4)),
        field=0, dtype=np.float64,
    )
    sim_map = (sim_cmb + sim_noise) / T_CMB
    sim_map = np.asarray(sim_map, dtype=np.float64)
    sim_map[~np.isfinite(sim_map)] = 0.0
    sim_map[WORKER_MASKS[freq] == 0] = 0.0

    field_T = nmt.NmtField(WORKER_MASKS[freq], [sim_map], lmax=LMAX, lite=True)
    cl_cross = compute_master(WORKER_FIELD_G, field_T, WORKER_WORKSPACES[freq])
    cl_skew = compute_master(WORKER_FIELD_G2, field_T, WORKER_WORKSPACES[freq])

    return freq, sim_number, cl_cross, cl_skew


# =========================================================
# Main
# =========================================================
def main():
    os.makedirs(OUTDIR, exist_ok=True)

    print("Loading masks and galaxy map", flush=True)
    cmbT_mask = hp.read_map(CMB_MASK_PATH, field=0, dtype=np.float64)
    blue_mask, delta = make_blue_delta_map()
    masks = prepare_masks(cmbT_mask)

    print("Building bandpass filter and filtered delta_g^2", flush=True)
    bandpass = make_bandpass_filter()
    delta_filt_sq = make_filtered_delta_sq(delta, blue_mask, bandpass)

    print("Loading workspaces", flush=True)
    workspaces = load_workspaces()

    print("Computing data spectra", flush=True)
    ell_eff = get_ell_eff()
    field_g, field_g2, data_cross, data_skew = build_data_cls(
        blue_mask, delta, delta_filt_sq, masks, workspaces
    )
    print(f"ell_eff: {ell_eff}", flush=True)

    outputs = {"ell_eff": ell_eff}
    for freq in FREQUENCIES:
        outputs[f"data_gT{freq}"] = data_cross[freq]
        outputs[f"data_g2T{freq}"] = data_skew[freq]
        outputs[f"sims_gT{freq}"] = np.zeros((NSIMS, len(ell_eff)), dtype=np.float64)
        outputs[f"sims_g2T{freq}"] = np.zeros((NSIMS, len(ell_eff)), dtype=np.float64)

    tasks = [
        (sim_number, freq)
        for freq in FREQUENCIES
        for sim_number in SIM_IDS
    ]

    ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    print(f"Using {ncpu} CPU(s), {len(tasks)} tasks total", flush=True)

    with Pool(
        processes=ncpu,
        initializer=init_worker,
        initargs=(field_g, field_g2, workspaces, masks),
        maxtasksperchild=20,
    ) as pool:
        for j, (freq, sim_number, cl_cross, cl_skew) in enumerate(
            pool.imap_unordered(run_one_sim, tasks, chunksize=1),
            start=1,
        ):
            outputs[f"sims_gT{freq}"][sim_number] = cl_cross
            outputs[f"sims_g2T{freq}"][sim_number] = cl_skew

            if j % 50 == 0:
                print(f"Processed {j} / {len(tasks)} tasks", flush=True)

    np.savez(OUTPATH, **outputs)
    print(f"Saved {OUTPATH}", flush=True)
    print("Keys:", ", ".join(outputs.keys()), flush=True)


if __name__ == "__main__":
    main()
