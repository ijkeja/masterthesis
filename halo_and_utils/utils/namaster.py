import healpy as hp
import numpy as np
import pymaster as nmt
from scipy.interpolate import interp1d

# From own modules
# import everything from .configuration for convenience
from .configuration import TCMB, LMAX, NSIDE

# Binning scheme
ELL_MIN = 100
ELL_MAX = 2500
ELL_BIN_SIZE = 100

# Compute decouple C_ell
def compute_master(field1, field2, workspace):
    cl_coupled = nmt.compute_coupled_cell(field1, field2)
    cl_decoupled = workspace.decouple_cell(cl_coupled)
    return cl_decoupled[0]

# Form galaxy map from galaxy counts and weights
def make_galaxy_delta_map(gmap_path, weights_path1, weights_path2, mask_path):
    galaxy_map = hp.read_map(gmap_path, field=0, dtype=np.float64)
    weights1 = hp.read_map(weights_path1, field=0, dtype=np.float64)
    weights2 = hp.read_map(weights_path2, field=0, dtype=np.float64)
    mask = hp.read_map(mask_path, field=0, dtype=np.float64)

    nside_map = hp.get_nside(galaxy_map)
    weights1_upgraded = hp.ud_grade(weights1, nside_out=nside_map)
    weights2_upgraded = hp.ud_grade(weights2, nside_out=nside_map)

    pix_area = hp.nside2pixarea(nside_map, degrees=False)

    weighted_map = galaxy_map * weights1_upgraded * weights2_upgraded
    dens_map = weighted_map / pix_area

    omega_eff = np.sum(mask) * pix_area
    sum_map = np.sum(weighted_map * mask)
    nbar = sum_map / omega_eff

    delta_map = np.zeros_like(dens_map, dtype=np.float64)
    valid_pixels = mask > 0
    delta_map[valid_pixels] = dens_map[valid_pixels] / nbar - 1.0

    return delta_map, mask

# Prepare cmb frequency map and mask
def prepare_cmb_maps_and_masks(freq_map_path, mask_path, special_handling_100GHz=False):
    Tmask = hp.read_map(mask_path, field=0, dtype=np.float64)
    if not special_handling_100GHz:
        Tmap = hp.read_map(freq_map_path, field=0, dtype=np.float64)/TCMB
    else:
        freq100_raw = hp.read_map(freq_map_path, field=0, dtype=np.float64)
        valid_100 = ((freq100_raw != hp.UNSEEN) & np.isfinite(freq100_raw)).astype(np.float64)

        Tmask = Tmask * valid_100
        Tmap = freq100_raw / TCMB
        Tmap[valid_100 == 0] = 0.0
    return Tmap, Tmask

# Build
def build_workspace(Tmask, Tmap, gal_mask, gal_delta_map):
    # Binning
    edges = np.arange(ELL_MIN, ELL_MAX + 1, ELL_BIN_SIZE)
    bins = nmt.NmtBin.from_edges(edges[:-1], edges[1:])
    ell_eff = bins.get_effective_ells()

    field_g = nmt.NmtField(gal_mask, [gal_delta_map], lmax=LMAX)
    field_T = nmt.NmtField(Tmask, [Tmap], lmax=LMAX)

    workspace = nmt.NmtWorkspace.from_fields(field_g, field_T, bins)
    return workspace, ell_eff, field_g, field_T

# -- Convolution of theory -----------------------------------------------------
def beam_cmb(beam_fwhm_arcmin, lmax):
    beam_fwhm_rad = np.radians(beam_fwhm_arcmin / 60.0)
    return hp.gauss_beam(beam_fwhm_rad, lmax=lmax)

# Function that convolves theory (first beam/pixel, then mask coupling)
def convolve_theory_gT(Cl_theory, workspace, beam_fwhm_arcmin, start_ell):
    Nell = len(Cl_theory) + start_ell
    beam = beam_cmb(beam_fwhm_arcmin, Nell-1)
    pixwin = hp.pixwin(NSIDE, lmax=Nell-1)
    gT_window = beam * pixwin**2
    Cl_full = np.zeros(Nell)
    Cl_full[start_ell:] = Cl_theory
    Cl_convolved = gT_window * Cl_full
    Cl_nm = Cl_convolved.reshape(1, -1)
    Cl_binned_convolved = workspace.decouple_cell(workspace.couple_cell(Cl_nm))[0]
    return Cl_binned_convolved

# Build interpolators for beam and pixel window function
def cmb_windows(beam_fwhm_arcmin, nside=NSIDE,lmax=10000):
    ell_grid = np.arange(lmax + 1)
    beam_fwhm_rad = np.radians(beam_fwhm_arcmin / 60.0)
    beam = hp.gauss_beam(beam_fwhm_rad, lmax=lmax)
    pixwin = hp.pixwin(nside, lmax=lmax)
    W = beam * pixwin
    return interp1d(ell_grid, W, bounds_error=False, fill_value=(W[0], 0.0))

def gal_window(nside=NSIDE, lmax=10000):
    ell_grid = np.arange(lmax + 1)
    pixwin = hp.pixwin(nside, lmax=lmax)
    return interp1d(ell_grid, pixwin, bounds_error=False, fill_value=(pixwin[0], 0.0))

# -- Convenient functions for plotting ------------------------------------------
def loading_simsdata(sim_path):
    data = np.load(sim_path)
    ell_eff = data[0]
    Cl_obs = data[1]
    Cl_sims = data[2:]

    C = np.cov(Cl_sims, rowvar=False, ddof=1)
    sigma_Cl_obs = np.sqrt(np.diag(C))
    return ell_eff, Cl_obs, sigma_Cl_obs
