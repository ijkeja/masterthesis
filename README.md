# unWISE × Planck cross-correlation analysis

Code accompanying the master's thesis on cross-correlations between the unWISE blue galaxy sample and Planck frequency maps, Compton-y map, and HI-cleaned CIB maps.

The analysis measures and models:
- **g × T_ν**: cross-spectrum of galaxies with Planck HFI maps at 100/143/217/353 GHz
- **g² × T_ν**: skew-spectrum (bispectrum proxy) of galaxies with the same maps
- **g × y / g² × y**: galaxy cross-correlation with the Planck NILC Compton-y map
- **g × CIB / g² × CIB**: galaxy cross-correlation with Lenz et al. (2019) CIB maps at 353/545/857 GHz

Power spectra are computed with NaMaster (MASTER algorithm). Halo-model theory predictions are fit with dynesty (nested sampling).

---

## Quick start

### 1. Set up the environment

```bash
bash setup_environment.sh    # creates micromamba env 'thesis'
micromamba activate thesis
```

### 2. Download large data files

Edit `paths.py` to set `_DATA_BASE` to wherever you want to store the maps, then:

```bash
bash data/download.sh /path/to/your/data --no-sims   # maps only (~10 GB)
bash data/download.sh /path/to/your/data             # maps + FFP10 sims (~100 GB)
```

See `data/README.md` for details on the unWISE maps (not publicly downloadable).

### 3. Run the analysis (in order)

| Step | Folder | Script | Notes |
|------|--------|--------|-------|
| 1 | `measurements_covariance/tonly/` | `blue_cov_Tonly.py` | T-only covariance (null hypothesis) |
| 2 | `measurements_covariance/gaussian/` | `blue_cov_gaussian.py` | Full covariance with signal injection |
| 3 | `detection_significance/` | `compute_detection_significance_Tonly.py` | Needs step 1 |
| 4 | `cross_spectra_reduced_fit/` | `dyn_blueTnu_cross_fixed.py` | 8-param fit; needs step 2 |
| 5 | `cross_spectra_complete_fit/` | `dyn_blueTnu_cross.py` | 14-param fit; needs step 2 |
| 6 | `skew_spectra_prediction/` | `posteriorsampled_skew_compute.py` | Needs step 4 |
| 7 | `CIB_Compton_prediction/` | `posteriorsampled_ComptonCIB_compute.py` | Needs step 4 |

Each folder contains a `.sh` SLURM submission script — use `sbatch <script>.sh` on Habrok.

Pre-computed outputs (`.npz` files and `.pdf` plots) are already included in the repo and will be overwritten if you re-run the scripts.

---

## Repository layout

```
masterthesis/
├── paths.py                        ← USER CONFIGURES THIS (data paths)
├── environment.yml                 ← micromamba environment
├── setup_environment.sh            ← environment install script
│
├── data/                           ← small data files + download script
│   ├── filtered_snu_planck.fits    ← Planck HFI bandpass-filtered SEDs
│   ├── unWISE_blue_xmatch_dndz.txt ← unWISE blue dN/dz from spectroscopic cross-match
│   ├── fiducials_Tnu_covariance.npz  ← gT + TT fiducial spectra for covariance sim
│   ├── fiducials_Compton_covariance.npz ← gy + auto fiducials for Compton covariance
│   ├── fiducials_CIB_covariance.npz   ← gCIB + auto fiducials for CIB covariance
│   └── download.py / download.sh   ← download large maps from PLA + Dataverse
│
├── halo_and_utils/                 ← halo-model library + NaMaster utilities
│   ├── halomodel/                  ← cosmology, halo, galaxy, CIB, tSZ modules
│   └── utils/                     ← NaMaster helpers, beam/pixel window functions
│
├── measurements_covariance/        ← covariance estimation from FFP10 sims
│   ├── workspaces/                 ← pre-computed NaMaster mode-coupling matrices
│   ├── tonly/                      ← CMB+noise only (null hypothesis covariance)
│   └── gaussian/                   ← signal-injected covariance (used for fitting)
│
├── detection_significance/         ← SNR of gT and g²T detections
│
├── cross_spectra_complete_fit/     ← 14-parameter joint CIB+tSZ+HOD dynesty fit
├── cross_spectra_reduced_fit/      ← 8-parameter fit (HOD and some CIB params fixed)
│
├── skew_spectra_prediction/        ← posterior-sampled g²×T_ν bispectrum theory
└── CIB_Compton_prediction/         ← posterior-sampled g×CIB and g×y theory
```

---

## Data

See `data/README.md` for the full list of required files.

**Included in the repo** (small, ≤ a few MB):
- Planck HFI bandpass-filtered SEDs (`filtered_snu_planck.fits`)
- unWISE blue-sample dN/dz (`unWISE_blue_xmatch_dndz.txt`)
- Fiducial/smoothed power spectra (`fiducials_*.npz`)
- Pre-computed NaMaster workspaces (`measurements_covariance/workspaces/*.fits`)
- Pre-computed sim mean for residual foreground (`measurements_covariance/gaussian/mean_planck_sim_TT.npz`)

**Downloaded separately** (see `data/download.py`):
- Planck HFI PR3 frequency maps (100/143/217/353 GHz)
- Planck PR3 CMB common mask
- Planck FFP10 CMB+noise simulations (300 realisations per frequency)
- Planck NILC Compton-y map and mask
- Lenz et al. (2019) HI-cleaned CIB maps and masks

**Not publicly available** (request from authors):
- unWISE blue-sample galaxy maps, weights, and mask (contact Alex Krolewski)

---

## Fiducial and smoothed spectra

The fiducials in `data/fiducials_Tnu_covariance.npz` come from simple least-squares fits to the measured spectra (ball-park estimates), with the Planck-frequency auto-spectra additionally smoothed to remove noise fluctuations. The smoothed TT spectra (`cl_T{i}T{j}_fid`) are used to describe the signal contribution to the covariance; the galaxy and gT fiducials (`cl_blue_auto_fid`, `cl_bluex{freq}_fid`) are used for the signal injection.

The pre-computed average of the 300 Planck FFP10 simulations (`mean_planck_sim_TT.npz`) gives the CMB+noise contribution to the TT auto-spectra and is subtracted from the smoothed fiducial to obtain the foreground residual for the gaussian covariance.

---

## Reproducibility

All random seeds are fixed (`DYNESTY_SEED=12345`, `np.random.seed(12345 + sim_number)` in the covariance sims, `RNG_SEED=42` for posterior draws). Running the scripts in the order above on the same input data should reproduce all figures and numbers in the thesis exactly.
