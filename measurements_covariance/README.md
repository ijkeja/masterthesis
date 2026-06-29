# measurements_covariance/

Covariance matrix estimation for the g×T_ν cross-spectra, based on 300 Planck FFP10 CMB+noise simulations per frequency with an injected signal.

The covariance is computed in two variants:

| Subfolder | Description | Output |
|-----------|-------------|--------|
| `tonly/` | T-only (null hypothesis): only CMB+noise simulations, no signal injection | `blue_cov_Tonly.npz` |
| `gaussian/` | Signal-injected: CMB+noise + fiducial signal realisation added | `blue_cov_gaussian.npz` |

The signal-injected covariance (`blue_cov_gaussian.npz`) is used as the data covariance in all downstream dynesty fits.

---

## workspaces/

Pre-computed NaMaster mode-coupling matrices (workspaces) for each g×T_ν pair. These are large binary files (~48 MB each) committed to the repo to avoid recomputing them.

| File | Description |
|------|-------------|
| `ws_bluex100_cross.fits` | Workspace for g × T_100 |
| `ws_bluex143_cross.fits` | Workspace for g × T_143 |
| `ws_bluex217_cross.fits` | Workspace for g × T_217 |
| `ws_bluex353_cross.fits` | Workspace for g × T_353 |

These are loaded via `paths.WS_PATHS` in all covariance and fitting scripts. If you need to recompute them, use `pymaster.NmtWorkspace` with the same masks and binning scheme as in `blue_cov_Tonly.py`.

---

## Running order

1. Run `tonly/blue_cov_Tonly.py` first — it also computes the measured cross-spectra (the data vector).
2. Run `gaussian/blue_cov_gaussian.py` — produces the covariance used for fitting.

Both scripts are compute-heavy (FFP10 × NaMaster over 300 realisations). Use the SLURM scripts on Habrok:

```bash
sbatch tonly/blue_cov_Tonly.sh
sbatch gaussian/blue_cov_gaussian.sh    # after Tonly completes if needed
```
