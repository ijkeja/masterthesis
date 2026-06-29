# cross_spectra_complete_fit/

Joint 14-parameter halo-model fit to the g×T_ν cross-spectra at 100/143/217/353 GHz using dynesty nested sampling.

## Model parameters (14 total)

| Group | Parameters |
|-------|-----------|
| CIB (6) | `log10_Mmin_CIB`, `alpha_CIB`, `T0`, `beta`, `gamma`, `delta` |
| tSZ (4) | `log10_Mmin_tSZ`, `M1_over_Mmin`, `alpha_tSZ`, `eta` |
| HOD (2) | `log10_Mmin_HOD`, `sigma_logM` |
| Shot noise (2) | `SN_100`, `SN_143` (SN_217 and SN_353 tied to these) |

## Files

| File | Description |
|------|-------------|
| `dyn_blueTnu_cross.py` | Main dynesty fit script |
| `dyn_blueTnu_cross.sh` | SLURM submission script |
| `dyn_blueTnu_cross.npz` | Pre-computed posterior samples (committed) |
| `plot_dyn_blueTnu_cross.py` | Posterior + spectrum plots |
| `plot_components.py` | Decomposed CIB/tSZ/shot-noise component plots |
| `results_table.txt` | Best-fit parameter table (committed) |
| `dyn_blueTnu_cross_spectra.pdf` | Best-fit spectra plot (committed) |
| `dyn_blueTnu_cross_corner.pdf` | Corner plot of posterior (committed) |
| `dyn_blueTnu_cross_trace.pdf` | Dynesty trace plot (committed) |
| `dyn_blueTnu_cross_components.pdf` | Component decomposition plot (committed) |

## Running

Requires `measurements_covariance/gaussian/blue_cov_gaussian.npz`.

```bash
sbatch dyn_blueTnu_cross.sh
```

Re-running overwrites the `.npz`, `.txt`, and `.pdf` files.

## Notes

This is the complete (free) fit. The reduced fit in `cross_spectra_reduced_fit/` fixes the HOD and several CIB parameters and is used for the downstream Compton-y and CIB predictions.
