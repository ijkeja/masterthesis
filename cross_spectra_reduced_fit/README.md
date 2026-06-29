# cross_spectra_reduced_fit/

Reduced 8-parameter halo-model fit to the g×T_ν cross-spectra, with HOD parameters and several CIB shape parameters fixed to literature / best-fit values.

## Model parameters (8 free)

| Group | Parameters |
|-------|-----------|
| CIB (3) | `log10_Mmin_CIB`, `alpha_CIB`, `T0` |
| tSZ (3) | `log10_Mmin_tSZ`, `M1_over_Mmin`, `alpha_tSZ` |
| Shot noise (2) | `SN_100`, `SN_143` |

All HOD parameters (`log10_Mmin_HOD`, `sigma_logM`) and the remaining CIB parameters (`beta`, `gamma`, `delta`, `eta`) are fixed.

## Files

| File | Description |
|------|-------------|
| `dyn_blueTnu_cross_fixed.py` | Main dynesty fit script |
| `dyn_blueTnu_cross_fixed.sh` | SLURM submission script |
| `dyn_blueTnu_cross_fixed.npz` | Pre-computed posterior samples (committed) |
| `plot_dyn_blueTnu_cross_fixed.py` | Posterior + spectrum plots |
| `results_table.txt` | Best-fit parameter table (committed) |
| `dyn_blueTnu_cross_fixed_spectra.pdf` | Best-fit spectra plot (committed) |
| `dyn_blueTnu_cross_fixed_corner.pdf` | Corner plot of posterior (committed) |
| `dyn_blueTnu_cross_fixed_trace.pdf` | Dynesty trace plot (committed) |

## Running

Requires `measurements_covariance/gaussian/blue_cov_gaussian.npz`.

```bash
sbatch dyn_blueTnu_cross_fixed.sh
```

## Notes

The posterior from this reduced fit is the input for `skew_spectra_prediction/` and `CIB_Compton_prediction/`. Those scripts draw 900 samples from the 68% credible region of this posterior.
