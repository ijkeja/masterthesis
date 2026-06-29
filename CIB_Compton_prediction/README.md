# CIB_Compton_prediction/

Posterior-sampled theory predictions for g×CIB (353/545/857 GHz), g²×CIB, g×y (Compton-y), and g²×y, derived from the reduced-fit posterior.

## What it does

Draws 900 parameter samples from the 68% credible region of the reduced fit posterior (`cross_spectra_reduced_fit/dyn_blueTnu_cross_fixed.npz`) and evaluates the halo-model prediction for:

- g × CIB_ν at 353, 545, 857 GHz (cross-spectrum)
- g² × CIB_ν at 353, 545, 857 GHz (bispectrum)
- g × y (Compton-y cross-spectrum)
- g² × y (Compton-y bispectrum)

The posterior band from the T_ν fit is propagated into the Compton-y and CIB predictions without any additional free parameters (pure prediction from the constrained model).

## Files

| File | Description |
|------|-------------|
| `posteriorsampled_ComptonCIB_compute.py` | Main computation script |
| `posteriorsampled_ComptonCIB_compute.sh` | SLURM submission script (4 h, 48 CPUs, 64 GB, `regular`) |
| `posteriorsampled_ComptonCIB_plot.py` | Plotting script |
| `posteriorsampled_ComptonCIB_theory.npz` | Pre-computed theory band (committed) |
| `posteriorsampled_ComptonCIB_fixed.pdf` | Theory vs. measured spectra (committed) |
| `posteriorsampled_ComptonCIB_validation.pdf` | Validation plot (committed) |

## Running

Requires `cross_spectra_reduced_fit/dyn_blueTnu_cross_fixed.npz`.

```bash
sbatch posteriorsampled_ComptonCIB_compute.sh
python posteriorsampled_ComptonCIB_plot.py    # after compute completes
```

The plotting script also uses `data/fiducials_Compton_covariance.npz` and `data/fiducials_CIB_covariance.npz` for the measured data points.

## Output — `posteriorsampled_ComptonCIB_theory.npz`

Contains the posterior mean and ±1σ band for g×CIB, g²×CIB, g×y, and g²×y at each frequency and multipole.

## Note on covariance

The covariance matrices for the Compton-y and CIB measured spectra are embedded in `data/fiducials_Compton_covariance.npz` and `data/fiducials_CIB_covariance.npz`. These were estimated from the data using a combination of analytic Gaussian covariance (NaMaster) and simulation-based methods; the scripts to recompute them are not included, but the pre-computed values are committed.
