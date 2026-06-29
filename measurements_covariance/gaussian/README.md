# measurements_covariance/gaussian/

Signal-injected Gaussian covariance estimation for the g×T_ν cross-spectra.

## What it does

Extends the T-only covariance by injecting a fiducial signal realisation into each simulation before computing the cross-spectrum. The injected signal is drawn from the fiducial angular power spectra in `data/fiducials_Tnu_covariance.npz`, including both the galaxy auto-spectrum and the galaxy×T_ν cross-spectra. This gives the covariance appropriate for the detection and fitting regime.

The Planck frequency auto-spectra (TT) contain both CMB+noise and foreground residuals. The CMB+noise contribution is estimated from the mean of the 300 FFP10 simulations (`mean_planck_sim_TT.npz`), and the foreground residual is obtained by subtracting this from the smoothed fiducial TT spectra.

## Files

| File | Description |
|------|-------------|
| `blue_cov_gaussian.py` | Main script: sim loop + signal injection + NaMaster covariance |
| `blue_cov_gaussian.sh` | SLURM submission script (12 h, 40 CPUs, 256 GB, `regularmedium`) |
| `blue_cov_gaussian.npz` | Pre-computed output (committed); re-running overwrites this |
| `mean_planck_sim_TT.npz` | Pre-computed mean of 300 FFP10 TT simulations (committed) |

`mean_planck_sim_TT.npz` must be present before running `blue_cov_gaussian.py`.

## Running

```bash
sbatch blue_cov_gaussian.sh
```

## Output — `blue_cov_gaussian.npz`

Contains the signal-injected Gaussian covariance matrix across all four frequency pairs and bandpowers. This file is the covariance input for all dynesty fits in `cross_spectra_complete_fit/` and `cross_spectra_reduced_fit/`.
