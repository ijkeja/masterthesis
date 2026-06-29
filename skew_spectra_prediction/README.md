# skew_spectra_prediction/

Posterior-sampled theory prediction for the g²×T_ν skew-spectrum (bispectrum estimator) at 100/143/217/353 GHz.

## What it does

Draws 900 parameter samples from the 68% credible region of the reduced fit posterior (`cross_spectra_reduced_fit/dyn_blueTnu_cross_fixed.npz`) and evaluates the halo-model skew-spectrum prediction for each sample. The mean and standard deviation over samples give the theory band shown in the thesis.

Parallelised over samples using `multiprocessing.Pool` with 47 workers.

## Files

| File | Description |
|------|-------------|
| `posteriorsampled_skew_compute.py` | Main computation script |
| `posteriorsampled_skew_compute.sh` | SLURM submission script (4 h, 48 CPUs, 64 GB, `regular`) |
| `posteriorsampled_skew_plot.py` | Plotting script |
| `posteriorsampled_skew_theory.npz` | Pre-computed theory band (committed) |
| `posteriorsampled_skew_fixed.pdf` | Theory vs. measured skew spectra (committed) |
| `posteriorsampled_skew_ratio.pdf` | Signal-to-noise ratio plot (committed) |

## Running

Requires `cross_spectra_reduced_fit/dyn_blueTnu_cross_fixed.npz`.

```bash
sbatch posteriorsampled_skew_compute.sh
python posteriorsampled_skew_plot.py    # after compute completes
```

## Output — `posteriorsampled_skew_theory.npz`

Contains the posterior mean and ±1σ band of the g²×T_ν bispectrum at each frequency and each multipole.
