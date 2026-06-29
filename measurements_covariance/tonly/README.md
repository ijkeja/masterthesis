# measurements_covariance/tonly/

T-only (null hypothesis) covariance estimation for the g×T_ν cross-spectra.

## What it does

Runs 300 Planck FFP10 CMB+noise simulation pairs (per frequency) through the full NaMaster pipeline — masking, beam deconvolution, mode-coupling correction — and computes the scatter of the resulting pseudo-Cl spectra. No galaxy signal is injected; this is the covariance under the null hypothesis that g and T_ν are uncorrelated.

Used primarily for computing the detection significance (χ² under the null).

## Files

| File | Description |
|------|-------------|
| `blue_cov_Tonly.py` | Main script: loads FFP10 sims, computes cross-spectra with unWISE map, estimates covariance |
| `blue_cov_Tonly.sh` | SLURM submission script (6 h, 40 CPUs, 256 GB, `regularmedium`) |
| `blue_cov_Tonly.npz` | Pre-computed output (committed); re-running overwrites this |

## Running

```bash
sbatch blue_cov_Tonly.sh
```

or directly:

```bash
python blue_cov_Tonly.py
```

## Output — `blue_cov_Tonly.npz`

Contains the measured cross-spectrum data vector and its T-only covariance matrix across all four frequency pairs and bandpowers.
