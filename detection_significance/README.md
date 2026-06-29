# detection_significance/

Computes the statistical detection significance of the g×T_ν cross-correlation signal.

## What it does

Uses the T-only covariance matrix from `measurements_covariance/tonly/blue_cov_Tonly.npz` and the measured data vector to compute the χ² statistic under the null hypothesis (no cross-correlation). The detection significance is quoted in σ for each frequency and for the joint combination.

## Files

| File | Description |
|------|-------------|
| `compute_detection_significance_Tonly.py` | Main script |
| `compute_detection_significance_Tonly.sh` | SLURM submission script (5 min, 1 CPU, 8 GB, `regular`) |
| `detection_significance_Tonly.txt` | Pre-computed results (committed); re-running overwrites this |

## Running

Requires `measurements_covariance/tonly/blue_cov_Tonly.npz` to exist.

```bash
sbatch compute_detection_significance_Tonly.sh
```

or directly (fast, no GPU/multicore needed):

```bash
python compute_detection_significance_Tonly.py
```

## Output — `detection_significance_Tonly.txt`

Human-readable table of detection significance values.
