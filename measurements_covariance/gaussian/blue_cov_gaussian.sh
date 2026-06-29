#!/bin/bash
#SBATCH --job-name=blue_cov_gaussian
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=256G
#SBATCH --partition=regularmedium

# NOTE: mean_planck_sim_TT.npz must be present in this directory before running.
# It is included in the repo (pre-computed average of 300 Planck FFP10 T sims).

source ~/.bashrc
micromamba activate thesis

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "$SCRIPT_DIR/blue_cov_gaussian.py"
