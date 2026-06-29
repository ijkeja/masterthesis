#!/bin/bash
#SBATCH --job-name=ps_skew_compute
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --partition=regular

source ~/.bashrc
micromamba activate thesis

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "======================================"
echo "posteriorsampled_skew — compute"
echo "Coarse grids: NELL_SKEW=60, N_INNER_ELL=60, N_THETA=60, CHUNK_SZ=5"
echo "N_SAMPLES=900 from 68% posterior of FINAL_blueTnu_cross_fixed"
echo "Parallelism: Pool over parameter samples (N_WORKERS=47)"
echo "Host: $(hostname)"
echo "Start time: $(date)"
echo "======================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python -u "$SCRIPT_DIR/posteriorsampled_skew_compute.py"

echo "======================================"
echo "End time: $(date)"
echo "======================================"
