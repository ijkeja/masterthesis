#!/bin/bash
#SBATCH --job-name=ps_ComptonCIB_compute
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
echo "posteriorsampled_ComptonCIB — compute"
echo "Cross: NELL_CROSS=160  |  Skew: NELL=40, N_INNER=30, N_THETA=30"
echo "N_SAMPLES=900 from 68% posterior of FINAL_blueTnu_cross_fixed"
echo "Parallelism: Pool over parameter samples (N_WORKERS=47)"
echo "Host: $(hostname)"
echo "Start time: $(date)"
echo "======================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python -u "$SCRIPT_DIR/posteriorsampled_ComptonCIB_compute.py"

echo "======================================"
echo "End time: $(date)"
echo "======================================"
