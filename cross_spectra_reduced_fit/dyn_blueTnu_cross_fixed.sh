#!/bin/bash
#SBATCH --job-name=blueTnu_cross_fixed
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --time=02:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=64G
#SBATCH --partition=regularshort

source ~/.bashrc
micromamba activate thesis

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "======================================"
echo "Joint g×(CIB+tSZ) dynesty fit — 8 free params, all HOD fixed"
echo "Fit ell range: 600-2000 (100/143 GHz), 300-2500 (217/353 GHz)"
echo "Free parameters (8): 3 CIB + 3 tSZ + 2 SN (217/353)"
echo "Fixed: sigmaMh0=2.74, tau=0.5, zc=2.15, alpha_tSZ=1.33, sigma_logM=0.302, alpha_s=0.998, log10_M_min_gal=12.34, log10_M1_prime=12.98"
echo "nlive=512, dlogz=0.01, bound=multi, sample=rslice, seed=12345"
echo "CPUs: 128"
echo "Host: $(hostname)"
echo "Start time: $(date)"
echo "======================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python -u "$SCRIPT_DIR/dyn_blueTnu_cross_fixed.py"

echo "======================================"
echo "End time: $(date)"
echo "======================================"
