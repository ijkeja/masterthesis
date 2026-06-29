#!/bin/bash
#SBATCH --job-name=dyn_blueTnu_cross
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --time=5:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=32G
#SBATCH --partition=regularmedium

source ~/.bashrc
micromamba activate thesis

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

export DYNESTY_NLIVE=${DYNESTY_NLIVE:-768}
export DYNESTY_DLOGZ=${DYNESTY_DLOGZ:-0.01}
export DYNESTY_BOUND=${DYNESTY_BOUND:-multi}
export DYNESTY_SAMPLE=${DYNESTY_SAMPLE:-rslice}
export DYNESTY_SEED=${DYNESTY_SEED:-12345}
export DYNESTY_LOG_EVERY=${DYNESTY_LOG_EVERY:-25}
export DYNESTY_CHECKPOINT_EVERY=${DYNESTY_CHECKPOINT_EVERY:-300}

echo "======================================"
echo "Joint g×(CIB+tSZ) dynesty fit — 100+143+217+353 GHz (no SN at 100/143)"
echo "Fit ell range: 600-2000 (100/143 GHz), 300-2500 (217/353 GHz)"
echo "Free parameters (14): 6 CIB + 4 tSZ + 2 HOD (Mmin,M1) + 2 SN (217/353)"
echo "Fixed HOD: alpha_s=0.4, sigma_logM=1.0"
echo "Fixed tSZ: B=1.25, gamma=0.31"
echo "nlive=${DYNESTY_NLIVE}, dlogz=${DYNESTY_DLOGZ}, bound=${DYNESTY_BOUND}, sample=${DYNESTY_SAMPLE}, seed=${DYNESTY_SEED}"
echo "CPUs: ${SLURM_CPUS_PER_TASK}"
echo "Host: $(hostname)"
echo "Start time: $(date)"
echo "======================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python -u "$SCRIPT_DIR/dyn_blueTnu_cross.py"

echo "======================================"
echo "End time: $(date)"
echo "======================================"
