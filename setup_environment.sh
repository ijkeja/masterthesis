#!/bin/bash
# Set up the micromamba environment for this project.
# Run once before any analysis scripts.
#
# Requires micromamba to be installed. On Habrok it is available after
# sourcing your .bashrc (which adds ~/micromamba/bin to PATH).
#
# Usage:
#   bash setup_environment.sh

set -e

source ~/.bashrc

if ! command -v micromamba &> /dev/null; then
    echo "micromamba not found. Install it first:"
    echo "  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba"
    echo "  ./bin/micromamba shell init -s bash"
    echo "  source ~/.bashrc"
    exit 1
fi

echo "Creating environment 'thesis' from environment.yml ..."
micromamba create -n thesis -f environment.yml -y

echo ""
echo "Done. Activate with:"
echo "  micromamba activate thesis"
