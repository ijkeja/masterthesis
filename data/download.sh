#!/bin/bash
# Convenience wrapper: runs download.py with the destination you specify.
# Usage: bash download.sh /path/to/your/data/directory [--no-sims]

set -e

if [ -z "$1" ]; then
    echo "Usage: bash download.sh <dest_directory> [--no-sims]"
    exit 1
fi

source ~/.bashrc
micromamba activate thesis

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "$SCRIPT_DIR/download.py" --dest "$1" "${@:2}"
