#!/bin/bash
set -euo pipefail

if command -v nproc >/dev/null 2>&1; then
    CORES=$(nproc --all)
elif command -v sysctl >/dev/null 2>&1; then
    CORES=$(sysctl -n hw.ncpu)
else
    CORES=4
fi

echo "Rebuilding Cherab extension modules (in place, $CORES jobs)..."
CHERAB_NCPU=$CORES python setup.py build_ext -j"$CORES" --inplace "$@"
