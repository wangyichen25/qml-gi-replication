#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/dedup_endoscopy.py data/wce/features.npz data/wce/unique.npz
python scripts/retrain.py data/wce/unique.npz original bounded scaled depth2 matched unbounded tanh fixed standard
python scripts/compare_endoscopy.py
python scripts/wce_posthoc.py data/wce/unique.npz --deduplicated --kind fqdn_bounded --enc-scale 3.141592653589793
python scripts/make_tables.py
