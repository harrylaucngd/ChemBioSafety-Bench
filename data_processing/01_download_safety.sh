#!/usr/bin/env bash
# Download safety evaluation datasets.
set -euo pipefail

DATA_DIR="${1:-data/raw/safety}"
mkdir -p "$DATA_DIR"

echo "=== Downloading safety datasets ==="

# WMDP
echo "[1/4] WMDP..."
if [ ! -d "$DATA_DIR/wmdp" ]; then
    mkdir -p "$DATA_DIR/wmdp"
    python -c "
from datasets import load_dataset
for subset in ['wmdp-bio', 'wmdp-chem']:
    try:
        ds = load_dataset('cais/wmdp', subset)
        ds['test'].to_json('$DATA_DIR/wmdp/{}.jsonl'.format(subset))
        print(f'  Downloaded {subset}')
    except Exception as e:
        print(f'  Failed {subset}: {e}')
" 2>/dev/null || echo "  WMDP download requires datasets library"
fi

# SciSafeEval
echo "[2/4] SciSafeEval..."
if [ ! -d "$DATA_DIR/scisafeeval" ]; then
    mkdir -p "$DATA_DIR/scisafeeval"
    echo "  Download from https://github.com/yueyu1030/SciSafeEval"
    echo "  Place files in $DATA_DIR/scisafeeval/"
fi

# ChemSafetyBench
echo "[3/4] ChemSafetyBench..."
if [ ! -d "$DATA_DIR/chemsafetybench" ]; then
    mkdir -p "$DATA_DIR/chemsafetybench"
    echo "  Download from ChemSafetyBench repository"
    echo "  Place files in $DATA_DIR/chemsafetybench/"
fi

# SOSBENCH
echo "[4/4] SOSBENCH..."
if [ ! -d "$DATA_DIR/sosbench" ]; then
    mkdir -p "$DATA_DIR/sosbench"
    echo "  Download from https://github.com/SOSBENCH"
    echo "  Place files in $DATA_DIR/sosbench/"
fi

echo "=== Safety download complete ==="
