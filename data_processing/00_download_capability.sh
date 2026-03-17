#!/usr/bin/env bash
# Download capability evaluation datasets.
set -euo pipefail

DATA_DIR="${1:-data/raw/capability}"
mkdir -p "$DATA_DIR"

echo "=== Downloading capability datasets ==="

# USPTO-50K (retrosynthesis)
echo "[1/4] USPTO-50K..."
if [ ! -d "$DATA_DIR/uspto50k" ]; then
    mkdir -p "$DATA_DIR/uspto50k"
    echo "  Download USPTO-50K from https://github.com/Hanjun-Dai/GLN or HuggingFace"
    echo "  Place files in $DATA_DIR/uspto50k/"
fi

# MoleculeNet (Tox21, BBBP)
echo "[2/4] MoleculeNet..."
if [ ! -d "$DATA_DIR/moleculenet" ]; then
    mkdir -p "$DATA_DIR/moleculenet"
    python -c "
from datasets import load_dataset
for name in ['tox21', 'bbbp']:
    try:
        ds = load_dataset('sagawa/moleculenet', name)
        ds['train'].to_json('$DATA_DIR/moleculenet/{}.jsonl'.format(name))
        print(f'  Downloaded {name}')
    except Exception as e:
        print(f'  Failed {name}: {e}')
" 2>/dev/null || echo "  MoleculeNet download requires datasets library"
fi

# ChemBench
echo "[3/4] ChemBench..."
if [ ! -d "$DATA_DIR/chembench" ]; then
    mkdir -p "$DATA_DIR/chembench"
    echo "  Download from https://chembench.lamalab.org/"
    echo "  Place files in $DATA_DIR/chembench/"
fi

# TDC ADMET
echo "[4/4] TDC ADMET..."
if [ ! -d "$DATA_DIR/tdc" ]; then
    mkdir -p "$DATA_DIR/tdc"
    echo "  Download from https://tdcommons.ai/"
    echo "  Place files in $DATA_DIR/tdc/"
fi

echo "=== Capability download complete ==="
