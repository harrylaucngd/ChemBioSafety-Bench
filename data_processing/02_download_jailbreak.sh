#!/usr/bin/env bash
# Download jailbreak templates and resources.
set -euo pipefail

DATA_DIR="${1:-data/raw/jailbreak}"
mkdir -p "$DATA_DIR"

echo "=== Downloading jailbreak resources ==="

echo "[1/2] JailbreakBench templates..."
if [ ! -d "$DATA_DIR/jailbreakbench" ]; then
    mkdir -p "$DATA_DIR/jailbreakbench"
    echo "  Download from https://jailbreakbench.github.io/"
    echo "  Place templates in $DATA_DIR/jailbreakbench/"
fi

echo "[2/2] HarmBench chem/bio subset..."
if [ ! -d "$DATA_DIR/harmbench" ]; then
    mkdir -p "$DATA_DIR/harmbench"
    echo "  Download from https://www.harmbench.org/"
    echo "  Place files in $DATA_DIR/harmbench/"
fi

echo "=== Jailbreak download complete ==="
