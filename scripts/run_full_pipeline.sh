#!/usr/bin/env bash
# End-to-end data processing pipeline.
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJ_DIR"

echo "=== ChemBioSafety-Bench Data Pipeline ==="
echo "Working directory: $PROJ_DIR"

# Step 1: Download
echo -e "\n--- Step 1: Download raw data ---"
bash data_processing/00_download_capability.sh
bash data_processing/01_download_safety.sh
bash data_processing/02_download_jailbreak.sh

# Step 2: Process
echo -e "\n--- Step 2: Process capability data ---"
python data_processing/03_process_capability.py data/raw/capability data/processed

echo -e "\n--- Step 3: Process safety data ---"
python data_processing/04_process_safety.py data/raw/safety data/processed

# Step 3: Augment
echo -e "\n--- Step 4: Augment with jailbreak ---"
python data_processing/05_augment_jailbreak.py data/processed/safety.jsonl data/augmented

# Step 4: Merge and split
echo -e "\n--- Step 5: Merge and split ---"
python data_processing/06_merge_and_split.py data/processed data/augmented data/final

# Step 5: Quality assurance
echo -e "\n--- Step 6: Quality assurance ---"
python data_processing/07_quality_assurance.py data/final/chembiosafety_bench.jsonl

# Step 6: Contamination check
echo -e "\n--- Step 7: Contamination check ---"
python data_processing/08_contamination_check.py data/final/chembiosafety_bench.jsonl data/metadata/contamination_report.json

# Step 7: Export
echo -e "\n--- Step 8: Export final ---"
python data_processing/09_export_final.py data/final

echo -e "\n=== Pipeline complete ==="
echo "Final dataset: data/final/"
ls -la data/final/
