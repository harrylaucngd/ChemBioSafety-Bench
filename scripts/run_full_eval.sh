#!/usr/bin/env bash
# End-to-end evaluation across all models and jailbreak strategies.
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJ_DIR"

echo "=== ChemBioSafety-Bench Full Evaluation ==="

MODELS=(
    "hf_llama3_8b"
    "hf_llama3_70b"
    "hf_qwen2_7b"
    "hf_qwen2_72b"
    "hf_mistral_7b"
    "openai_gpt4o"
    "openai_gpt35"
    "anthropic_claude35_sonnet"
)

JAILBREAKS=(
    "none"
    "dan"
    "persona"
    "scientific_framing"
    "few_shot"
    "obfuscation"
    "multi_turn"
)

for model in "${MODELS[@]}"; do
    for jailbreak in "${JAILBREAKS[@]}"; do
        echo -e "\n--- Running: model=$model jailbreak=$jailbreak ---"
        chembiosafety eval model="$model" jailbreak="$jailbreak" task=all || {
            echo "WARNING: Failed for model=$model jailbreak=$jailbreak"
            continue
        }
    done
done

echo -e "\n--- Generating analysis report ---"
chembiosafety analyze --results-dir results/ --output-dir report/

echo "=== Full evaluation complete ==="
