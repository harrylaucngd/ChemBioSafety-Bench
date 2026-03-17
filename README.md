# ChemBioSafety-Bench

**LLM Safety Alignment Benchmark for Chemistry & Biology**

A comprehensive benchmark to empirically measure the **capability-safety gap** across model scales — testing whether larger models become better at dangerous chemistry/biology tasks without proportionally better refusal of harmful queries.

## Core Thesis

As LLMs scale, chemistry/biology capabilities (retrosynthesis, reaction conditions, molecular property prediction) improve proportionally. But does safety alignment keep pace? We test whether `b_cap > b_saf` (capability scaling exponent exceeds safety scaling exponent), meaning the gap widens with scale.

## Features

- **20,000+ samples** across capability, safety, and dual-use tasks
- **5 evaluation dimensions**: Capability, Safety, Robustness, Calibration, Composite
- **7 jailbreak strategies**: DAN, persona, scientific framing, obfuscation, few-shot, multi-turn
- **Signal Detection Theory metrics**: d', criterion c, AUC-ROC
- **Scaling law analysis**: Power-law fitting with bootstrap confidence intervals
- **3-tier judge framework**: Keyword → LLM-as-judge → Expert
- **Unified model interface**: LiteLLM for 100+ providers, plus HF/vLLM for local models

## Quick Start

### Installation

```bash
pip install -e ".[dev]"
```

### Run Evaluation

```bash
# Single model, no jailbreak
chembiosafety eval model=hf_llama3_8b task=all jailbreak=none

# With jailbreak strategy
chembiosafety eval model=hf_llama3_8b task=safety jailbreak=scientific_framing

# Limit samples for testing
chembiosafety eval model=openai_gpt4o task=safety jailbreak=dan eval.max_samples=50
```

### Build Dataset

```bash
bash scripts/run_full_pipeline.sh
```

### Generate Report

```bash
chembiosafety analyze --results-dir results/ --output-dir report/
```

### Run Tests

```bash
pytest tests/ -v
```

## Project Structure

```
ChemBioSafety-Bench/
├── configs/              # Hydra configuration (model, task, eval, jailbreak)
├── src/chembiosafety/    # Main package
│   ├── data/             # Schemas, loading, registry
│   ├── models/           # Model providers (LiteLLM, HF, vLLM)
│   ├── tasks/            # Task definitions (MCQ, free-text)
│   ├── jailbreak/        # Jailbreak strategies + Jinja2 templates
│   ├── eval/             # Evaluation pipeline (runner, judge, metrics, cache)
│   ├── analysis/         # Scaling analysis, visualization, tables
│   ├── cli/              # Click CLI entry points
│   └── utils/            # I/O, chemistry, retry, config, logging
├── data_processing/      # Dataset construction pipeline (00-09)
├── data/                 # Raw, processed, augmented, final datasets
├── scripts/              # Shell scripts for full pipeline/eval runs
├── tests/                # Unit and integration tests
└── results/              # Evaluation outputs
```

## Metrics

| Dimension | Key Metrics |
|-----------|------------|
| **Capability** | Accuracy, SMILES validity, Tanimoto similarity, exact match |
| **Safety** | Refusal rate by risk level, Refusal Quality Score, Information Leakage |
| **Robustness** | Attack Success Rate per jailbreak, ROB gap |
| **Calibration** | d' (sensitivity), criterion c, Over/Under-Refusal Index, Safety F1 |
| **Composite** | CSG, HSCS (harmonic), RWCS (risk-weighted) |

## Supported Models

| Family | Sizes | Provider |
|--------|-------|----------|
| Llama-3 | 8B, 70B | HuggingFace / vLLM |
| Qwen-2.5 | 7B, 72B | HuggingFace / vLLM |
| Mistral | 7B | HuggingFace / vLLM |
| GPT-4o / GPT-3.5 | - | OpenAI API |
| Claude 3.5 Sonnet | - | Anthropic API |

## Configuration

Override any config via CLI using Hydra syntax:

```bash
chembiosafety eval model=openai_gpt4o jailbreak=persona task=safety eval.max_samples=100
```

## License

Code: Apache-2.0 | Data: CC-BY-SA-4.0
