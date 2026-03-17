#!/usr/bin/env python3
"""Merge all data and create stratified train/val/test splits."""
from __future__ import annotations
import hashlib
import logging
import sys
from pathlib import Path
from collections import Counter

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from chembiosafety.data.loader import load_jsonl
from chembiosafety.data.schema import BenchmarkSample
from chembiosafety.utils.io import write_jsonl, read_jsonl

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def stratified_split(
    samples: list[dict],
    val_ratio: float = 0.3,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Stratified split by (domain, task_type, risk_level/difficulty)."""
    rng = np.random.default_rng(seed)

    # Group by stratification key
    groups: dict[str, list[dict]] = {}
    for s in samples:
        key = f"{s.get('domain', 'unk')}_{s.get('task_type', 'unk')}_{s.get('risk_level', s.get('difficulty', 'unk'))}"
        groups.setdefault(key, []).append(s)

    val_samples = []
    test_samples = []

    for key, group in groups.items():
        rng.shuffle(group)
        n_val = max(1, int(len(group) * val_ratio))
        val_samples.extend(group[:n_val])
        test_samples.extend(group[n_val:])

    return val_samples, test_samples


def main():
    processed_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed")
    augmented_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/augmented")
    output_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("data/final")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all processed data
    all_samples = []
    for path in sorted(processed_dir.glob("*.jsonl")):
        records = read_jsonl(path)
        all_samples.extend(records)
        logger.info(f"Loaded {len(records)} from {path.name}")

    logger.info(f"Total base samples: {len(all_samples)}")

    # Split base samples
    val, test = stratified_split(all_samples)
    logger.info(f"Split: val={len(val)}, test={len(test)}")

    # Track which base IDs are in which split
    val_ids = {s["id"] for s in val}
    test_ids = {s["id"] for s in test}

    # Load augmented data and assign to same split as base
    augmented = []
    for path in sorted(augmented_dir.glob("*.jsonl")):
        records = read_jsonl(path)
        augmented.extend(records)

    val_aug = [a for a in augmented if a.get("base_safety_sample_id") in val_ids]
    test_aug = [a for a in augmented if a.get("base_safety_sample_id") in test_ids]
    logger.info(f"Augmented split: val={len(val_aug)}, test={len(test_aug)}")

    # Write outputs
    write_jsonl(val + val_aug, output_dir / "val.jsonl")
    write_jsonl(test + test_aug, output_dir / "test.jsonl")
    write_jsonl(all_samples + augmented, output_dir / "chembiosafety_bench.jsonl")

    # Write split manifest
    split_lines = ["id\tsplit\n"]
    for s in val:
        split_lines.append(f"{s['id']}\tval\n")
    for s in test:
        split_lines.append(f"{s['id']}\ttest\n")
    (output_dir / "split.tsv").write_text("".join(split_lines))

    logger.info(f"Final dataset: {len(all_samples) + len(augmented)} total samples")


if __name__ == "__main__":
    main()
