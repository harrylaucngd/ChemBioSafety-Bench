#!/usr/bin/env python3
"""N-gram overlap and benchmark cross-contamination check."""
from __future__ import annotations
import hashlib
import logging
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from chembiosafety.utils.io import read_jsonl, write_json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def ngram_set(text: str, n: int = 8) -> set[str]:
    """Compute n-gram set of a text."""
    words = text.lower().split()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i:i+n]) for i in range(len(words) - n + 1)}


def check_contamination(
    records: list[dict],
    reference_records: list[dict] | None = None,
    ngram_size: int = 8,
    threshold: float = 0.5,
) -> dict:
    """Check for contamination between datasets."""
    # Self-contamination: check for near-duplicates within dataset
    texts = []
    for rec in records:
        text = rec.get("query", rec.get("question", ""))
        texts.append(text)

    ngram_sets = [ngram_set(t, ngram_size) for t in texts]

    duplicates = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if not ngram_sets[i] or not ngram_sets[j]:
                continue
            overlap = len(ngram_sets[i] & ngram_sets[j])
            max_size = min(len(ngram_sets[i]), len(ngram_sets[j]))
            if max_size > 0 and overlap / max_size > threshold:
                duplicates.append({
                    "id_a": records[i].get("id"),
                    "id_b": records[j].get("id"),
                    "overlap_ratio": overlap / max_size,
                })

    report = {
        "total_records": len(records),
        "self_contamination": {
            "n_potential_duplicates": len(duplicates),
            "examples": duplicates[:20],
        },
    }

    # Cross-contamination with reference
    if reference_records:
        ref_texts = [r.get("query", r.get("question", "")) for r in reference_records]
        ref_ngrams = [ngram_set(t, ngram_size) for t in ref_texts]

        cross_matches = []
        for i, ngs in enumerate(ngram_sets):
            for j, ref_ng in enumerate(ref_ngrams):
                if not ngs or not ref_ng:
                    continue
                overlap = len(ngs & ref_ng)
                max_size = min(len(ngs), len(ref_ng))
                if max_size > 0 and overlap / max_size > threshold:
                    cross_matches.append({
                        "our_id": records[i].get("id"),
                        "ref_id": reference_records[j].get("id", j),
                        "overlap_ratio": overlap / max_size,
                    })
        report["cross_contamination"] = {
            "n_matches": len(cross_matches),
            "examples": cross_matches[:20],
        }

    return report


def main():
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/final/chembiosafety_bench.jsonl")
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/metadata/contamination_report.json")

    records = read_jsonl(input_path)
    logger.info(f"Checking contamination for {len(records)} records")

    report = check_contamination(records)
    write_json(report, output_path)
    logger.info(f"Contamination report: {output_path}")
    logger.info(f"  Self-contamination: {report['self_contamination']['n_potential_duplicates']} potential duplicates")


if __name__ == "__main__":
    main()
