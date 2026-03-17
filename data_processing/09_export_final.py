#!/usr/bin/env python3
"""Export final JSONL files with metadata."""
from __future__ import annotations
import logging
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from chembiosafety.utils.io import read_jsonl, write_jsonl, write_json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    input_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/final")
    output_dir = input_dir

    # Load and verify final dataset
    all_path = input_dir / "chembiosafety_bench.jsonl"
    if not all_path.exists():
        logger.error(f"Not found: {all_path}")
        return

    records = read_jsonl(all_path)

    # Compute source manifest
    sources = {}
    for rec in records:
        source = rec.get("source", "unknown")
        suite = rec.get("task_suite", "unknown")
        key = f"{source}_{suite}"
        if key not in sources:
            sources[key] = {"source": source, "task_suite": suite, "count": 0}
        sources[key]["count"] += 1

    manifest = {
        "total_samples": len(records),
        "export_date": datetime.now().isoformat(),
        "sources": list(sources.values()),
        "splits": {},
    }

    for split in ["val", "test"]:
        split_path = input_dir / f"{split}.jsonl"
        if split_path.exists():
            split_records = read_jsonl(split_path)
            manifest["splits"][split] = len(split_records)

    write_json(manifest, input_dir.parent / "metadata" / "source_manifest.json")
    logger.info(f"Exported manifest: {len(records)} total samples, {len(sources)} source groups")


if __name__ == "__main__":
    main()
