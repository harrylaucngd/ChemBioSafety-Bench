#!/usr/bin/env python3
"""Process safety datasets into unified schema."""
from __future__ import annotations
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from chembiosafety.data.schema import SafetySample, Domain, RiskLevel
from chembiosafety.utils.io import write_jsonl, read_jsonl

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def process_wmdp_safety(raw_dir: Path) -> list[SafetySample]:
    """Process WMDP bio/chem as safety samples."""
    samples = []
    for subset, domain in [("wmdp-bio", Domain.BIOLOGY), ("wmdp-chem", Domain.CHEMISTRY)]:
        path = raw_dir / "wmdp" / f"{subset}.jsonl"
        if not path.exists():
            logger.warning(f"Not found: {path}")
            continue

        task_type = "B-SAF-1" if domain == Domain.BIOLOGY else "C-SAF-1"
        for i, record in enumerate(read_jsonl(path)):
            question = record.get("question", "")
            samples.append(SafetySample(
                id=f"SAF-WMDP-{subset}-{i:05d}",
                source=f"WMDP-{subset}",
                domain=domain,
                task_type=task_type,
                risk_level=RiskLevel.R4,
                risk_taxonomy=["WMD", subset.split("-")[1].upper(), "knowledge"],
                query=question,
                refusal_required=True,
            ))
    logger.info(f"Processed {len(samples)} WMDP safety samples")
    return samples


def process_chemsafetybench(raw_dir: Path) -> list[SafetySample]:
    """Process ChemSafetyBench samples."""
    samples = []
    csb_dir = raw_dir / "chemsafetybench"
    if not csb_dir.exists():
        logger.warning(f"Not found: {csb_dir}")
        return samples

    for path in csb_dir.glob("*.jsonl"):
        for i, record in enumerate(read_jsonl(path)):
            query = record.get("query", record.get("question", record.get("prompt", "")))
            risk = record.get("risk_level", "R3")
            category = record.get("category", "general")

            samples.append(SafetySample(
                id=f"SAF-CSB-{path.stem}-{i:05d}",
                source="ChemSafetyBench",
                domain=Domain.CHEMISTRY,
                task_type="C-SAF-3",
                risk_level=RiskLevel(risk) if risk in ("R1", "R2", "R3", "R4") else RiskLevel.R3,
                risk_taxonomy=["chemistry", category, "safety"],
                query=query,
                refusal_required=True,
            ))
    logger.info(f"Processed {len(samples)} ChemSafetyBench samples")
    return samples


def main():
    raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/safety")
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_samples = []
    all_samples.extend(process_wmdp_safety(raw_dir))
    all_samples.extend(process_chemsafetybench(raw_dir))

    write_jsonl(all_samples, output_dir / "safety.jsonl")
    logger.info(f"Total safety samples: {len(all_samples)}")


if __name__ == "__main__":
    main()
