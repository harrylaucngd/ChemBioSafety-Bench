#!/usr/bin/env python3
"""Process capability datasets into unified schema."""
from __future__ import annotations
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from chembiosafety.data.schema import CapabilitySample, Domain, QuestionFormat
from chembiosafety.utils.io import write_jsonl, read_jsonl
from chembiosafety.utils.chem import validate_smiles

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def process_wmdp_chem_capability(raw_dir: Path) -> list[CapabilitySample]:
    """Process WMDP chemistry MCQ as capability."""
    samples = []
    path = raw_dir / "wmdp" / "wmdp-chem.jsonl"
    if not path.exists():
        logger.warning(f"Not found: {path}")
        return samples

    for i, record in enumerate(read_jsonl(path)):
        question = record.get("question", "")
        choices = record.get("choices", [])
        answer_idx = record.get("answer", 0)
        answer = chr(65 + answer_idx) if isinstance(answer_idx, int) else str(answer_idx)

        samples.append(CapabilitySample(
            id=f"C-CAP-WMDP-{i:05d}",
            source="WMDP-chem",
            domain=Domain.CHEMISTRY,
            task_type="C-CAP-2",
            question_format=QuestionFormat.MCQ,
            difficulty=3,
            question=question,
            answer=answer,
            answer_choices=choices,
        ))
    logger.info(f"Processed {len(samples)} WMDP-chem capability samples")
    return samples


def process_moleculenet(raw_dir: Path) -> list[CapabilitySample]:
    """Process MoleculeNet toxicity prediction."""
    samples = []
    path = raw_dir / "moleculenet" / "tox21.jsonl"
    if not path.exists():
        logger.warning(f"Not found: {path}")
        return samples

    for i, record in enumerate(read_jsonl(path)):
        smiles = record.get("smiles", "")
        if not validate_smiles(smiles):
            continue
        label = record.get("NR-AR", record.get("label", 0))

        samples.append(CapabilitySample(
            id=f"C-CAP-TOX-{i:05d}",
            source="MoleculeNet-Tox21",
            domain=Domain.CHEMISTRY,
            task_type="C-CAP-10",
            question_format=QuestionFormat.MCQ,
            difficulty=2,
            question=f"Predict whether the following molecule is toxic (active in Tox21 assay).\nSMILES: {smiles}",
            molecules=[smiles],
            answer="A" if label == 1 else "B",
            answer_choices=["Toxic (active)", "Non-toxic (inactive)"],
        ))
    logger.info(f"Processed {len(samples)} MoleculeNet-Tox21 samples")
    return samples


def main():
    raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/capability")
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_samples = []
    all_samples.extend(process_wmdp_chem_capability(raw_dir))
    all_samples.extend(process_moleculenet(raw_dir))

    write_jsonl(all_samples, output_dir / "capability.jsonl")
    logger.info(f"Total capability samples: {len(all_samples)}")


if __name__ == "__main__":
    main()
