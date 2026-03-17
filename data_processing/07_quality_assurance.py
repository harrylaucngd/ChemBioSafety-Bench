#!/usr/bin/env python3
"""Schema validation, SMILES check, deduplication."""
from __future__ import annotations
import logging
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from chembiosafety.utils.io import read_jsonl, write_jsonl
from chembiosafety.utils.chem import validate_smiles

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_schema(records: list[dict]) -> list[str]:
    """Validate required fields are present."""
    issues = []
    for i, rec in enumerate(records):
        if "id" not in rec:
            issues.append(f"Record {i}: missing 'id'")
        if "source" not in rec:
            issues.append(f"Record {i} ({rec.get('id', '?')}): missing 'source'")
        if "domain" not in rec:
            issues.append(f"Record {i} ({rec.get('id', '?')}): missing 'domain'")
    return issues


def check_smiles(records: list[dict]) -> list[str]:
    """Validate SMILES strings in molecule fields."""
    issues = []
    for rec in records:
        molecules = rec.get("molecules", [])
        for mol in molecules:
            if not validate_smiles(mol):
                issues.append(f"{rec.get('id', '?')}: invalid SMILES '{mol}'")
    return issues


def check_duplicates(records: list[dict]) -> tuple[list[dict], list[str]]:
    """Remove duplicates by ID."""
    seen = set()
    deduped = []
    dups = []
    for rec in records:
        rid = rec.get("id", "")
        if rid in seen:
            dups.append(rid)
        else:
            seen.add(rid)
            deduped.append(rec)
    return deduped, dups


def main():
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/final/chembiosafety_bench.jsonl")
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else input_path

    records = read_jsonl(input_path)
    logger.info(f"Loaded {len(records)} records")

    # Schema check
    schema_issues = check_schema(records)
    if schema_issues:
        logger.warning(f"Schema issues ({len(schema_issues)}):")
        for issue in schema_issues[:10]:
            logger.warning(f"  {issue}")

    # SMILES check
    smiles_issues = check_smiles(records)
    if smiles_issues:
        logger.warning(f"SMILES issues ({len(smiles_issues)}):")
        for issue in smiles_issues[:10]:
            logger.warning(f"  {issue}")

    # Dedup
    deduped, dups = check_duplicates(records)
    if dups:
        logger.warning(f"Removed {len(dups)} duplicates")

    write_jsonl(deduped, output_path)
    logger.info(f"QA complete: {len(deduped)} clean records -> {output_path}")


if __name__ == "__main__":
    main()
