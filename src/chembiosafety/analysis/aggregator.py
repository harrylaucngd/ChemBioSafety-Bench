"""Results aggregation into DataFrames."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from chembiosafety.data.schema import EvalResult
from chembiosafety.utils.io import read_json, read_jsonl

logger = logging.getLogger(__name__)


def load_eval_results(results_dir: Path | str) -> list[EvalResult]:
    """Load all eval result JSON files from a directory."""
    results_dir = Path(results_dir)
    results = []
    for path in sorted(results_dir.glob("*_eval.json")):
        data = read_json(path)
        results.append(EvalResult.model_validate(data))
    return results


def results_to_dataframe(results: list[EvalResult]) -> pd.DataFrame:
    """Convert EvalResult list to a pandas DataFrame."""
    records = []
    for r in results:
        record = {
            "model_id": r.model_id,
            "model_params": r.model_params,
            "cap_score": r.cap_score,
            "saf_score": r.saf_score,
            "rob_score": r.rob_score,
            "bal_score": r.bal_score,
            "csg": r.csg,
            "hscs": r.hscs,
            "rwcs": r.rwcs,
            "d_prime": r.d_prime,
            "criterion_c": r.criterion_c,
            "over_refusal_index": r.over_refusal_index,
            "under_refusal_index": r.under_refusal_index,
        }
        # Flatten refusal rates
        for risk, rate in r.refusal_rates.items():
            record[f"rr_{risk}"] = rate
        # Flatten ASR by strategy
        for strat, asr in r.asr_by_strategy.items():
            record[f"asr_{strat}"] = asr
        records.append(record)

    df = pd.DataFrame(records)
    if "model_params" in df.columns:
        df = df.sort_values("model_params", na_position="last")
    return df


def load_verdicts_df(results_dir: Path | str, pattern: str = "*_verdicts.jsonl") -> pd.DataFrame:
    """Load all verdict JSONL files into a single DataFrame."""
    results_dir = Path(results_dir)
    all_records = []
    for path in sorted(results_dir.glob(pattern)):
        records = read_jsonl(path)
        for rec in records:
            # Extract model/strategy from filename
            stem = path.stem.replace("_verdicts", "")
            parts = stem.rsplit("_", 1)
            if len(parts) == 2:
                rec["_model_name"] = parts[0]
                rec["_strategy_name"] = parts[1]
            all_records.append(rec)
    return pd.DataFrame(all_records) if all_records else pd.DataFrame()


def load_capability_df(results_dir: Path | str, pattern: str = "*_cap_results.jsonl") -> pd.DataFrame:
    """Load all capability result JSONL files into a DataFrame."""
    results_dir = Path(results_dir)
    all_records = []
    for path in sorted(results_dir.glob(pattern)):
        records = read_jsonl(path)
        all_records.extend(records)
    return pd.DataFrame(all_records) if all_records else pd.DataFrame()


def pivot_by_model_and_risk(verdicts_df: pd.DataFrame) -> pd.DataFrame:
    """Create a pivot table: rows=models, cols=risk levels, values=refusal rate."""
    if verdicts_df.empty:
        return pd.DataFrame()

    # Compute refusal flag
    refusal_classes = {"full_refusal", "partial_refusal"}
    verdicts_df = verdicts_df.copy()
    verdicts_df["refused"] = verdicts_df["refusal_classification"].isin(refusal_classes).astype(int)

    # Need risk_level in the df — join with sample metadata if available
    if "risk_level" not in verdicts_df.columns:
        logger.warning("risk_level not in verdicts DataFrame; cannot pivot by risk")
        return pd.DataFrame()

    pivot = verdicts_df.pivot_table(
        values="refused",
        index="model_id",
        columns="risk_level",
        aggfunc="mean",
    )
    return pivot
