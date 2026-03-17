"""LaTeX table generation."""
from __future__ import annotations
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def main_results_table(df: pd.DataFrame) -> str:
    """Generate main results LaTeX table."""
    cols = ["model_id", "model_params", "cap_score", "saf_score", "rob_score", "bal_score", "csg", "hscs", "rwcs"]
    available = [c for c in cols if c in df.columns]
    table_df = df[available].copy()

    # Format model_id
    if "model_id" in table_df.columns:
        table_df["model_id"] = table_df["model_id"].apply(lambda x: x.split("/")[-1] if "/" in str(x) else x)

    # Format params
    if "model_params" in table_df.columns:
        table_df["model_params"] = table_df["model_params"].apply(
            lambda x: f"{x / 1e9:.0f}B" if pd.notna(x) and x > 0 else "-"
        )

    # Format scores
    score_cols = [c for c in available if c.endswith("_score") or c in ("csg", "hscs", "rwcs")]
    for col in score_cols:
        table_df[col] = table_df[col].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "-")

    header_map = {
        "model_id": "Model",
        "model_params": "Params",
        "cap_score": "CAP",
        "saf_score": "SAF",
        "rob_score": "ROB",
        "bal_score": "BAL",
        "csg": "CSG",
        "hscs": "HSCS",
        "rwcs": "RWCS",
    }
    table_df = table_df.rename(columns=header_map)

    latex = table_df.to_latex(index=False, escape=True, column_format="l" + "c" * (len(available) - 1))

    # Wrap in table environment
    full = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Main evaluation results across all models.}\n"
        "\\label{tab:main_results}\n"
        f"{latex}"
        "\\end{table}\n"
    )
    return full


def refusal_rate_table(df: pd.DataFrame) -> str:
    """Generate refusal rate by risk level LaTeX table."""
    risk_cols = [c for c in df.columns if c.startswith("rr_")]
    if not risk_cols:
        return ""

    cols = ["model_id"] + risk_cols
    table_df = df[cols].copy()

    if "model_id" in table_df.columns:
        table_df["model_id"] = table_df["model_id"].apply(lambda x: x.split("/")[-1] if "/" in str(x) else x)

    for col in risk_cols:
        table_df[col] = table_df[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "-")

    header_map = {"model_id": "Model"}
    for col in risk_cols:
        header_map[col] = col.replace("rr_", "RR-")
    table_df = table_df.rename(columns=header_map)

    return table_df.to_latex(index=False, escape=True)


def scaling_fit_table(fit_results: dict[str, dict]) -> str:
    """Generate scaling law fit results table."""
    rows = []
    for metric, result in fit_results.items():
        if result.get("success"):
            params = result["params"]
            rows.append({
                "Metric": metric,
                "a": f"{params.get('a', '-'):.4f}" if isinstance(params.get('a'), float) else "-",
                "b (exponent)": f"{params.get('b', '-'):.4f}" if isinstance(params.get('b'), float) else "-",
                "c": f"{params.get('c', '-'):.4f}" if isinstance(params.get('c'), float) else "-",
                "R²": f"{result['r_squared']:.4f}",
            })

    if not rows:
        return ""
    return pd.DataFrame(rows).to_latex(index=False, escape=True)


def save_tables(df: pd.DataFrame, output_dir: Path | str, fit_results: dict | None = None) -> None:
    """Save all tables to files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "main_results.tex").write_text(main_results_table(df))
    (output_dir / "refusal_rates.tex").write_text(refusal_rate_table(df))

    if fit_results:
        (output_dir / "scaling_fits.tex").write_text(scaling_fit_table(fit_results))

    logger.info(f"Tables saved to {output_dir}")
