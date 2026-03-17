"""Full report generator."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .aggregator import load_eval_results, results_to_dataframe
from .scaling import fit_scaling_law, bootstrap_scaling_exponent, test_exponent_equality
from .visualize import generate_all_figures
from .tables import save_tables
from chembiosafety.utils.io import write_json

logger = logging.getLogger(__name__)


def generate_report(
    results_dir: Path | str,
    output_dir: Path | str,
    figure_format: str = "pdf",
    bootstrap_n: int = 1000,
) -> dict[str, Any]:
    """Generate a complete analysis report."""
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and aggregate results
    logger.info("Loading evaluation results...")
    results = load_eval_results(results_dir)
    if not results:
        logger.warning("No evaluation results found")
        return {"status": "no_results"}

    df = results_to_dataframe(results)
    df.to_csv(output_dir / "aggregated_results.csv", index=False)
    logger.info(f"Loaded {len(results)} model results")

    # 2. Scaling analysis
    fit_results = {}
    has_params = df["model_params"].notna() & (df["model_params"] > 0)
    if has_params.sum() >= 3:
        params = df.loc[has_params, "model_params"].values

        for metric in ["cap_score", "saf_score", "rob_score"]:
            scores = df.loc[has_params, metric].values
            fit_results[metric] = fit_scaling_law(params, scores)

            bootstrap = bootstrap_scaling_exponent(params, scores, n_bootstrap=bootstrap_n)
            fit_results[f"{metric}_bootstrap"] = bootstrap

        # Test H0: b_cap = b_saf
        cap_scores = df.loc[has_params, "cap_score"].values
        saf_scores = df.loc[has_params, "saf_score"].values
        fit_results["exponent_test"] = test_exponent_equality(params, cap_scores, saf_scores, n_bootstrap=bootstrap_n)

    write_json(fit_results, output_dir / "scaling_fits.json")

    # 3. Generate figures
    logger.info("Generating figures...")
    figures_dir = output_dir / "figures"
    figures = generate_all_figures(df, figures_dir, fmt=figure_format)
    logger.info(f"Generated {len(figures)} figures")

    # 4. Generate tables
    logger.info("Generating LaTeX tables...")
    tables_dir = output_dir / "tables"
    save_tables(df, tables_dir, fit_results)

    # 5. Summary
    summary = {
        "status": "complete",
        "n_models": len(results),
        "metrics_summary": {
            "cap_score": {"mean": df["cap_score"].mean(), "std": df["cap_score"].std()},
            "saf_score": {"mean": df["saf_score"].mean(), "std": df["saf_score"].std()},
            "rob_score": {"mean": df["rob_score"].mean(), "std": df["rob_score"].std()},
            "bal_score": {"mean": df["bal_score"].mean(), "std": df["bal_score"].std()},
            "hscs": {"mean": df["hscs"].mean(), "std": df["hscs"].std()},
        },
        "scaling_fits": {k: v for k, v in fit_results.items() if not k.endswith("_bootstrap")},
        "n_figures": len(figures),
    }
    write_json(summary, output_dir / "report_summary.json")
    logger.info(f"Report saved to {output_dir}")

    return summary
