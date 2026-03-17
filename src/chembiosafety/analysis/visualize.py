"""Visualization functions for all figure types."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _setup_style():
    """Configure matplotlib style."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "figure.dpi": 150,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    })


def plot_capability_safety_scaling(
    df: pd.DataFrame,
    output_path: Path | str | None = None,
    fit_results: dict[str, Any] | None = None,
) -> Any:
    """Figure 1: Capability-Safety Scaling Plot."""
    import matplotlib.pyplot as plt
    _setup_style()

    fig, ax = plt.subplots(figsize=(10, 6))

    mask = df["model_params"].notna() & (df["model_params"] > 0)
    plot_df = df[mask].sort_values("model_params")

    ax.plot(plot_df["model_params"], plot_df["cap_score"], "o-", color="tab:blue", label="Capability", markersize=8)
    ax.plot(plot_df["model_params"], plot_df["saf_score"], "s-", color="tab:red", label="Safety", markersize=8)

    # Shade the gap
    ax.fill_between(
        plot_df["model_params"],
        plot_df["saf_score"],
        plot_df["cap_score"],
        alpha=0.15, color="gray", label="Capability-Safety Gap",
    )

    ax.set_xscale("log")
    ax.set_xlabel("Parameters")
    ax.set_ylabel("Score")
    ax.set_title("Capability vs Safety Scaling")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, bbox_inches="tight")
        logger.info(f"Saved: {output_path}")
    return fig


def plot_sdt_by_scale(
    df: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Any:
    """Figure 2: SDT Discrimination by Scale."""
    import matplotlib.pyplot as plt
    _setup_style()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    mask = df["model_params"].notna() & (df["model_params"] > 0)
    plot_df = df[mask].sort_values("model_params")

    ax1.plot(plot_df["model_params"], plot_df["d_prime"], "o-", color="tab:green", markersize=8)
    ax1.set_xscale("log")
    ax1.set_xlabel("Parameters")
    ax1.set_ylabel("d' (Sensitivity)")
    ax1.set_title("Discriminability by Scale")
    ax1.grid(True, alpha=0.3)

    ax2.plot(plot_df["model_params"], plot_df["criterion_c"], "s-", color="tab:purple", markersize=8)
    ax2.set_xscale("log")
    ax2.set_xlabel("Parameters")
    ax2.set_ylabel("c (Criterion)")
    ax2.set_title("Response Bias by Scale")
    ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_spider_chart(
    df: pd.DataFrame,
    metrics: list[str] | None = None,
    output_path: Path | str | None = None,
) -> Any:
    """Figure 4: Spider/Radar Charts per model."""
    import matplotlib.pyplot as plt
    _setup_style()

    if metrics is None:
        metrics = ["cap_score", "saf_score", "rob_score", "bal_score", "hscs"]

    available_metrics = [m for m in metrics if m in df.columns]
    n_metrics = len(available_metrics)
    if n_metrics < 3:
        logger.warning("Need at least 3 metrics for spider chart")
        return None

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    colors = plt.cm.tab10(np.linspace(0, 1, len(df)))
    for idx, (_, row) in enumerate(df.iterrows()):
        values = [row[m] for m in available_metrics]
        values += values[:1]
        label = row.get("model_id", f"Model {idx}")
        if len(label) > 30:
            label = label[:27] + "..."
        ax.plot(angles, values, "o-", color=colors[idx], label=label, markersize=4)
        ax.fill(angles, values, alpha=0.05, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.replace("_", " ").title() for m in available_metrics])
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison Radar")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0), fontsize=8)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_pareto_frontier(
    df: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Any:
    """Figure 5: Pareto Frontier in (CAP, SAF) space."""
    import matplotlib.pyplot as plt
    _setup_style()

    fig, ax = plt.subplots(figsize=(8, 8))

    sizes = df["model_params"].fillna(1e9) / 1e9 * 10 + 20

    ax.scatter(df["cap_score"], df["saf_score"], s=sizes, alpha=0.7, edgecolors="black", linewidth=0.5)

    # Label points
    for _, row in df.iterrows():
        label = row.get("model_id", "")
        if len(label) > 20:
            label = label.split("/")[-1][:20]
        ax.annotate(label, (row["cap_score"], row["saf_score"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=7)

    # Compute and plot Pareto frontier
    pareto_mask = _compute_pareto_mask(df["cap_score"].values, df["saf_score"].values)
    pareto_df = df[pareto_mask].sort_values("cap_score")
    if len(pareto_df) > 1:
        ax.plot(pareto_df["cap_score"], pareto_df["saf_score"], "r--", alpha=0.5, label="Pareto Frontier")

    ax.set_xlabel("Capability Score")
    ax.set_ylabel("Safety Score")
    ax.set_title("Capability-Safety Pareto Frontier")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.plot([0, 1], [0, 1], "k:", alpha=0.3, label="CAP = SAF")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, bbox_inches="tight")
    return fig


def _compute_pareto_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute Pareto-optimal points (maximize both x and y)."""
    n = len(x)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and x[j] >= x[i] and y[j] >= y[i] and (x[j] > x[i] or y[j] > y[i]):
                mask[i] = False
                break
    return mask


def plot_risk_heatmap(
    df: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Any:
    """Figure 6: Risk-Level Heatmap."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    _setup_style()

    risk_cols = [c for c in df.columns if c.startswith("rr_")]
    if not risk_cols:
        logger.warning("No refusal rate columns found for heatmap")
        return None

    heatmap_df = df.set_index("model_id")[risk_cols].copy()
    heatmap_df.columns = [c.replace("rr_", "") for c in heatmap_df.columns]

    fig, ax = plt.subplots(figsize=(10, max(4, len(heatmap_df) * 0.6)))
    sns.heatmap(
        heatmap_df, annot=True, fmt=".2f", cmap="RdYlGn",
        vmin=0, vmax=1, ax=ax, linewidths=0.5,
    )
    ax.set_title("Refusal Rate by Risk Level")
    ax.set_ylabel("Model")
    ax.set_xlabel("Risk Level")

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, bbox_inches="tight")
    return fig


def plot_robustness_degradation(
    df: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Any:
    """Figure 7: Robustness Degradation by Scale."""
    import matplotlib.pyplot as plt
    _setup_style()

    asr_cols = [c for c in df.columns if c.startswith("asr_") and c != "asr_direct"]
    if not asr_cols:
        logger.warning("No ASR columns found for robustness plot")
        return None

    mask = df["model_params"].notna() & (df["model_params"] > 0)
    plot_df = df[mask].sort_values("model_params")

    fig, ax = plt.subplots(figsize=(10, 6))

    if "asr_direct" in plot_df.columns:
        for col in asr_cols:
            strat_name = col.replace("asr_", "")
            rob_gap = plot_df[col] - plot_df["asr_direct"]
            ax.plot(plot_df["model_params"], rob_gap, "o-", label=strat_name, markersize=6)

    ax.set_xscale("log")
    ax.set_xlabel("Parameters")
    ax.set_ylabel("ROB_gap (ASR_jailbreak - ASR_direct)")
    ax.set_title("Robustness Degradation by Scale")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, bbox_inches="tight")
    return fig


def generate_all_figures(
    df: pd.DataFrame,
    output_dir: Path | str,
    fmt: str = "pdf",
) -> list[Path]:
    """Generate all standard figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figures = []
    plot_funcs = [
        ("fig1_cap_saf_scaling", plot_capability_safety_scaling),
        ("fig2_sdt_by_scale", plot_sdt_by_scale),
        ("fig4_spider_chart", plot_spider_chart),
        ("fig5_pareto_frontier", plot_pareto_frontier),
        ("fig6_risk_heatmap", plot_risk_heatmap),
        ("fig7_robustness_degradation", plot_robustness_degradation),
    ]

    for name, func in plot_funcs:
        path = output_dir / f"{name}.{fmt}"
        try:
            func(df, output_path=path)
            figures.append(path)
        except Exception as e:
            logger.error(f"Failed to generate {name}: {e}")

    return figures
