"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_replicas(frame: pd.DataFrame, output_path: str | Path, window: int = 240) -> Path:
    """Plot true and predicted replica decisions for an evaluation window."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    view = frame.head(window)

    plt.figure(figsize=(10, 5))
    plt.plot(view["time_step"], view["safe_replicas"], label="Required safe replicas")
    plt.plot(view["time_step"], view["baseline_pred"], label="Baseline policy", alpha=0.8)
    plt.plot(view["time_step"], view["improved_pred"], label="Improved policy", alpha=0.8)
    plt.xlabel("Time step")
    plt.ylabel("Replicas")
    plt.title("Autoscaling policy comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def plot_metric_comparison(metrics: pd.DataFrame, output_path: str | Path) -> Path:
    """Plot normalized key metrics for baseline and improved policies."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    key_metrics = metrics[metrics["metric"].isin(["mae_replicas", "under_provision_rate", "estimated_sla_risk", "mean_predicted_replicas"])]
    normalized = key_metrics.copy()
    for col in ["baseline", "improved"]:
        normalized[col] = normalized[col] / normalized[["baseline", "improved"]].max(axis=1).replace(0, 1)

    ax = normalized.set_index("metric")[["baseline", "improved"]].plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Normalized value")
    ax.set_title("Normalized policy metrics")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path
