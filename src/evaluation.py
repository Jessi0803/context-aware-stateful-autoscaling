"""Evaluation metrics for autoscaling policies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_policy(y_true: pd.Series, y_pred: np.ndarray, frame: pd.DataFrame) -> dict[str, float]:
    """Evaluate prediction accuracy and operational autoscaling quality."""

    y_true_arr = y_true.to_numpy()
    under = np.maximum(y_true_arr - y_pred, 0)
    over = np.maximum(y_pred - y_true_arr, 0)

    # Operational proxy: predicted capacity below safe replicas creates SLA risk;
    # excess replicas create cost. Scaling changes represent operational churn.
    scaling_actions = np.abs(np.diff(y_pred, prepend=y_pred[0]))
    high_latency_weight = 1 + (frame["latency_ms"].to_numpy() > 180).astype(float)

    return {
        "mae_replicas": float(mean_absolute_error(y_true_arr, y_pred)),
        "rmse_replicas": float(mean_squared_error(y_true_arr, y_pred) ** 0.5),
        "under_provision_rate": float(np.mean(y_pred < y_true_arr)),
        "avg_under_provision_gap": float(np.mean(under)),
        "avg_over_provision_gap": float(np.mean(over)),
        "estimated_sla_risk": float(np.mean((under > 0) * high_latency_weight)),
        "mean_predicted_replicas": float(np.mean(y_pred)),
        "mean_scaling_action": float(np.mean(scaling_actions)),
    }


def compare_metrics(baseline_metrics: dict[str, float], improved_metrics: dict[str, float]) -> pd.DataFrame:
    """Return a compact comparison table."""

    rows = []
    for key in baseline_metrics:
        b = baseline_metrics[key]
        m = improved_metrics[key]
        rows.append({"metric": key, "baseline": b, "improved": m, "delta_improved_minus_baseline": m - b})
    return pd.DataFrame(rows)
