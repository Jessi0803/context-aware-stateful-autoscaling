"""Baseline rule-based autoscaling policy."""

from __future__ import annotations

import numpy as np
import pandas as pd


class ThresholdAutoscaler:
    """A transparent utilization-threshold autoscaling baseline.

    The baseline represents a common operational heuristic: estimate replicas from
    recent request rate and add one extra replica when dependency or state signals
    suggest elevated risk.
    """

    def __init__(self, min_replicas: int = 2, max_replicas: int = 16, target_rps_per_replica: float = 105.0):
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.target_rps_per_replica = target_rps_per_replica

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "ThresholdAutoscaler":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        base = np.ceil(X["rolling_request_rate_6"].to_numpy() / self.target_rps_per_replica)
        risk_buffer = (
            (X["dependency_health"].to_numpy() < 0.82).astype(int)
            + (X["replication_lag"].to_numpy() > 9.0).astype(int)
            + (X["noisy_neighbor"].to_numpy() == 1).astype(int)
        )
        replicas = base + np.minimum(risk_buffer, 2)
        return np.clip(replicas, self.min_replicas, self.max_replicas).astype(int)
