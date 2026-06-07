"""Improved uncertainty-aware autoscaling model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


class UncertaintyAwareAutoscaler:
    """Predict safe replicas with a learned model and conformal safety buffer.

    The model learns the nonlinear relation between workload context and required
    replicas. A validation residual quantile becomes a simple conformal buffer,
    helping the policy reduce under-provisioning risk without using heavy deep
    learning frameworks.
    """

    def __init__(
        self,
        min_replicas: int = 2,
        max_replicas: int = 16,
        calibration_fraction: float = 0.2,
        residual_quantile: float = 0.80,
        random_state: int = 42,
    ):
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.calibration_fraction = calibration_fraction
        self.residual_quantile = residual_quantile
        self.random_state = random_state
        self.model = GradientBoostingRegressor(
            n_estimators=140,
            max_depth=3,
            learning_rate=0.045,
            subsample=0.9,
            random_state=random_state,
        )
        self.buffer_: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "UncertaintyAwareAutoscaler":
        split = max(10, int(len(X) * (1 - self.calibration_fraction)))
        X_fit, X_cal = X.iloc[:split], X.iloc[split:]
        y_fit, y_cal = y.iloc[:split], y.iloc[split:]

        self.model.fit(X_fit, y_fit)
        if len(X_cal) > 0:
            pred_cal = self.model.predict(X_cal)
            positive_residuals = np.maximum(y_cal.to_numpy() - pred_cal, 0)
            self.buffer_ = float(np.quantile(positive_residuals, self.residual_quantile))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict(X)
        # Extra guardrail for stateful services under replication lag.
        state_guard = np.where((X["replication_lag"].to_numpy() > 12) & (X["write_ratio"].to_numpy() > 0.42), 1, 0)
        replicas = np.ceil(raw + self.buffer_ + state_guard)
        return np.clip(replicas, self.min_replicas, self.max_replicas).astype(int)
