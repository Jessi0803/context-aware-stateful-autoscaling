"""Preprocessing utilities for autoscaling experiments."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "request_rate",
    "dependency_health",
    "noisy_neighbor",
    "cache_hit_rate",
    "write_ratio",
    "current_replicas",
    "replication_lag",
    "lag_request_rate_1",
    "lag_request_rate_3",
    "rolling_request_rate_6",
    "rolling_latency_6",
    "hour_sin",
    "hour_cos",
]


@dataclass(frozen=True)
class PreparedData:
    """Train/test split with feature and target matrices."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporal and context features from the raw synthetic trace."""

    out = df.copy()
    out["lag_request_rate_1"] = out["request_rate"].shift(1).bfill()
    out["lag_request_rate_3"] = out["request_rate"].shift(3).bfill()
    out["rolling_request_rate_6"] = out["request_rate"].rolling(6, min_periods=1).mean()
    out["rolling_latency_6"] = out["latency_ms"].rolling(6, min_periods=1).mean()

    # Treat each 288 time steps as one daily operating cycle.
    phase = 2 * 3.141592653589793 * (out["time_step"] % 288) / 288
    out["hour_sin"] = phase.map(lambda x: __import__("math").sin(x))
    out["hour_cos"] = phase.map(lambda x: __import__("math").cos(x))
    return out


def prepare_data(df: pd.DataFrame, test_size: float = 0.25) -> PreparedData:
    """Prepare a chronological split for model training and evaluation."""

    framed = add_features(df)
    train_frame, test_frame = train_test_split(framed, test_size=test_size, shuffle=False)
    X_train = train_frame[FEATURE_COLUMNS]
    X_test = test_frame[FEATURE_COLUMNS]
    y_train = train_frame["safe_replicas"]
    y_test = test_frame["safe_replicas"]
    return PreparedData(X_train, X_test, y_train, y_test, train_frame, test_frame)
