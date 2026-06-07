"""Synthetic trace generator for stateful microservice autoscaling research.

The generator creates a reproducible, laptop-scale workload trace with variables
that commonly affect service reliability: request demand, traffic bursts,
stateful replication lag, cache pressure, noisy-neighbor effects, and dependency
health. The data are synthetic and do not represent any real organization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TraceConfig:
    """Configuration for generating a synthetic microservice trace."""

    n_steps: int = 2400
    seed: int = 42
    min_replicas: int = 2
    max_replicas: int = 16


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_trace(config: TraceConfig = TraceConfig()) -> pd.DataFrame:
    """Generate a synthetic time-series trace.

    Parameters
    ----------
    config:
        Controls time horizon and random seed.

    Returns
    -------
    pandas.DataFrame
        One row per time step with workload, platform state, current replicas,
        and target outcomes used by the experiment.
    """

    rng = np.random.default_rng(config.seed)
    t = np.arange(config.n_steps)

    # Multi-scale demand: daily cycle, short burst cycle, and random incidents.
    daily = 0.55 + 0.45 * np.sin(2 * np.pi * t / 288 - 0.7)
    short_cycle = 0.18 * np.sin(2 * np.pi * t / 48 + 0.2)
    baseline_load = 180 + 210 * daily + 45 * short_cycle

    bursts = np.zeros(config.n_steps)
    candidate_centers = np.arange(max(10, config.n_steps // 12), max(11, config.n_steps - max(10, config.n_steps // 12)))
    n_bursts = min(9, max(1, len(candidate_centers) // 20))
    for center in rng.choice(candidate_centers, size=n_bursts, replace=False):
        width = rng.integers(5, 26)
        intensity = rng.uniform(120, 360)
        bursts += intensity * np.exp(-((t - center) ** 2) / (2 * width**2))

    request_rate = np.maximum(25, baseline_load + bursts + rng.normal(0, 28, config.n_steps))

    dependency_health = np.clip(
        0.90 + 0.07 * np.sin(2 * np.pi * t / 360 + 1.1) + rng.normal(0, 0.035, config.n_steps),
        0.55,
        1.0,
    )
    noisy_neighbor = rng.binomial(1, _sigmoid((request_rate - 450) / 85))
    cache_hit_rate = np.clip(0.88 - 0.00045 * request_rate + rng.normal(0, 0.035, config.n_steps), 0.45, 0.98)

    # A conservative simulated operator chooses current replicas with lag.
    smoothed = pd.Series(request_rate).rolling(12, min_periods=1).mean().to_numpy()
    current_replicas = np.clip(np.ceil(smoothed / 105).astype(int), config.min_replicas, config.max_replicas)
    current_replicas = np.maximum(current_replicas, config.min_replicas)

    capacity = current_replicas * 115 * dependency_health
    utilization = np.clip(request_rate / np.maximum(capacity, 1), 0, 2.5)

    replication_lag = np.maximum(
        0,
        15 * (utilization - 0.72) + 0.025 * request_rate * noisy_neighbor + rng.normal(2, 3, config.n_steps),
    )
    write_ratio = np.clip(0.28 + 0.18 * np.sin(2 * np.pi * t / 96) + rng.normal(0, 0.05, config.n_steps), 0.05, 0.75)

    latency_ms = (
        42
        + 155 * np.maximum(utilization - 0.55, 0) ** 2
        + 1.7 * replication_lag
        + 55 * (1 - dependency_health)
        + 28 * noisy_neighbor
        + 38 * (1 - cache_hit_rate)
        + rng.normal(0, 7, config.n_steps)
    )
    latency_ms = np.maximum(latency_ms, 25)

    # Required replicas for the next period, balancing capacity and state lag.
    future_rate = np.roll(request_rate, -1)
    future_rate[-1] = request_rate[-1]
    required_by_capacity = np.ceil(future_rate / (92 * np.maximum(dependency_health, 0.5)))
    required_by_state = np.ceil((replication_lag * write_ratio) / 10)
    safe_replicas = np.clip(
        np.maximum(required_by_capacity, config.min_replicas + required_by_state).astype(int),
        config.min_replicas,
        config.max_replicas,
    )

    df = pd.DataFrame(
        {
            "time_step": t,
            "request_rate": request_rate.round(3),
            "dependency_health": dependency_health.round(4),
            "noisy_neighbor": noisy_neighbor.astype(int),
            "cache_hit_rate": cache_hit_rate.round(4),
            "write_ratio": write_ratio.round(4),
            "current_replicas": current_replicas.astype(int),
            "replication_lag": replication_lag.round(3),
            "latency_ms": latency_ms.round(3),
            "sla_violation": (latency_ms > 180).astype(int),
            "safe_replicas": safe_replicas.astype(int),
        }
    )
    return df


def save_trace(path: str | Path, config: TraceConfig = TraceConfig()) -> Path:
    """Generate and save a trace CSV."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_trace(config).to_csv(path, index=False)
    return path


if __name__ == "__main__":
    save_trace(Path("data/synthetic_trace.csv"))
