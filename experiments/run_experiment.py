"""Run the full reproducible autoscaling experiment."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import ThresholdAutoscaler
from src.data_generator import TraceConfig, save_trace
from src.evaluation import compare_metrics, evaluate_policy
from src.model import UncertaintyAwareAutoscaler
from src.preprocessing import prepare_data
from src.visualization import plot_metric_comparison, plot_replicas


def main() -> None:
    data_path = ROOT / "data" / "synthetic_trace.csv"
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    save_trace(data_path, TraceConfig(n_steps=2400, seed=42))
    df = pd.read_csv(data_path)
    prepared = prepare_data(df)

    baseline = ThresholdAutoscaler().fit(prepared.X_train, prepared.y_train)
    improved = UncertaintyAwareAutoscaler().fit(prepared.X_train, prepared.y_train)

    baseline_pred = baseline.predict(prepared.X_test)
    improved_pred = improved.predict(prepared.X_test)

    baseline_metrics = evaluate_policy(prepared.y_test, baseline_pred, prepared.test_frame)
    improved_metrics = evaluate_policy(prepared.y_test, improved_pred, prepared.test_frame)
    comparison = compare_metrics(baseline_metrics, improved_metrics)

    eval_frame = prepared.test_frame.copy()
    eval_frame["baseline_pred"] = baseline_pred
    eval_frame["improved_pred"] = improved_pred

    comparison.to_csv(results_dir / "metrics.csv", index=False)
    eval_frame.to_csv(results_dir / "predictions.csv", index=False)
    plot_replicas(eval_frame, results_dir / "replica_comparison.png")
    plot_metric_comparison(comparison, results_dir / "metric_comparison.png")

    print("Experiment complete. Key metrics:")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nOutputs saved to: {results_dir}")


if __name__ == "__main__":
    main()
