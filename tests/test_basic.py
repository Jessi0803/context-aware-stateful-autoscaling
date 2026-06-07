"""Basic smoke tests for the research prototype."""

from src.baseline import ThresholdAutoscaler
from src.data_generator import TraceConfig, generate_trace
from src.model import UncertaintyAwareAutoscaler
from src.preprocessing import prepare_data


def test_trace_generation_has_expected_columns():
    df = generate_trace(TraceConfig(n_steps=120, seed=7))
    assert {"request_rate", "latency_ms", "safe_replicas"}.issubset(df.columns)
    assert len(df) == 120
    assert df["safe_replicas"].min() >= 2


def test_models_predict_valid_replica_counts():
    df = generate_trace(TraceConfig(n_steps=240, seed=8))
    data = prepare_data(df, test_size=0.25)
    baseline_pred = ThresholdAutoscaler().fit(data.X_train, data.y_train).predict(data.X_test)
    improved_pred = UncertaintyAwareAutoscaler().fit(data.X_train, data.y_train).predict(data.X_test)
    assert len(baseline_pred) == len(data.y_test)
    assert len(improved_pred) == len(data.y_test)
    assert baseline_pred.min() >= 2 and baseline_pred.max() <= 16
    assert improved_pred.min() >= 2 and improved_pred.max() <= 16
