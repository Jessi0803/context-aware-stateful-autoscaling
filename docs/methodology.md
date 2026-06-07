# Methodology

## Objective

The prototype studies a single technical problem: autoscaling stateful microservices when workload demand interacts with dependency health, state replication lag, write intensity, cache pressure, and noisy-neighbor effects.

The evaluation asks whether an uncertainty-aware learned policy can reduce under-provisioning and estimated SLA risk compared with a rule-based baseline.

## Data design

The project uses synthetic data to keep the experiment reproducible and safe to run on a laptop. The generator simulates:

- cyclical demand patterns;
- burst events;
- dependency health degradation;
- cache hit-rate changes;
- noisy-neighbor interference;
- write-heavy periods;
- replication lag;
- latency and SLA violation indicators;
- a derived `safe_replicas` target.

The target is intentionally conservative. It represents the number of replicas that would be needed to handle the next-step workload while accounting for state-related risk.

## Baseline policy

The baseline is a threshold autoscaler. It estimates replicas from recent rolling request rate and adds a small buffer when dependency health, noisy-neighbor, or replication-lag indicators suggest elevated risk.

This baseline is useful because many real autoscaling policies are based on transparent thresholds and simple operational rules.

## Improved policy

The improved method uses `GradientBoostingRegressor` from scikit-learn. It learns nonlinear relationships between context features and the required safe replica count. A calibration split is used to estimate positive residuals, and a residual quantile becomes a conformal-style safety buffer.

The improved method is not a large neural model. This is intentional: the goal is a practical, interpretable, reproducible implementation that can run quickly.

## Metrics

The experiment reports:

- `mae_replicas`: mean absolute replica prediction error;
- `rmse_replicas`: root mean squared replica prediction error;
- `under_provision_rate`: share of periods where predicted replicas are below safe replicas;
- `avg_under_provision_gap`: average shortfall in replicas;
- `avg_over_provision_gap`: average excess replicas;
- `estimated_sla_risk`: proxy risk weighted by high-latency periods;
- `mean_predicted_replicas`: cost proxy;
- `mean_scaling_action`: operational churn proxy.

## Reproducibility

The experiment fixes a random seed in `experiments/run_experiment.py`. Running the same command should reproduce the same synthetic data and output files.
