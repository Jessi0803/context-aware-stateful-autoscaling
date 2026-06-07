# Context-Aware Stateful Autoscaling

## Project overview

This repository is a focused research prototype for **context-aware autoscaling of stateful cloud microservices under variable load and dependency uncertainty**. It creates a reproducible synthetic trace, compares a transparent threshold-based autoscaling baseline with an improved uncertainty-aware learning policy, and evaluates whether the improved method can reduce under-provisioning risk while controlling infrastructure cost.

The project is intentionally laptop-scale. It uses Python, pandas, numpy, scikit-learn, and matplotlib. No heavy deep learning framework is required.

## Research problem

Cloud services that support public-sector platforms, payment systems, healthcare portals, emergency communications, and other critical digital services must stay reliable under sudden workload bursts. Stateful microservices are difficult to autoscale because more replicas can increase capacity, but state replication lag, dependency degradation, write intensity, cache pressure, and noisy-neighbor effects can still create service-level risk.

The research question is:

> Can a lightweight uncertainty-aware model improve autoscaling decisions for stateful microservices compared with a rule-based threshold policy, using only interpretable workload and system-context features?

## Why the topic matters

Reliable cloud infrastructure is important for U.S. digital services, enterprise systems, and public-interest computing. A narrowly scoped autoscaling method can help study how data-driven scheduling policies reduce service degradation during demand surges without relying on expensive over-provisioning.

This repository does not claim production readiness. It provides a reproducible research implementation for testing a specific technical idea.

## Repository structure

```text
context-aware-stateful-autoscaling/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    conftest.py
    test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the reproducible experiment from the repository root:

```bash
python experiments/run_experiment.py
```

The script will create:

```text
data/synthetic_trace.csv
results/metrics.csv
results/predictions.csv
results/replica_comparison.png
results/metric_comparison.png
```

Run tests:

```bash
pytest
```

## Methodology summary

The experiment has four stages:

1. **Synthetic trace generation**: Generate workload and service-state signals, including request rate, dependency health, cache hit rate, write ratio, noisy-neighbor effects, replication lag, latency, and safe replica target.
2. **Baseline method**: Apply a threshold-based autoscaler using rolling request rate plus a small risk buffer.
3. **Improved method**: Train a gradient boosting regressor to estimate safe replicas and add a conformal residual buffer to reduce under-provisioning.
4. **Evaluation**: Compare the baseline and improved methods using replica error, under-provisioning rate, estimated SLA risk, over-provisioning gap, average predicted replicas, and scaling action frequency.

## Example output

A typical run prints a table similar to:

```text
Experiment complete. Key metrics:
metric                         baseline  improved  delta_improved_minus_baseline
mae_replicas                     ...       ...       ...
under_provision_rate             ...       ...       ...
estimated_sla_risk               ...       ...       ...
mean_predicted_replicas          ...       ...       ...
```

Exact numbers may vary only if the random seed or configuration is changed.

## Limitations

This is a research prototype using synthetic data. It does not model every aspect of a production cloud platform, such as container cold starts, multi-region routing, queueing dynamics, security events, or real cloud pricing. The improved method is designed for interpretability and reproducibility rather than maximum predictive performance.

## Future work

Future extensions may include public workload traces, multi-service dependency graphs, queueing-based latency simulation, constrained optimization, online learning, and stress tests for adversarial burst patterns.

## Disclaimer

This repository is a research prototype. It is not a production autoscaling service, legal advice, policy advice, or a claim of deployment in any real organization.
