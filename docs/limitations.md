# Limitations and Future Work

## Limitations

1. **Synthetic data**: The workload trace is synthetic and should not be interpreted as a real cloud provider, enterprise, or public-sector system.
2. **Simplified latency model**: The latency equation is a proxy. Real latency is affected by queueing, cold starts, network topology, storage behavior, and application code.
3. **No live control loop**: The prototype evaluates decisions offline rather than deploying an online autoscaler.
4. **No cloud-specific pricing model**: Mean predicted replicas are used as a cost proxy, not as a full economic model.
5. **No multi-region architecture**: The simulation focuses on one service cluster rather than geo-distributed failover.
6. **No security event modeling**: The trace does not include denial-of-service attacks or malicious workload manipulation.

## Future work

- Validate on public workload traces where licensing allows reproducible use.
- Add queueing-based latency simulation and container cold-start delay.
- Extend from one stateful microservice to a dependency graph of services.
- Add constrained optimization for cost, SLA, and scaling-churn trade-offs.
- Compare against additional baselines, including PID-style autoscaling and quantile regression.
- Add online learning to adapt to workload drift.
- Add robustness tests for burst intensity, dependency failures, and missing telemetry.
