# Research Positioning

## Relation to the research and professional field

This prototype is positioned at the intersection of cloud resource scheduling, machine learning for infrastructure management, and reliable intelligent systems. It aligns with research themes such as adaptive cloud resource scheduling, autoscaling stateful microservices, domain-adapted machine learning systems, and decision intelligence under uncertainty.

The project is deliberately narrower than a broad cloud-management platform. It focuses on one measurable problem: predicting safe replica counts for stateful microservices under workload variability and system-context risk.

## Practical relevance

Modern digital services depend on reliable cloud infrastructure. Demand surges, dependency degradation, cache pressure, and state replication lag can cause service instability even when average CPU or request-rate metrics appear manageable. A lightweight autoscaling method that uses context features can help study how to reduce reliability risk while avoiding unnecessary over-provisioning.

This is relevant to public digital services, enterprise platforms, financial transaction systems, healthcare portals, and other systems where service reliability and efficient resource use matter.

## Technical implementation ability demonstrated

The repository demonstrates the ability to translate a research idea into a complete technical artifact:

- synthetic but structured workload data generation;
- modular preprocessing and feature engineering;
- a transparent baseline method;
- an improved uncertainty-aware learning method;
- evaluation metrics tied to both prediction and operational outcomes;
- reproducible experiment execution;
- visual output for interpreting policy behavior;
- documented assumptions, limitations, and future research directions.

## Real-world impact

The prototype contributes a practical research pattern for studying reliable and efficient cloud operations. By focusing on under-provisioning risk, stateful service behavior, and uncertainty-aware decision rules, the project supports the broader goal of making cloud-hosted digital systems more resilient, cost-aware, and measurable.
