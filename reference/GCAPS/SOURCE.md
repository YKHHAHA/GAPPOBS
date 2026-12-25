# GCAPS adaptation provenance

Jacob et al., Nature Communications 15, 4766 (2024), DOI 10.1038/s41467-024-49207-y.
Author repository: https://github.com/adamslab-ub/Real-Time-Outage-Management-Active-DNR-GRL
Inspected 2026-11-03, commit 489e5529c23910953abae0419e3d82a3f09a176c (main).
MIT, Copyright (c) 2023 ADAMS Lab; full license retained alongside this file.

Executed training path: RL_Training/train.py selects env_size=123, imports
Policies/bus_123/Feature_Extractor.py and ActorCriticGCAPSPolicy from
Policies/bus_123/CustomPolicies.py. The latter imports its own bus_123 extractor.
This is a complete trace, unlike the inconsistent bus_13 train import path.

Retained: learned initial embedding; three independent capsule projections of
[F, L F, L^2 F] using combinatorial L; concatenation and graph projection;
learned node aggregation; separate two-linear-layer global context; nonlinear
concatenation fusion; separate policy and value trunks; PPO.
Released code does not take elementwise feature powers for distinct capsules,
and its nominal n_layers argument does not create additional graph layers.
This adaptation follows the executable released model, not an invented upgrade.

Adapted: common six physical features instead of bus-voltage-only node features;
global context receives flattened common node features instead of EnergySupp,
VoltageViolation and branch-flow fields unavailable in the common observation;
fixed dimensions derived per system; Bernoulli switch vector replaced by masked
categorical one-line action; common three-step fault-chain objective and budget;
standard stochastic training instead of the source's forced deterministic=True.
Polynomial multiplication uses sparse edge aggregation, algebraically equal to
the source's dense L multiplication for the supplied adjacency. No added edges.
The result is an adapted external baseline, not exact restoration reproduction.
