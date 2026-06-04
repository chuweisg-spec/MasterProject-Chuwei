# Result Boundaries

Generated: 2026-06-02

## What Can Be Claimed

- Gamma-sensitive offline selection changes selected J/D actions in the tested reduced-order candidate grid.
- Increasing gamma is associated with lower selected D/lower normalized effort and worse RoCoF/performance diagnostics.
- RMS and energy-type physical proxies support a proxy-dependent effort/performance trade-off.
- Offline surrogate scheduling provides bounded robustness evidence when trends match lookup scheduling.

## What Cannot Be Claimed

- Hardware current, DC-link, thermal, protection, or grid-code safety.
- Formal safety guarantees.
- Fully online safety-aware controller validation.
- Advanced AI, RL, neural, MPC, PINN, GNN, or deployment-ready control.
- Universal superiority of adaptive/data-driven scheduling.

## Formula-Driven Results

- Gamma enters the Step 5C selector definitions by construction.
- Threshold/knee labels in Step 6A are diagnostic rules, not physical laws.

## Data-Observed Results

- Action transitions, slopes, monotonicity classes, regime sensitivity, and surrogate consistency are observed from existing result tables.

## Proxy-Dependent Results

- RMS current proxy, RMS apparent-power proxy, and post-disturbance energy proxy support the main effort trade-off.
- Peak current and peak apparent-power magnitude proxies do not support the main trade-off and should remain caveats.

## Surrogate Robustness Only

- Surrogate rows test whether learned offline selection preserves the lookup relationship structure.
- Final evaluation reuses existing true sweep metrics; it does not validate online surrogate control.

## Limitations

- Reduced-order simulation model.
- Finite J/D candidate set.
- Existing traces only; no new simulations in Step 6A.
- Mechanism diagnostics are not causal proof.
