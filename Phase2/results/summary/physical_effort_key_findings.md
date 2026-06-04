# Physical Effort Proxy Key Findings

Generated: 2026-05-29

This Step 5G analysis uses existing reduced-order raw JSON traces only. No MATLAB/Simulink simulations were run.

## A. Data Scope

1. Closed-loop sweep rows evaluated: 192.
2. Raw traces found: 192.
3. Raw traces missing: 0.
4. Selected-action rows mapped: 180.
5. Pareto proxy rows evaluated: 36.

## B. Direct Answers

1. Why this physical effort proxy check was needed: Step 5F showed an effort/RoCoF conflict using normalized J/D grid position, but that is an action-position proxy. Step 5G tests whether the same direction appears in existing P/Q/V traces.
2. Were all raw traces found? Yes: 192/192 resolved.
3. Does high D improve RoCoF? Yes: 48/48 fixed SCR/disturbance/J groups are monotonic nonincreasing in RoCoF as D rises; mean conditional corr(D, RoCoF)=-0.999512.
4. Does high D increase physical effort proxies? Mixed. Peak current and apparent-power proxies are nondecreasing with D in the fixed-J groups, but they do not show positive conditional D correlations; the post-disturbance energy proxy is more D-sensitive but not monotonic in every group: monotonic nondecreasing counts are current=48/48, apparent_power=48/48, energy=12/48; positive conditional-correlation counts are current=0/48, apparent_power=0/48, energy=36/48.
5. Does lower normalized effort correspond to lower physical effort proxies? current corr=-1.27638e-05 (not positive; group positive=0, negative=9); apparent_power corr=-1.27447e-05 (not positive; group positive=0, negative=9); energy corr=0.277337 (positive; group positive=12, negative=0).
6. Does lower physical effort worsen RoCoF? Proxy-dependent; conflict group counts are current=0/12, apparent_power=0/12, energy=12/12.
7. Does the physical effort analysis support the same trade-off as normalized J/D effort? Partially. The paper can keep a trade-off claim, but must say that physical proxy support is proxy-dependent.
8. Which effort proxy is most informative? energy (`post_disturbance_effort_energy_proxy`), because it has 12/12 conflict groups and the strongest normalized-effort alignment among the leading proxies.
9. Does this strengthen the final paper claim? Partially. The paper can keep a trade-off claim, but must say that physical proxy support is proxy-dependent.
10. Is more complexity needed after this, or can the project proceed? Proceed to synthesis only if the claim is worded as proxy-dependent; otherwise first narrow the claim.

## C. Low-Effort Action Check

The lowest normalized-effort action has worse RoCoF than the best-RoCoF action in 12/12 SCR/disturbance groups. It is also the lowest physical-proxy action by: current=0/12, apparent_power=0/12, energy=9/12.

## D. Claim Boundary

The current_proxy is a reduced-order proxy, not hardware current. Apparent-power, current, and energy proxies are not protection limits, current limits, or grid-code limits.
