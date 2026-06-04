# Physical Proxy Final Claim Recommendation

Generated: 2026-05-30

This recommendation uses existing reduced-order Step 5G and gamma-tradeoff result tables only. No MATLAB/Simulink simulations were run.

## Direct Answers

1. Which proxy categories support the effort-RoCoF trade-off?

incremental_transient_proxies: `max_reactive_power_excursion`, `rms_post_disturbance_current_proxy`, `rms_post_disturbance_apparent_power_proxy`; cumulative_energy_proxies: `post_disturbance_effort_energy_proxy`

2. Which proxy categories do not support it?

absolute_magnitude_proxies: `max_current_proxy`, `max_apparent_power_proxy`, `max_post_disturbance_current_proxy`, `max_post_disturbance_apparent_power`; incremental_transient_proxies: `max_active_power_excursion`

3. Is peak current/apparent power a useful effort proxy here?

No for the main claim. Absolute peak current/apparent-power proxies are useful as caveats or appendix diagnostics, not as evidence for the normalized-effort trade-off.

4. Are incremental/RMS/energy proxies more useful?

Yes. Supporting incremental/RMS proxies: `max_reactive_power_excursion`, `rms_post_disturbance_current_proxy`, `rms_post_disturbance_apparent_power_proxy`. Supporting energy proxies: `post_disturbance_effort_energy_proxy`.

5. Does physical-proxy evidence support the normalized effort conclusion?

Partially and proxy-dependently. The support matrix identifies supporting proxies as `rms_post_disturbance_current_proxy`, `rms_post_disturbance_apparent_power_proxy`, `post_disturbance_effort_energy_proxy`, `max_reactive_power_excursion`; non-supporting or caveat proxies are `max_current_proxy`, `max_apparent_power_proxy`, `max_post_disturbance_current_proxy`, `max_post_disturbance_apparent_power`, `max_active_power_excursion`.

6. How should the paper claim be worded?

Safe wording: Within the reduced-order existing-trace analysis, lower normalized J/D effort is associated with worse RoCoF, and this action-effort trade-off has proxy-dependent physical-trace support, strongest for the supporting transient/RMS/energy proxies listed in the support matrix. Absolute current/apparent-power magnitude proxies should be presented as caveats because they do not consistently support the same trade-off.

7. What claims must be avoided?

- Do not claim true hardware current, converter protection, thermal safety, DC-link safety, grid-code compliance, formal safety guarantees, or universal controller superiority.
- Do not say all physical proxies support the trade-off.
- Do not treat `current_proxy` as measured converter current.

8. Is further complexity needed, or can the project move to claim-evidence and figure synthesis?

No further controller/model complexity is needed for the current paper goal. The project can move to claim-evidence and figure synthesis with a proxy-dependent claim boundary.

## Evidence Pointers

- Supporting proxies: `rms_post_disturbance_current_proxy`, `rms_post_disturbance_apparent_power_proxy`, `post_disturbance_effort_energy_proxy`, `max_reactive_power_excursion`.
- Non-supporting/caveat proxies: `max_current_proxy`, `max_apparent_power_proxy`, `max_post_disturbance_current_proxy`, `max_post_disturbance_apparent_power`, `max_active_power_excursion`.
- Selected-action lower-effort gamma rows evaluated: 108.
