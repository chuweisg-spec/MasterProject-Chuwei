# Surrogate Evidence Audit

Generated: 2026-06-02

## Surrogate Models Used

- Primary evidence: `random_forest__base_features`.
- Secondary checks: `knn__base_features`, `extra_trees__base_features`, and other configured models as appendix evidence.

## Validation Protocols

Grouped validation matters because random splits can leak operating-condition structure across train/test rows. Leave-one-scenario, leave-one-SCR, and leave-one-disturbance protocols are more relevant stress tests than random split for schedule robustness.

## RMSE And Ranking Caution

Raw RMSE is scale-dependent; normalized RMSE and action-ranking quality are more interpretable for comparing metrics and selectors.

## What Is Valid

- It is valid to say the robustness evidence is not only KNN when Random Forest and Extra Trees preserve the same relationship structure.
- It is valid to use tree-based models as bounded offline surrogate checks.

## What Is Not Valid

- It is not valid to call KNN, Random Forest, Extra Trees, or Gradient Boosting surrogate scheduling advanced AI control.
- It is not valid to claim online adaptive control or hardware-safe deployment.

## Main Text Versus Appendix

- Main text: primary Random Forest base-feature rows; preserved-rate=1.
- Appendix: KNN, Extra Trees, alternative feature sets, and weaker validation protocols.
