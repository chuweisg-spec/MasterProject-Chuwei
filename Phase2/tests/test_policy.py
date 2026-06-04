import csv
from pathlib import Path

import pytest

from experiments.evaluate_policy import (
    dry_run_recommendations,
    evaluate_policy_csv,
    main as evaluate_policy_main,
)
from vsm_sim.policy import (
    RECOMMENDATION_COLUMNS,
    GainScheduledVSMPolicy,
    load_best_params_csv,
)
from vsm_sim.sweep import METRIC_COLUMNS


BEST_FIELDNAMES = [
    "SCR",
    "disturbance_mag",
    "best_J",
    "best_D",
    "best_Xg",
    "score",
]

SUMMARY_FIELDNAMES = [
    "case_id",
    "SCR",
    "Xg",
    "J",
    "D",
    "disturbance_mag",
    *METRIC_COLUMNS,
    "status",
    "error_message",
]


def best_row(
    *,
    scr: str = "2.0",
    disturbance_mag: str = "0.02",
    best_j: str = "0.05",
    best_d: str = "1.0",
    best_xg: str = "0.5",
    score: str = "0.1",
) -> dict:
    return {
        "SCR": scr,
        "disturbance_mag": disturbance_mag,
        "best_J": best_j,
        "best_D": best_d,
        "best_Xg": best_xg,
        "score": score,
    }


def summary_row(
    *,
    case_id: str,
    scr: str = "2.0",
    xg: str = "0.5",
    j: str = "0.10",
    d: str = "2.0",
    disturbance_mag: str = "0.02",
    status: str = "success",
) -> dict:
    row = {
        "case_id": case_id,
        "SCR": scr,
        "Xg": xg,
        "J": j,
        "D": d,
        "disturbance_mag": disturbance_mag,
        "status": status,
        "error_message": "" if status == "success" else "failed",
    }
    for index, column in enumerate(METRIC_COLUMNS, start=1):
        row[column] = str(float(index))
    return row


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_best_csv(path: Path, rows: list[dict]) -> None:
    write_csv(path, BEST_FIELDNAMES, rows)


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    write_csv(path, SUMMARY_FIELDNAMES, rows)


def test_loading_valid_best_params_csv(tmp_path: Path) -> None:
    best_csv = tmp_path / "grid_search_best_params.csv"
    write_best_csv(best_csv, [best_row()])

    rows = load_best_params_csv(best_csv)

    assert len(rows) == 1
    assert rows[0]["SCR"] == 2.0
    assert rows[0]["disturbance_mag"] == 0.02
    assert rows[0]["best_J"] == 0.05
    assert rows[0]["best_D"] == 1.0


def test_missing_best_params_csv_fails_clearly(tmp_path: Path) -> None:
    missing = tmp_path / "missing_best.csv"

    with pytest.raises(FileNotFoundError, match="Best-params CSV does not exist"):
        load_best_params_csv(missing)


def test_exact_match_recommendation(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv, [best_row()])
    policy = GainScheduledVSMPolicy(best_csv)

    recommendation = policy.recommend(SCR=2.0, disturbance_mag=0.02)

    assert recommendation["match_type"] == "exact"
    assert recommendation["J"] == 0.05
    assert recommendation["D"] == 1.0
    assert recommendation["matched_SCR"] == 2.0
    assert recommendation["matched_disturbance_mag"] == 0.02


def test_nearest_neighbour_recommendation(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(
        best_csv,
        [
            best_row(scr="2.0", disturbance_mag="0.02", best_j="0.05", best_d="1.0"),
            best_row(scr="5.0", disturbance_mag="0.10", best_j="0.20", best_d="4.0"),
        ],
    )
    policy = GainScheduledVSMPolicy(best_csv)

    recommendation = policy.recommend(SCR=4.8, disturbance_mag=0.09)

    assert recommendation["match_type"] == "nearest"
    assert recommendation["matched_SCR"] == 5.0
    assert recommendation["matched_disturbance_mag"] == 0.10
    assert recommendation["J"] == 0.20
    assert recommendation["D"] == 4.0


def test_out_of_range_scr_uses_nearest_row(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(
        best_csv,
        [
            best_row(scr="2.0", disturbance_mag="0.02", best_j="0.05"),
            best_row(scr="5.0", disturbance_mag="0.02", best_j="0.10"),
        ],
    )
    policy = GainScheduledVSMPolicy(best_csv)

    recommendation = policy.recommend(SCR=100.0, disturbance_mag=0.02)

    assert recommendation["match_type"] == "nearest"
    assert recommendation["matched_SCR"] == 5.0
    assert recommendation["J"] == 0.10


def test_out_of_range_disturbance_uses_nearest_row(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(
        best_csv,
        [
            best_row(scr="2.0", disturbance_mag="0.02", best_d="1.0"),
            best_row(scr="2.0", disturbance_mag="0.10", best_d="2.0"),
        ],
    )
    policy = GainScheduledVSMPolicy(best_csv)

    recommendation = policy.recommend(SCR=2.0, disturbance_mag=1.0)

    assert recommendation["match_type"] == "nearest"
    assert recommendation["matched_disturbance_mag"] == 0.10
    assert recommendation["D"] == 2.0


def test_invalid_scr_is_rejected(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv, [best_row()])
    policy = GainScheduledVSMPolicy(best_csv)

    with pytest.raises(ValueError, match="SCR must be > 0.0"):
        policy.recommend(SCR=0.0, disturbance_mag=0.02)


def test_invalid_disturbance_mag_is_rejected(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv, [best_row()])
    policy = GainScheduledVSMPolicy(best_csv)

    with pytest.raises(ValueError, match="disturbance_mag must be >= 0.0"):
        policy.recommend(SCR=2.0, disturbance_mag=-0.01)


def test_j_d_safety_clamps_are_applied(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv, [best_row(best_j="0.50", best_d="0.10")])
    policy = GainScheduledVSMPolicy(best_csv)

    recommendation = policy.recommend(SCR=2.0, disturbance_mag=0.02)

    assert recommendation["J"] == 0.20
    assert recommendation["D"] == 0.5
    assert "J clamped from 0.5 to upper bound 0.2" in recommendation["reason"]
    assert "D clamped from 0.1 to lower bound 0.5" in recommendation["reason"]


def test_stable_recommendation_output_schema(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv, [best_row()])
    policy = GainScheduledVSMPolicy(best_csv)

    recommendation = policy.recommend(SCR=2.0, disturbance_mag=0.02)

    assert list(recommendation.keys()) == list(RECOMMENDATION_COLUMNS)


def test_evaluate_policy_helper_works_on_synthetic_summary_csv(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    summary_csv = tmp_path / "summary.csv"
    output_csv = tmp_path / "policy_vs_baseline.csv"
    write_best_csv(best_csv, [best_row(best_j="0.05", best_d="1.0", score="0.25")])
    write_summary_csv(
        summary_csv,
        [
            summary_row(case_id="baseline", j="0.10", d="2.0"),
            summary_row(case_id="policy", j="0.05", d="1.0"),
        ],
    )

    rows = evaluate_policy_csv(
        best_csv=best_csv,
        summary_csv=summary_csv,
        output_csv=output_csv,
        baseline_J=0.10,
        baseline_D=2.0,
    )

    assert len(rows) == 1
    assert rows[0]["status"] == "success"
    assert rows[0]["baseline_J"] == 0.10
    assert rows[0]["policy_J"] == 0.05
    assert rows[0]["policy_score"] == 0.25
    assert rows[0]["baseline_rocof_abs_max"] == "1.0"
    assert rows[0]["policy_rocof_abs_max"] == "1.0"

    with output_csv.open("r", newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 1


def test_dry_run_behavior_does_not_require_summary_or_simulink(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    best_csv = tmp_path / "best.csv"
    missing_summary = tmp_path / "missing_summary.csv"
    write_best_csv(best_csv, [best_row()])

    recommendations = dry_run_recommendations(best_csv)
    exit_code = evaluate_policy_main(
        [
            "--best-csv",
            str(best_csv),
            "--summary-csv",
            str(missing_summary),
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()

    assert len(recommendations) == 1
    assert exit_code == 0
    assert "Dry-run recommendations" in captured.out
