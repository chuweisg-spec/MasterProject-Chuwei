import csv
from pathlib import Path

import pytest

from vsm_sim.ai_policy import (
    AI_POLICY_EVAL_COLUMNS,
    AI_RECOMMENDATION_COLUMNS,
    AIScoreSurrogatePolicy,
    KNNScoreSurrogateModel,
    evaluate_ai_policy_csv,
    evaluate_ai_policy_rows,
    load_scored_training_data,
    train_ai_score_surrogate,
    write_ai_policy_eval_csv,
)
from vsm_sim.policy import GainScheduledVSMPolicy


SCORED_FIELDNAMES = [
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    "score",
    "status",
]

BEST_FIELDNAMES = [
    "SCR",
    "disturbance_mag",
    "best_J",
    "best_D",
    "best_Xg",
    "score",
]


def scored_row(
    *,
    scr: str = "2.0",
    disturbance_mag: str = "0.05",
    j: str = "0.10",
    d: str = "2.0",
    score: str = "0.50",
    status: str = "success",
) -> dict:
    return {
        "SCR": scr,
        "disturbance_mag": disturbance_mag,
        "J": j,
        "D": d,
        "score": score,
        "status": status,
    }


def best_row(
    *,
    scr: str = "2.0",
    disturbance_mag: str = "0.05",
    best_j: str = "0.20",
    best_d: str = "1.0",
    best_xg: str = "0.5",
    score: str = "0.20",
) -> dict:
    return {
        "SCR": scr,
        "disturbance_mag": disturbance_mag,
        "best_J": best_j,
        "best_D": best_d,
        "best_Xg": best_xg,
        "score": score,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_scored_csv(path: Path, rows: list[dict]) -> None:
    write_csv(path, SCORED_FIELDNAMES, rows)


def write_best_csv(path: Path, rows: list[dict]) -> None:
    write_csv(path, BEST_FIELDNAMES, rows)


def small_scored_rows() -> list[dict]:
    return [
        scored_row(j="0.10", d="1.0", score="0.35"),
        scored_row(j="0.10", d="2.0", score="0.50"),
        scored_row(j="0.20", d="1.0", score="0.20"),
        scored_row(j="0.20", d="2.0", score="0.40"),
        scored_row(
            scr="3.0",
            disturbance_mag="0.10",
            j="0.10",
            d="1.0",
            score="0.60",
        ),
        scored_row(
            scr="3.0",
            disturbance_mag="0.10",
            j="0.10",
            d="2.0",
            score="0.70",
        ),
        scored_row(
            scr="3.0",
            disturbance_mag="0.10",
            j="0.20",
            d="1.0",
            score="0.30",
        ),
        scored_row(
            scr="3.0",
            disturbance_mag="0.10",
            j="0.20",
            d="2.0",
            score="0.80",
        ),
    ]


def test_load_scored_csv_fixture_filters_failed_rows(tmp_path: Path) -> None:
    scored_csv = tmp_path / "scored.csv"
    write_scored_csv(
        scored_csv,
        [
            scored_row(j="0.10", d="1.0", score="0.30"),
            scored_row(j="9.99", d="9.0", score="", status="failed"),
        ],
    )

    training_data = load_scored_training_data(scored_csv)

    assert len(training_data.rows) == 1
    assert training_data.candidate_J_values == [0.10]
    assert training_data.candidate_D_values == [1.0]


def test_missing_required_columns_fail_clearly(tmp_path: Path) -> None:
    scored_csv = tmp_path / "missing.csv"
    write_csv(scored_csv, ["SCR", "J", "D", "score"], [{"SCR": "2", "J": "0.1", "D": "2", "score": "0.3"}])

    with pytest.raises(ValueError, match="missing required columns: disturbance_mag"):
        load_scored_training_data(scored_csv)


def test_non_finite_features_or_target_fail_clearly(tmp_path: Path) -> None:
    scored_csv = tmp_path / "bad.csv"
    write_scored_csv(scored_csv, [scored_row(j="nan")])

    with pytest.raises(ValueError, match="row 2 column J must be finite"):
        load_scored_training_data(scored_csv)

    target_csv = tmp_path / "bad_target.csv"
    write_scored_csv(target_csv, [scored_row(score="inf")])
    with pytest.raises(ValueError, match="row 2 column score must be finite"):
        load_scored_training_data(target_csv)


def test_model_training_is_deterministic(tmp_path: Path) -> None:
    scored_csv = tmp_path / "scored.csv"
    model_json_1 = tmp_path / "model1.json"
    model_json_2 = tmp_path / "model2.json"
    write_scored_csv(scored_csv, small_scored_rows())

    model_1 = train_ai_score_surrogate(input_csv=scored_csv, model_json=model_json_1, k=1)
    model_2 = train_ai_score_surrogate(input_csv=scored_csv, model_json=model_json_2, k=1)

    assert model_1.to_dict() == model_2.to_dict()


def test_model_save_load_roundtrip_works(tmp_path: Path) -> None:
    scored_csv = tmp_path / "scored.csv"
    model_json = tmp_path / "model.json"
    write_scored_csv(scored_csv, small_scored_rows())

    model = train_ai_score_surrogate(input_csv=scored_csv, model_json=model_json, k=1)
    loaded = KNNScoreSurrogateModel.load_json(model_json)

    assert loaded.to_dict() == model.to_dict()


def test_knn_prediction_returns_finite_score(tmp_path: Path) -> None:
    scored_csv = tmp_path / "scored.csv"
    model_json = tmp_path / "model.json"
    write_scored_csv(scored_csv, small_scored_rows())
    model = train_ai_score_surrogate(input_csv=scored_csv, model_json=model_json, k=3)

    prediction = model.predict(SCR=2.0, disturbance_mag=0.05, J=0.10, D=2.0)

    assert prediction == pytest.approx(prediction)
    assert prediction >= 0.0


def test_ai_policy_returns_stable_schema(tmp_path: Path) -> None:
    scored_csv = tmp_path / "scored.csv"
    model_json = tmp_path / "model.json"
    write_scored_csv(scored_csv, small_scored_rows())
    train_ai_score_surrogate(input_csv=scored_csv, model_json=model_json, k=1)

    recommendation = AIScoreSurrogatePolicy(model_json).recommend(
        SCR=2.0,
        disturbance_mag=0.05,
    )

    assert list(recommendation.keys()) == list(AI_RECOMMENDATION_COLUMNS)


def test_ai_policy_selects_lowest_predicted_score_among_candidates(tmp_path: Path) -> None:
    scored_csv = tmp_path / "scored.csv"
    model_json = tmp_path / "model.json"
    write_scored_csv(scored_csv, small_scored_rows())
    train_ai_score_surrogate(input_csv=scored_csv, model_json=model_json, k=1)

    recommendation = AIScoreSurrogatePolicy(model_json).recommend(
        SCR=2.0,
        disturbance_mag=0.05,
    )

    assert recommendation["J"] == 0.20
    assert recommendation["D"] == 1.0
    assert recommendation["predicted_score"] == pytest.approx(0.20)


def test_evaluation_compares_baseline_gain_scheduled_ai_and_oracle(tmp_path: Path) -> None:
    scored_csv = tmp_path / "scored.csv"
    best_csv = tmp_path / "best.csv"
    model_json = tmp_path / "model.json"
    output_csv = tmp_path / "ai_policy_eval.csv"
    write_scored_csv(scored_csv, small_scored_rows())
    write_best_csv(
        best_csv,
        [
            best_row(),
            best_row(
                scr="3.0",
                disturbance_mag="0.10",
                best_j="0.20",
                best_d="1.0",
                best_xg="0.3333333333333333",
                score="0.30",
            ),
        ],
    )
    train_ai_score_surrogate(input_csv=scored_csv, model_json=model_json, k=1)

    rows = evaluate_ai_policy_csv(
        scored_csv=scored_csv,
        best_csv=best_csv,
        model_json=model_json,
        output_csv=output_csv,
        baseline_J=0.10,
        baseline_D=2.0,
    )

    assert len(rows) == 2
    first = rows[0]
    assert first["baseline_score"] == pytest.approx(0.50)
    assert first["gain_scheduled_J"] == pytest.approx(0.20)
    assert first["gain_scheduled_score"] == pytest.approx(0.20)
    assert first["ai_J"] == pytest.approx(0.20)
    assert first["ai_actual_score"] == pytest.approx(0.20)
    assert first["oracle_J"] == pytest.approx(0.20)
    assert first["oracle_score"] == pytest.approx(0.20)
    assert first["status"] == "success"


def test_regret_calculation_is_correct(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv, [best_row(score="0.20")])
    scored_rows = load_scored_training_data_from_rows(small_scored_rows()).rows
    gain_policy = GainScheduledVSMPolicy(best_csv)
    biased_model = KNNScoreSurrogateModel.fit(
        [
            {"SCR": 2.0, "disturbance_mag": 0.05, "J": 0.10, "D": 1.0, "score": 0.01},
            {"SCR": 2.0, "disturbance_mag": 0.05, "J": 0.20, "D": 1.0, "score": 0.90},
        ],
        candidate_J_values=[0.10, 0.20],
        candidate_D_values=[1.0],
        source_csv="biased_fixture",
        k=1,
    )
    ai_policy = AIScoreSurrogatePolicy(model=biased_model)

    rows = evaluate_ai_policy_rows(
        scored_rows=scored_rows[:4],
        best_rows=[best_row()],
        gain_policy=gain_policy,
        ai_policy=ai_policy,
        baseline_J=0.10,
        baseline_D=2.0,
    )

    assert rows[0]["ai_J"] == pytest.approx(0.10)
    assert rows[0]["ai_actual_score"] == pytest.approx(0.35)
    assert rows[0]["ai_regret_vs_oracle"] == pytest.approx(0.15)
    assert rows[0]["gain_scheduled_regret_vs_oracle"] == pytest.approx(0.0)


def test_output_csv_column_order_is_stable(tmp_path: Path) -> None:
    output_csv = tmp_path / "eval.csv"
    write_ai_policy_eval_csv(output_csv, [{"SCR": 2.0, "disturbance_mag": 0.05}])

    with output_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(AI_POLICY_EVAL_COLUMNS)


def test_training_and_evaluation_do_not_call_simulink_or_matlab(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vsm_sim.api import SimulinkAPI
    import vsm_sim.matlab_bridge as matlab_bridge

    def fail_if_called(*args, **kwargs):
        raise AssertionError("MATLAB/Simulink should not be called by Step 14 tests.")

    monkeypatch.setattr(SimulinkAPI, "__init__", fail_if_called)
    monkeypatch.setattr(matlab_bridge, "start_matlab_engine", fail_if_called)

    scored_csv = tmp_path / "scored.csv"
    best_csv = tmp_path / "best.csv"
    model_json = tmp_path / "model.json"
    output_csv = tmp_path / "eval.csv"
    write_scored_csv(scored_csv, small_scored_rows())
    write_best_csv(best_csv, [best_row()])

    train_ai_score_surrogate(input_csv=scored_csv, model_json=model_json, k=1)
    rows = evaluate_ai_policy_csv(
        scored_csv=scored_csv,
        best_csv=best_csv,
        model_json=model_json,
        output_csv=output_csv,
    )

    assert len(rows) == 2


def load_scored_training_data_from_rows(rows: list[dict]):
    parsed_rows = []
    for row in rows:
        if row["status"] == "success":
            parsed_rows.append(
                {
                    "SCR": float(row["SCR"]),
                    "disturbance_mag": float(row["disturbance_mag"]),
                    "J": float(row["J"]),
                    "D": float(row["D"]),
                    "score": float(row["score"]),
                }
            )
    return type(
        "TrainingFixture",
        (),
        {
            "rows": parsed_rows,
            "candidate_J_values": sorted({row["J"] for row in parsed_rows}),
            "candidate_D_values": sorted({row["D"] for row in parsed_rows}),
        },
    )()
