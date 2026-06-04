"""Step 14 supervised score-surrogate policy prototype.

This module is intentionally pure Python. It trains a small deterministic KNN
regressor for the offline mapping:

    SCR, disturbance_mag, J, D -> objective score

The policy then searches the swept candidate J,D grid and returns the pair with
the lowest predicted score. It does not call MATLAB, run Simulink, or change the
physical model.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .policy import DEFAULT_BEST_PARAMS_CSV, GainScheduledVSMPolicy, load_best_params_csv


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SCORED_CSV = PROJECT_DIR / "results" / "summary" / "batch_sweep_scored.csv"
DEFAULT_AI_MODEL_JSON = PROJECT_DIR / "results" / "models" / "ai_score_surrogate.json"
DEFAULT_AI_EVAL_CSV = PROJECT_DIR / "results" / "summary" / "ai_policy_eval.csv"

FEATURE_COLUMNS = ("SCR", "disturbance_mag", "J", "D")
TARGET_COLUMN = "score"
SUPPORTED_MODEL_TYPES = ("knn",)

AI_RECOMMENDATION_COLUMNS = (
    "J",
    "D",
    "SCR",
    "disturbance_mag",
    "predicted_score",
    "source",
    "model_type",
    "candidate_count",
    "reason",
)

AI_POLICY_EVAL_COLUMNS = (
    "SCR",
    "disturbance_mag",
    "baseline_J",
    "baseline_D",
    "baseline_score",
    "gain_scheduled_J",
    "gain_scheduled_D",
    "gain_scheduled_score",
    "ai_J",
    "ai_D",
    "ai_predicted_score",
    "ai_actual_score",
    "oracle_J",
    "oracle_D",
    "oracle_score",
    "ai_regret_vs_oracle",
    "gain_scheduled_regret_vs_oracle",
    "status",
    "error_message",
)


@dataclass(frozen=True)
class ScoredTrainingData:
    """Validated training rows plus the candidate action grid."""

    rows: List[Dict[str, float]]
    candidate_J_values: List[float]
    candidate_D_values: List[float]
    source_csv: str


@dataclass(frozen=True)
class KNNScoreSurrogateModel:
    """Small deterministic KNN regressor over normalized numeric features."""

    k: int
    feature_columns: Tuple[str, ...]
    target_column: str
    feature_mins: Tuple[float, ...]
    feature_spans: Tuple[float, ...]
    training_features: Tuple[Tuple[float, ...], ...]
    training_targets: Tuple[float, ...]
    candidate_J_values: Tuple[float, ...]
    candidate_D_values: Tuple[float, ...]
    source_csv: str
    model_type: str = "knn"

    @classmethod
    def fit(
        cls,
        training_rows: Sequence[Mapping[str, float]],
        *,
        candidate_J_values: Sequence[float],
        candidate_D_values: Sequence[float],
        source_csv: str,
        k: int = 5,
    ) -> "KNNScoreSurrogateModel":
        """Fit a deterministic KNN model from already validated rows."""
        clean_k = _validate_positive_int(k, "k")
        if not training_rows:
            raise ValueError("Cannot train AI score surrogate on empty data.")

        feature_vectors: List[Tuple[float, ...]] = []
        targets: List[float] = []
        for index, row in enumerate(training_rows, start=1):
            feature_vectors.append(
                tuple(
                    _required_finite_float(
                        row.get(column),
                        column_name=column,
                        row_number=index,
                        context="Training rows",
                    )
                    for column in FEATURE_COLUMNS
                )
            )
            targets.append(
                _required_finite_float(
                    row.get(TARGET_COLUMN),
                    column_name=TARGET_COLUMN,
                    row_number=index,
                    context="Training rows",
                )
            )

        mins: List[float] = []
        spans: List[float] = []
        for column_index in range(len(FEATURE_COLUMNS)):
            values = [features[column_index] for features in feature_vectors]
            min_value = min(values)
            span = max(values) - min_value
            mins.append(min_value)
            spans.append(span if span > 0.0 else 1.0)

        j_values = _validate_candidate_values(candidate_J_values, "J")
        d_values = _validate_candidate_values(candidate_D_values, "D")

        return cls(
            k=clean_k,
            feature_columns=FEATURE_COLUMNS,
            target_column=TARGET_COLUMN,
            feature_mins=tuple(mins),
            feature_spans=tuple(spans),
            training_features=tuple(feature_vectors),
            training_targets=tuple(targets),
            candidate_J_values=tuple(j_values),
            candidate_D_values=tuple(d_values),
            source_csv=str(source_csv),
        )

    def predict(self, SCR: Any, disturbance_mag: Any, J: Any, D: Any) -> float:
        """Predict an objective score for one candidate condition/action."""
        if not self.training_features:
            raise ValueError("AI score surrogate has no training rows.")

        values = (
            _validate_policy_float(SCR, "SCR", lower_bound=0.0, inclusive=False),
            _validate_policy_float(
                disturbance_mag,
                "disturbance_mag",
                lower_bound=0.0,
                inclusive=True,
            ),
            _required_finite_float(J, column_name="J", row_number=1, context="Prediction"),
            _required_finite_float(D, column_name="D", row_number=1, context="Prediction"),
        )
        query = self._normalized(values)

        distances = []
        for index, features in enumerate(self.training_features):
            train = self._normalized(features)
            distance = sum((query[i] - train[i]) ** 2 for i in range(len(query)))
            distances.append((distance, index))

        neighbours = sorted(distances, key=lambda item: (item[0], item[1]))[
            : min(self.k, len(distances))
        ]
        prediction = sum(self.training_targets[index] for _, index in neighbours) / len(
            neighbours
        )
        return float(prediction)

    def save_json(self, path: Path | str) -> None:
        """Save the pure-Python model in a small auditable JSON format."""
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with model_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
            f.write("\n")

    @classmethod
    def load_json(cls, path: Path | str) -> "KNNScoreSurrogateModel":
        """Load and validate a JSON KNN score surrogate."""
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(f"AI score surrogate JSON does not exist: {model_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"AI score surrogate JSON is not a file: {model_path}")

        with model_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, Mapping):
            raise ValueError(f"AI score surrogate JSON must contain an object: {model_path}")
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "KNNScoreSurrogateModel":
        """Create a model from a JSON-compatible mapping."""
        model_type = str(payload.get("model_type", "")).strip().lower()
        if model_type != "knn":
            raise ValueError(f"Unsupported AI score surrogate model_type: {model_type}")

        feature_columns = tuple(payload.get("feature_columns", ()))
        if feature_columns != FEATURE_COLUMNS:
            raise ValueError(
                "AI score surrogate feature_columns must be "
                f"{list(FEATURE_COLUMNS)}."
            )
        target_column = str(payload.get("target_column", ""))
        if target_column != TARGET_COLUMN:
            raise ValueError(f"AI score surrogate target_column must be {TARGET_COLUMN}.")

        training_features = _load_feature_matrix(payload.get("training_features"))
        training_targets = _load_float_sequence(
            payload.get("training_targets"),
            "training_targets",
        )
        if len(training_features) != len(training_targets):
            raise ValueError(
                "AI score surrogate training_features and training_targets length mismatch."
            )
        if not training_features:
            raise ValueError("AI score surrogate has no training rows.")

        feature_mins = tuple(
            _load_float_sequence(payload.get("feature_mins"), "feature_mins")
        )
        feature_spans = tuple(
            _load_float_sequence(payload.get("feature_spans"), "feature_spans")
        )
        if len(feature_mins) != len(FEATURE_COLUMNS):
            raise ValueError("AI score surrogate feature_mins length is invalid.")
        if len(feature_spans) != len(FEATURE_COLUMNS):
            raise ValueError("AI score surrogate feature_spans length is invalid.")
        if any(span <= 0.0 for span in feature_spans):
            raise ValueError("AI score surrogate feature_spans must be positive.")

        return cls(
            k=_validate_positive_int(payload.get("k"), "k"),
            feature_columns=feature_columns,
            target_column=target_column,
            feature_mins=feature_mins,
            feature_spans=feature_spans,
            training_features=tuple(training_features),
            training_targets=tuple(training_targets),
            candidate_J_values=tuple(
                _validate_candidate_values(
                    payload.get("candidate_J_values", ()),
                    "J",
                )
            ),
            candidate_D_values=tuple(
                _validate_candidate_values(
                    payload.get("candidate_D_values", ()),
                    "D",
                )
            ),
            source_csv=str(payload.get("source_csv", "")),
            model_type=model_type,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a stable JSON-compatible representation."""
        return {
            "schema_version": 1,
            "model_type": self.model_type,
            "k": self.k,
            "feature_columns": list(self.feature_columns),
            "target_column": self.target_column,
            "feature_mins": list(self.feature_mins),
            "feature_spans": list(self.feature_spans),
            "training_features": [list(row) for row in self.training_features],
            "training_targets": list(self.training_targets),
            "candidate_J_values": list(self.candidate_J_values),
            "candidate_D_values": list(self.candidate_D_values),
            "source_csv": self.source_csv,
        }

    @property
    def candidate_count(self) -> int:
        return len(self.candidate_J_values) * len(self.candidate_D_values)

    def _normalized(self, values: Sequence[float]) -> Tuple[float, ...]:
        return tuple(
            (float(values[index]) - self.feature_mins[index]) / self.feature_spans[index]
            for index in range(len(FEATURE_COLUMNS))
        )


class AIScoreSurrogatePolicy:
    """Offline policy that selects J,D by minimizing predicted score."""

    def __init__(
        self,
        model_json: Path | str = DEFAULT_AI_MODEL_JSON,
        *,
        model: Optional[KNNScoreSurrogateModel] = None,
    ) -> None:
        if model is None:
            self.model_json = Path(model_json)
            self.model = KNNScoreSurrogateModel.load_json(self.model_json)
            self.source = str(self.model_json)
        else:
            self.model_json = None
            self.model = model
            self.source = model.source_csv or "in_memory_model"

        if self.model.candidate_count <= 0:
            raise ValueError("AI score surrogate candidate J,D grid is empty.")

    def recommend(self, SCR: Any, disturbance_mag: Any) -> Dict[str, Any]:
        """Return the lowest-predicted-score candidate J,D for one condition."""
        request_scr = _validate_policy_float(
            SCR,
            "SCR",
            lower_bound=0.0,
            inclusive=False,
        )
        request_disturbance = _validate_policy_float(
            disturbance_mag,
            "disturbance_mag",
            lower_bound=0.0,
            inclusive=True,
        )

        candidates = []
        for j_value in self.model.candidate_J_values:
            for d_value in self.model.candidate_D_values:
                predicted_score = self.model.predict(
                    request_scr,
                    request_disturbance,
                    j_value,
                    d_value,
                )
                candidates.append((predicted_score, j_value, d_value))

        best_score, best_j, best_d = min(
            candidates,
            key=lambda item: (item[0], item[1], item[2]),
        )

        return {
            "J": float(best_j),
            "D": float(best_d),
            "SCR": request_scr,
            "disturbance_mag": request_disturbance,
            "predicted_score": float(best_score),
            "source": self.source,
            "model_type": self.model.model_type,
            "candidate_count": self.model.candidate_count,
            "reason": (
                "Lowest predicted score across candidate J,D grid "
                "discovered from scored CSV."
            ),
        }


def load_scored_training_data(path: Path | str) -> ScoredTrainingData:
    """Load scored CSV rows for supervised training.

    If a status column exists, only rows with status == "success" are used.
    Required feature and target values in those rows must be finite numbers.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Scored CSV does not exist: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Scored CSV is not a file: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Scored CSV has no header: {csv_path}")
        missing_columns = [
            column
            for column in (*FEATURE_COLUMNS, TARGET_COLUMN)
            if column not in reader.fieldnames
        ]
        if missing_columns:
            joined = ", ".join(missing_columns)
            raise ValueError(f"Scored CSV is missing required columns: {joined}")

        rows: List[Dict[str, float]] = []
        has_status = "status" in reader.fieldnames
        for row_number, row in enumerate(reader, start=2):
            if has_status and str(row.get("status", "")).strip().lower() != "success":
                continue

            parsed = {
                column: _required_finite_float(
                    row.get(column),
                    column_name=column,
                    row_number=row_number,
                    context="Scored CSV",
                )
                for column in (*FEATURE_COLUMNS, TARGET_COLUMN)
            }
            _validate_training_domain(parsed, row_number)
            rows.append(parsed)

    if not rows:
        raise ValueError(
            f"Scored CSV has no usable training rows after status filtering: {csv_path}"
        )

    return ScoredTrainingData(
        rows=rows,
        candidate_J_values=_unique_sorted(row["J"] for row in rows),
        candidate_D_values=_unique_sorted(row["D"] for row in rows),
        source_csv=str(csv_path),
    )


def train_ai_score_surrogate(
    *,
    input_csv: Path | str = DEFAULT_SCORED_CSV,
    model_json: Path | str = DEFAULT_AI_MODEL_JSON,
    model_type: str = "knn",
    k: int = 5,
) -> KNNScoreSurrogateModel:
    """Train and save the Step 14 AI score-surrogate model."""
    normalized_type = str(model_type).strip().lower()
    if normalized_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            "Unsupported AI score surrogate model_type: "
            f"{model_type}. Supported: {', '.join(SUPPORTED_MODEL_TYPES)}"
        )

    training_data = load_scored_training_data(input_csv)
    model = KNNScoreSurrogateModel.fit(
        training_data.rows,
        candidate_J_values=training_data.candidate_J_values,
        candidate_D_values=training_data.candidate_D_values,
        source_csv=training_data.source_csv,
        k=k,
    )
    model.save_json(model_json)
    return model


def evaluate_ai_policy_csv(
    *,
    scored_csv: Path | str = DEFAULT_SCORED_CSV,
    best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV,
    model_json: Path | str = DEFAULT_AI_MODEL_JSON,
    output_csv: Path | str = DEFAULT_AI_EVAL_CSV,
    baseline_J: float = 0.10,
    baseline_D: float = 2.0,
) -> List[Dict[str, Any]]:
    """Evaluate baseline, gain-scheduled, AI, and oracle policies offline."""
    training_data = load_scored_training_data(scored_csv)
    best_rows = load_best_params_csv(best_csv)
    gain_policy = GainScheduledVSMPolicy(best_csv=best_csv)
    ai_policy = AIScoreSurrogatePolicy(model_json=model_json)

    rows = evaluate_ai_policy_rows(
        scored_rows=training_data.rows,
        best_rows=best_rows,
        gain_policy=gain_policy,
        ai_policy=ai_policy,
        baseline_J=baseline_J,
        baseline_D=baseline_D,
    )
    write_ai_policy_eval_csv(output_csv, rows)
    return rows


def evaluate_ai_policy_rows(
    *,
    scored_rows: Sequence[Mapping[str, float]],
    best_rows: Sequence[Mapping[str, Any]],
    gain_policy: GainScheduledVSMPolicy,
    ai_policy: AIScoreSurrogatePolicy,
    baseline_J: Any = 0.10,
    baseline_D: Any = 2.0,
) -> List[Dict[str, Any]]:
    """Evaluate policies against already loaded scored rows."""
    baseline_j = _required_finite_float(
        baseline_J,
        column_name="baseline_J",
        row_number=1,
        context="Evaluation",
    )
    baseline_d = _required_finite_float(
        baseline_D,
        column_name="baseline_D",
        row_number=1,
        context="Evaluation",
    )

    score_index = _score_index(scored_rows)
    oracle_index = _oracle_index(best_rows)
    scenarios = _scenarios(scored_rows)

    output_rows: List[Dict[str, Any]] = []
    for scr, disturbance_mag in scenarios:
        row = {column: "" for column in AI_POLICY_EVAL_COLUMNS}
        row.update(
            {
                "SCR": scr,
                "disturbance_mag": disturbance_mag,
                "baseline_J": baseline_j,
                "baseline_D": baseline_d,
            }
        )
        missing: List[str] = []

        baseline_score = score_index.get(_case_key(scr, disturbance_mag, baseline_j, baseline_d))
        if baseline_score is None:
            missing.append(f"baseline score for J={baseline_j}, D={baseline_d}")
        else:
            row["baseline_score"] = baseline_score

        try:
            gain_rec = gain_policy.recommend(SCR=scr, disturbance_mag=disturbance_mag)
            row["gain_scheduled_J"] = gain_rec["J"]
            row["gain_scheduled_D"] = gain_rec["D"]
            gain_score = score_index.get(
                _case_key(scr, disturbance_mag, gain_rec["J"], gain_rec["D"])
            )
            if gain_score is None:
                missing.append(
                    "gain-scheduled score for "
                    f"J={gain_rec['J']}, D={gain_rec['D']}"
                )
            else:
                row["gain_scheduled_score"] = gain_score
        except (FileNotFoundError, ValueError) as exc:
            missing.append(f"gain-scheduled policy error: {exc}")

        try:
            ai_rec = ai_policy.recommend(SCR=scr, disturbance_mag=disturbance_mag)
            row["ai_J"] = ai_rec["J"]
            row["ai_D"] = ai_rec["D"]
            row["ai_predicted_score"] = ai_rec["predicted_score"]
            ai_score = score_index.get(_case_key(scr, disturbance_mag, ai_rec["J"], ai_rec["D"]))
            if ai_score is None:
                missing.append(f"AI actual score for J={ai_rec['J']}, D={ai_rec['D']}")
            else:
                row["ai_actual_score"] = ai_score
        except (FileNotFoundError, ValueError) as exc:
            missing.append(f"AI policy error: {exc}")

        oracle = oracle_index.get(_condition_key(scr, disturbance_mag))
        if oracle is None:
            missing.append("oracle row")
        else:
            row["oracle_J"] = oracle["best_J"]
            row["oracle_D"] = oracle["best_D"]
            row["oracle_score"] = oracle["score"]

        row["ai_regret_vs_oracle"] = _regret(
            row.get("ai_actual_score"),
            row.get("oracle_score"),
        )
        row["gain_scheduled_regret_vs_oracle"] = _regret(
            row.get("gain_scheduled_score"),
            row.get("oracle_score"),
        )

        if missing:
            row["status"] = "missing_reference_score"
            row["error_message"] = (
                "Missing " + "; ".join(missing) + f" for SCR={scr}, "
                f"disturbance_mag={disturbance_mag}."
            )
        else:
            row["status"] = "success"
            row["error_message"] = ""

        output_rows.append(row)

    return output_rows


def write_ai_policy_eval_csv(
    output_csv: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Write AI policy evaluation with stable column order."""
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(AI_POLICY_EVAL_COLUMNS),
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in AI_POLICY_EVAL_COLUMNS})


def _score_index(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[float, float, float, float], float]:
    index: Dict[Tuple[float, float, float, float], float] = {}
    for row_number, row in enumerate(rows, start=1):
        scr = _required_finite_float(
            row.get("SCR"),
            column_name="SCR",
            row_number=row_number,
            context="Scored rows",
        )
        disturbance_mag = _required_finite_float(
            row.get("disturbance_mag"),
            column_name="disturbance_mag",
            row_number=row_number,
            context="Scored rows",
        )
        j_value = _required_finite_float(
            row.get("J"),
            column_name="J",
            row_number=row_number,
            context="Scored rows",
        )
        d_value = _required_finite_float(
            row.get("D"),
            column_name="D",
            row_number=row_number,
            context="Scored rows",
        )
        score = _required_finite_float(
            row.get("score"),
            column_name="score",
            row_number=row_number,
            context="Scored rows",
        )
        key = _case_key(scr, disturbance_mag, j_value, d_value)
        if key not in index:
            index[key] = score
    return index


def _oracle_index(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[float, float], Mapping[str, float]]:
    index: Dict[Tuple[float, float], Mapping[str, float]] = {}
    for row_number, row in enumerate(rows, start=1):
        scr = _required_finite_float(
            row.get("SCR"),
            column_name="SCR",
            row_number=row_number,
            context="Oracle rows",
        )
        disturbance_mag = _required_finite_float(
            row.get("disturbance_mag"),
            column_name="disturbance_mag",
            row_number=row_number,
            context="Oracle rows",
        )
        parsed = {
            "best_J": _required_finite_float(
                row.get("best_J"),
                column_name="best_J",
                row_number=row_number,
                context="Oracle rows",
            ),
            "best_D": _required_finite_float(
                row.get("best_D"),
                column_name="best_D",
                row_number=row_number,
                context="Oracle rows",
            ),
            "score": _required_finite_float(
                row.get("score"),
                column_name="score",
                row_number=row_number,
                context="Oracle rows",
            ),
        }
        index[_condition_key(scr, disturbance_mag)] = parsed
    return index


def _scenarios(rows: Sequence[Mapping[str, Any]]) -> List[Tuple[float, float]]:
    scenarios = {
        (
            _required_finite_float(
                row.get("SCR"),
                column_name="SCR",
                row_number=index,
                context="Scored rows",
            ),
            _required_finite_float(
                row.get("disturbance_mag"),
                column_name="disturbance_mag",
                row_number=index,
                context="Scored rows",
            ),
        )
        for index, row in enumerate(rows, start=1)
    }
    return sorted(scenarios)


def _regret(actual_score: Any, oracle_score: Any) -> Any:
    actual = _optional_finite_float(actual_score)
    oracle = _optional_finite_float(oracle_score)
    if actual is None or oracle is None:
        return ""
    return float(actual - oracle)


def _case_key(
    scr: Any,
    disturbance_mag: Any,
    j_value: Any,
    d_value: Any,
) -> Tuple[float, float, float, float]:
    return (
        round(float(scr), 12),
        round(float(disturbance_mag), 12),
        round(float(j_value), 12),
        round(float(d_value), 12),
    )


def _condition_key(scr: Any, disturbance_mag: Any) -> Tuple[float, float]:
    return (round(float(scr), 12), round(float(disturbance_mag), 12))


def _validate_training_domain(row: Mapping[str, float], row_number: int) -> None:
    if row["SCR"] <= 0.0:
        raise ValueError(f"Scored CSV row {row_number} column SCR must be > 0.")
    if row["disturbance_mag"] < 0.0:
        raise ValueError(
            f"Scored CSV row {row_number} column disturbance_mag must be >= 0."
        )


def _validate_policy_float(
    value: Any,
    name: str,
    *,
    lower_bound: float,
    inclusive: bool,
) -> float:
    number = _required_finite_float(
        value,
        column_name=name,
        row_number=1,
        context="Policy input",
    )
    if inclusive:
        if number < lower_bound:
            raise ValueError(f"{name} must be >= {lower_bound}.")
    elif number <= lower_bound:
        raise ValueError(f"{name} must be > {lower_bound}.")
    return number


def _required_finite_float(
    value: Any,
    *,
    column_name: str,
    row_number: int,
    context: str,
) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{context} row {row_number} column {column_name} must be finite.")

    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{context} row {row_number} column {column_name} must be finite."
        ) from exc

    if not math.isfinite(number):
        raise ValueError(f"{context} row {row_number} column {column_name} must be finite.")
    return number


def _optional_finite_float(value: Any) -> Optional[float]:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if number <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return number


def _unique_sorted(values: Iterable[Any]) -> List[float]:
    return sorted({float(value) for value in values})


def _validate_candidate_values(values: Sequence[Any], name: str) -> List[float]:
    clean_values = [
        _required_finite_float(
            value,
            column_name=name,
            row_number=index,
            context="Candidate grid",
        )
        for index, value in enumerate(values, start=1)
    ]
    if not clean_values:
        raise ValueError(f"Candidate {name} grid is empty.")
    return sorted(set(clean_values))


def _load_float_sequence(value: Any, name: str) -> List[float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"AI score surrogate {name} must be a list.")
    return [
        _required_finite_float(
            item,
            column_name=name,
            row_number=index,
            context="AI score surrogate JSON",
        )
        for index, item in enumerate(value, start=1)
    ]


def _load_feature_matrix(value: Any) -> List[Tuple[float, ...]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("AI score surrogate training_features must be a list.")

    matrix: List[Tuple[float, ...]] = []
    for row_number, row in enumerate(value, start=1):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            raise ValueError(
                f"AI score surrogate training_features row {row_number} must be a list."
            )
        parsed = tuple(
            _required_finite_float(
                item,
                column_name="training_features",
                row_number=row_number,
                context="AI score surrogate JSON",
            )
            for item in row
        )
        if len(parsed) != len(FEATURE_COLUMNS):
            raise ValueError(
                f"AI score surrogate training_features row {row_number} has "
                "invalid length."
            )
        matrix.append(parsed)
    return matrix


__all__ = [
    "AI_POLICY_EVAL_COLUMNS",
    "AI_RECOMMENDATION_COLUMNS",
    "AIScoreSurrogatePolicy",
    "DEFAULT_AI_EVAL_CSV",
    "DEFAULT_AI_MODEL_JSON",
    "DEFAULT_SCORED_CSV",
    "FEATURE_COLUMNS",
    "KNNScoreSurrogateModel",
    "ScoredTrainingData",
    "SUPPORTED_MODEL_TYPES",
    "TARGET_COLUMN",
    "evaluate_ai_policy_csv",
    "evaluate_ai_policy_rows",
    "load_scored_training_data",
    "train_ai_score_surrogate",
    "write_ai_policy_eval_csv",
]
