#!/usr/bin/env python3
"""Train the Step 14 supervised AI score-surrogate policy."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.ai_policy import (  # noqa: E402
    DEFAULT_AI_MODEL_JSON,
    DEFAULT_SCORED_CSV,
    SUPPORTED_MODEL_TYPES,
    train_ai_score_surrogate,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a deterministic supervised score surrogate for candidate "
            "VSM J,D selection. This script does not run Simulink."
        ),
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_SCORED_CSV,
        help="Step 11 scored sweep CSV used for supervised training.",
    )
    parser.add_argument(
        "--model-json",
        type=Path,
        default=DEFAULT_AI_MODEL_JSON,
        help="Output JSON path for the trained pure-Python model.",
    )
    parser.add_argument(
        "--model-type",
        choices=SUPPORTED_MODEL_TYPES,
        default="knn",
        help="Supervised model backend.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of nearest neighbours for KNN regression.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        model = train_ai_score_surrogate(
            input_csv=args.input_csv,
            model_json=args.model_json,
            model_type=args.model_type,
            k=args.k,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"AI policy training failed: {exc}", file=sys.stderr)
        return 1

    print(f"Input CSV: {args.input_csv}")
    print(f"Model JSON: {args.model_json}")
    print(f"Model type: {model.model_type}")
    print(f"k: {model.k}")
    print(f"Training rows: {len(model.training_targets)}")
    print(f"Candidate J values: {list(model.candidate_J_values)}")
    print(f"Candidate D values: {list(model.candidate_D_values)}")
    print(f"Candidate count: {model.candidate_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
