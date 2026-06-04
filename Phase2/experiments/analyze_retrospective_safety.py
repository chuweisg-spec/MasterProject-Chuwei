#!/usr/bin/env python3
"""Run Step 2 retrospective safety analysis over existing result CSVs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.safety_analysis import (  # noqa: E402
    DEFAULT_GAMMAS,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_RETROSPECTIVE_DOC_MD,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_EVALUATED_CASES_CSV,
    DEFAULT_CONSTRAINT_DETAILS_CSV,
    DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV,
    DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV,
    DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV,
    DEFAULT_SUMMARY_BY_SOURCE_GAMMA_CSV,
    SUMMARY_DIR,
    RetrospectiveSafetyAnalysisConfig,
    run_retrospective_safety_analysis,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply Step 1 proxy safety constraints retrospectively to existing "
            "case-level Phase 2 result tables."
        ),
    )
    parser.add_argument(
        "--source-dir",
        action="append",
        type=Path,
        default=None,
        help=(
            "Directory containing candidate CSV files. May be repeated. "
            "Defaults to Phase2/results/summary."
        ),
    )
    parser.add_argument(
        "--gamma",
        action="append",
        type=float,
        default=None,
        help=(
            "Safety factor to evaluate. May be repeated. Defaults to "
            f"{', '.join(str(value) for value in DEFAULT_GAMMAS)}."
        ),
    )
    parser.add_argument(
        "--min-core-metrics",
        type=int,
        default=2,
        help="Minimum available core safety metrics required for a compatible source.",
    )
    parser.add_argument(
        "--source-manifest-csv",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST_CSV,
        help="Output source manifest CSV.",
    )
    parser.add_argument(
        "--evaluated-cases-csv",
        type=Path,
        default=DEFAULT_EVALUATED_CASES_CSV,
        help="Output case/gamma evaluation CSV.",
    )
    parser.add_argument(
        "--constraint-details-csv",
        type=Path,
        default=DEFAULT_CONSTRAINT_DETAILS_CSV,
        help="Output per-constraint detail CSV.",
    )
    parser.add_argument(
        "--summary-by-source-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_SOURCE_GAMMA_CSV,
        help="Output summary grouped by source file and gamma.",
    )
    parser.add_argument(
        "--summary-by-scr-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV,
        help="Output summary grouped by SCR and gamma.",
    )
    parser.add_argument(
        "--summary-by-disturbance-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV,
        help="Output summary grouped by disturbance magnitude and gamma.",
    )
    parser.add_argument(
        "--summary-by-controller-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV,
        help="Output summary grouped by controller/policy label and gamma.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output key findings Markdown.",
    )
    parser.add_argument(
        "--retrospective-doc-md",
        type=Path,
        default=DEFAULT_RETROSPECTIVE_DOC_MD,
        help="Output paper-side retrospective safety analysis Markdown.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    source_dirs = tuple(args.source_dir) if args.source_dir else (SUMMARY_DIR,)
    gammas = tuple(args.gamma) if args.gamma else DEFAULT_GAMMAS

    config = RetrospectiveSafetyAnalysisConfig(
        source_dirs=source_dirs,
        gammas=gammas,
        min_core_metric_count=args.min_core_metrics,
        source_manifest_csv=args.source_manifest_csv,
        evaluated_cases_csv=args.evaluated_cases_csv,
        constraint_details_csv=args.constraint_details_csv,
        summary_by_source_gamma_csv=args.summary_by_source_gamma_csv,
        summary_by_scr_gamma_csv=args.summary_by_scr_gamma_csv,
        summary_by_disturbance_gamma_csv=args.summary_by_disturbance_gamma_csv,
        summary_by_controller_gamma_csv=args.summary_by_controller_gamma_csv,
        key_findings_md=args.key_findings_md,
        retrospective_doc_md=args.retrospective_doc_md,
    )

    try:
        result = run_retrospective_safety_analysis(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Retrospective safety analysis failed: {exc}", file=sys.stderr)
        return 1

    compatible_count = sum(1 for entry in result.manifest_entries if entry.compatible)
    skipped_count = len(result.manifest_entries) - compatible_count
    safe_count = sum(1 for row in result.evaluated_case_rows if row["overall_safe"])
    total_count = len(result.evaluated_case_rows)

    print(f"Source directories: {', '.join(str(path) for path in source_dirs)}")
    print(f"Candidate CSV files scanned: {len(result.manifest_entries)}")
    print(f"Compatible source files: {compatible_count}")
    print(f"Skipped source files: {skipped_count}")
    print(f"Case/gamma rows evaluated: {total_count}")
    print(f"Safe case/gamma rows: {safe_count}")
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Evaluated cases CSV: {args.evaluated_cases_csv}")
    print(f"Constraint details CSV: {args.constraint_details_csv}")
    print(f"Summary by source/gamma CSV: {args.summary_by_source_gamma_csv}")
    print(f"Summary by SCR/gamma CSV: {args.summary_by_scr_gamma_csv}")
    print(
        "Summary by disturbance/gamma CSV: "
        f"{args.summary_by_disturbance_gamma_csv}"
    )
    print(f"Summary by controller/gamma CSV: {args.summary_by_controller_gamma_csv}")
    print(f"Key findings MD: {args.key_findings_md}")
    print(f"Retrospective documentation MD: {args.retrospective_doc_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
