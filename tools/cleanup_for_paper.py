#!/usr/bin/env python3
"""Paper-facing repository cleanup dry-run.

The default mode is a dry run. It writes a cleanup manifest and report, but it
does not delete anything unless --execute is passed. Even in execute mode,
"review before deletion" candidates are reported only and are not removed.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = Path("paper/project_control/paper_cleanup_manifest.csv")
REPORT_PATH = Path("paper/project_control/paper_cleanup_report.md")

CATEGORY_CACHE = "generated cache/build artifact"
CATEGORY_PHASE1 = "obsolete Phase1 material"
CATEGORY_ARCHIVE = "deprecated result/archive material"
CATEGORY_PAPER_PLANNING = "old paper-planning material"
CATEGORY_EXPLORATORY = "old exploratory code/result not used by current manuscript"

DISPOSITION_DELETE = "safe deletion candidate"
DISPOSITION_REVIEW = "review before deletion"
DISPOSITION_PROTECTED = "protected"

SOURCE_OF_TRUTH_PATHS: tuple[str, ...] = (
    "paper/manuscript/",
    "paper/manuscript/audit/",
    "paper/project_control/project_contract.md",
    "paper/project_control/decision_log.md",
    "paper/project_control/step_protocol.md",
    "Phase2/results/local_gamma_recheck_split_v2/",
    "Phase2/results/figures/paper_gamma_final/",
    "Phase2/results/summary/gamma_final/",
    "Phase2/phase2_min_vsm.slx",
    "Phase2/Phase2_01_init.m",
    "Phase2/phase2_02_build.m",
    "Phase2/extract_canonical_outputs_from_simout.m",
    "Phase2/extract_canonical_outputs_from_workspace_sinks.m",
)

EXPLICIT_SAFE_CANDIDATES: tuple[tuple[str, str, str], ...] = (
    ("Phase1", CATEGORY_PHASE1, "Phase1 is obsolete for the current paper-facing tree."),
    (
        "Phase2/results/archive",
        CATEGORY_ARCHIVE,
        "Archived result material is superseded by the current gamma evidence.",
    ),
    (
        "Phase2/results/debug_gamma_recheck_preflight",
        CATEGORY_ARCHIVE,
        "Debug preflight outputs are not part of the current manuscript evidence.",
    ),
    (
        "Phase2/results/figures/archive_deprecated_step6b_paper_figures",
        CATEGORY_ARCHIVE,
        "Deprecated Step 6B figures are superseded by paper_gamma_final.",
    ),
    (
        "Phase2/results/figures/archive_previous_ai_adaptive_figures",
        CATEGORY_ARCHIVE,
        "Previous AI-adaptive figure archive conflicts with the current reduced-order framing.",
    ),
    (
        "paper/current_state",
        CATEGORY_PAPER_PLANNING,
        "Current-state planning notes are superseded by the final manuscript audit chain.",
    ),
)

EXPLICIT_REVIEW_CANDIDATES: tuple[tuple[str, str, str], ...] = (
    (
        "paper/safety",
        CATEGORY_PAPER_PLANNING,
        "Safety-planning notes may contain obsolete framing; review before removal.",
    ),
    (
        "paper/results",
        CATEGORY_PAPER_PLANNING,
        "Old result-planning notes may be superseded by manuscript audit and gamma_final evidence.",
    ),
)

CURRENT_GAMMA_EXPERIMENT_SCRIPTS: set[str] = {
    "generate_gamma_paper_figures.py",
    "analyze_gamma_relationships.py",
    "analyze_dynamic_only_gamma_sensitivity.py",
    "evaluate_gamma_sensitive_tradeoff.py",
    "generate_gamma_sensitive_schedules.py",
    "synthesize_physical_proxy_tradeoff.py",
    "evaluate_physical_effort_proxy.py",
    "evaluate_surrogate_gamma_scheduling.py",
    "prepare_surrogate_robustness_dataset.py",
}

CURRENT_GAMMA_VSM_MODULES: set[str] = {
    "__init__.py",
    "schema.py",
    "metrics.py",
    "matlab_bridge.py",
    "exceptions.py",
    "gamma_relationship_analysis.py",
    "dynamic_only_gamma_sensitivity.py",
    "gamma_tradeoff_analysis.py",
    "gamma_sensitive_selector.py",
    "physical_proxy_synthesis.py",
    "physical_effort_proxy.py",
    "surrogate_gamma_scheduling.py",
    "surrogate_models.py",
    "surrogate_dataset.py",
}

CURRENT_GAMMA_TESTS: set[str] = {
    "conftest.py",
    "test_gamma_paper_figure_generation.py",
    "test_gamma_relationship_analysis.py",
    "test_dynamic_only_gamma_sensitivity.py",
    "test_gamma_tradeoff_analysis.py",
    "test_gamma_sensitive_selector.py",
    "test_physical_proxy_synthesis.py",
    "test_surrogate_gamma_scheduling.py",
}

PATH_TOKEN_RE = re.compile(
    r"(?:(?:Phase1|Phase2|paper|tools)[/\\][A-Za-z0-9_./\\() -]+|"
    r"(?:AGENTS|pytest|rerun_gamma_recheck_split)[A-Za-z0-9_.-]*)"
)


@dataclass(frozen=True)
class CleanupCandidate:
    path: Path
    disposition: str
    category: str
    reason: str
    approximate_bytes: int
    audit_reference_count: int = 0
    audit_references: tuple[str, ...] = ()
    protected_reason: str = ""

    @property
    def kind(self) -> str:
        if self.path.is_dir():
            return "directory"
        if self.path.is_file():
            return "file"
        return "missing"


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    dry_run = not args.execute

    source_truth_paths = require_source_of_truth(project_root)
    audit_references = scan_audit_references(project_root)
    required_raw_paths = load_required_waveform_paths(project_root)

    candidates = collect_candidates(project_root, required_raw_paths)
    candidates = apply_protections(
        candidates,
        project_root=project_root,
        source_truth_paths=source_truth_paths,
        audit_references=audit_references,
    )

    manifest_path = project_root / MANIFEST_PATH
    report_path = project_root / REPORT_PATH
    write_manifest(manifest_path, candidates, project_root=project_root)

    deleted: list[CleanupCandidate] = []
    if args.execute:
        deleted = execute_deletions(candidates)

    write_report(
        report_path,
        candidates,
        project_root=project_root,
        source_truth_paths=source_truth_paths,
        audit_references=audit_references,
        required_raw_paths=required_raw_paths,
        dry_run=dry_run,
        deleted=deleted,
    )

    print_summary(
        candidates,
        project_root=project_root,
        manifest_path=manifest_path,
        report_path=report_path,
        source_truth_paths=source_truth_paths,
        dry_run=dry_run,
        deleted=deleted,
    )
    return 0


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a paper cleanup manifest and report. Defaults to dry-run."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Report only. This is the default.",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Delete only safe deletion candidates; review candidates are never removed.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Repository root. Defaults to the parent of tools/.",
    )
    return parser.parse_args(argv)


def require_source_of_truth(project_root: Path) -> tuple[Path, ...]:
    paths = tuple((project_root / item).resolve() for item in SOURCE_OF_TRUTH_PATHS)
    missing = [format_rel(path, project_root) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing source-of-truth paths; refusing to propose cleanup: "
            + ", ".join(missing)
        )
    return paths


def collect_candidates(
    project_root: Path,
    required_raw_paths: set[Path],
) -> list[CleanupCandidate]:
    candidates: list[CleanupCandidate] = []

    for rel_path, category, reason in EXPLICIT_SAFE_CANDIDATES:
        add_candidate(
            candidates,
            project_root / rel_path,
            disposition=DISPOSITION_DELETE,
            category=category,
            reason=reason,
        )

    for rel_path, category, reason in EXPLICIT_REVIEW_CANDIDATES:
        add_candidate(
            candidates,
            project_root / rel_path,
            disposition=DISPOSITION_REVIEW,
            category=category,
            reason=reason,
        )

    skip_scan_roots = {
        (project_root / rel_path).resolve()
        for rel_path, _, _ in EXPLICIT_SAFE_CANDIDATES
        if (project_root / rel_path).exists()
    }
    skip_scan_roots.update(
        item.resolve()
        for item in (
            project_root / ".git",
            project_root / "paper/manuscript",
            project_root / "Phase2/results",
        )
        if item.exists()
    )
    collect_cache_candidates(project_root, candidates, skip_scan_roots=skip_scan_roots)

    pytest_cache = project_root / ".pytest_cache"
    add_candidate(
        candidates,
        pytest_cache,
        disposition=DISPOSITION_DELETE,
        category=CATEGORY_CACHE,
        reason="Pytest cache directory.",
    )

    collect_summary_review_candidates(project_root, candidates)
    collect_raw_review_candidates(project_root, candidates, required_raw_paths)
    collect_phase2_code_review_candidates(project_root, candidates)

    return dedupe_candidates(candidates, project_root=project_root)


def collect_cache_candidates(
    project_root: Path,
    candidates: list[CleanupCandidate],
    *,
    skip_scan_roots: set[Path],
) -> None:
    for current_root, dirnames, filenames in os.walk(project_root):
        current_path = Path(current_root).resolve()
        if current_path == project_root:
            dirnames[:] = [name for name in dirnames if name != ".git"]

        if is_under_any_resolved(current_path, skip_scan_roots):
            dirnames[:] = []
            continue

        for dirname in list(dirnames):
            child = (current_path / dirname).resolve()
            if dirname == "__pycache__":
                add_candidate(
                    candidates,
                    child,
                    disposition=DISPOSITION_DELETE,
                    category=CATEGORY_CACHE,
                    reason="Python bytecode cache.",
                )
            elif dirname == "slprj":
                add_candidate(
                    candidates,
                    child,
                    disposition=DISPOSITION_DELETE,
                    category=CATEGORY_CACHE,
                    reason="Simulink generated build cache.",
                )

        for filename in filenames:
            if filename.lower().endswith(".slxc"):
                add_candidate(
                    candidates,
                    current_path / filename,
                    disposition=DISPOSITION_DELETE,
                    category=CATEGORY_CACHE,
                    reason="Simulink cache file.",
                )


def collect_summary_review_candidates(
    project_root: Path,
    candidates: list[CleanupCandidate],
) -> None:
    summary_dir = project_root / "Phase2/results/summary"
    gamma_final_dir = summary_dir / "gamma_final"
    if not summary_dir.exists():
        return
    for item in summary_dir.iterdir():
        if item == gamma_final_dir:
            continue
        if item.is_file():
            add_candidate(
                candidates,
                item,
                disposition=DISPOSITION_REVIEW,
                category=CATEGORY_ARCHIVE,
                reason="Summary artifact outside Phase2/results/summary/gamma_final/.",
            )


def collect_raw_review_candidates(
    project_root: Path,
    candidates: list[CleanupCandidate],
    required_raw_paths: set[Path],
) -> None:
    raw_dir = project_root / "Phase2/results/raw"
    if not raw_dir.exists():
        return
    for item in raw_dir.iterdir():
        item_resolved = item.resolve()
        if item.is_dir():
            if any(
                is_relative_to_resolved(required, item_resolved)
                for required in required_raw_paths
            ):
                continue
            add_candidate(
                candidates,
                item,
                disposition=DISPOSITION_REVIEW,
                category=CATEGORY_ARCHIVE,
                reason="Raw result subfolder not required by final figure regeneration.",
            )
        elif item.is_file():
            if item_resolved in required_raw_paths:
                continue
            add_candidate(
                candidates,
                item,
                disposition=DISPOSITION_REVIEW,
                category=CATEGORY_ARCHIVE,
                reason="Loose raw result file not required by final figure regeneration.",
            )


def collect_phase2_code_review_candidates(
    project_root: Path,
    candidates: list[CleanupCandidate],
) -> None:
    experiments_dir = project_root / "Phase2/experiments"
    if experiments_dir.exists():
        for script in experiments_dir.glob("*.py"):
            if script.name not in CURRENT_GAMMA_EXPERIMENT_SCRIPTS:
                add_candidate(
                    candidates,
                    script,
                    disposition=DISPOSITION_REVIEW,
                    category=CATEGORY_EXPLORATORY,
                    reason="Experiment script is not in the current gamma paper pipeline keep-list.",
                )

    modules_dir = project_root / "Phase2/vsm_sim"
    if modules_dir.exists():
        for module in modules_dir.glob("*.py"):
            if module.name not in CURRENT_GAMMA_VSM_MODULES:
                add_candidate(
                    candidates,
                    module,
                    disposition=DISPOSITION_REVIEW,
                    category=CATEGORY_EXPLORATORY,
                    reason="Library module is not in the current gamma paper pipeline keep-list.",
                )

    tests_dir = project_root / "Phase2/tests"
    if tests_dir.exists():
        for test_file in tests_dir.glob("*.py"):
            if test_file.name not in CURRENT_GAMMA_TESTS:
                add_candidate(
                    candidates,
                    test_file,
                    disposition=DISPOSITION_REVIEW,
                    category=CATEGORY_EXPLORATORY,
                    reason="Test is outside the current gamma paper verification set.",
                )


def add_candidate(
    candidates: list[CleanupCandidate],
    path: Path,
    *,
    disposition: str,
    category: str,
    reason: str,
) -> None:
    if not path.exists():
        return
    resolved_path = path.resolve()
    candidates.append(
        CleanupCandidate(
            path=resolved_path,
            disposition=disposition,
            category=category,
            reason=reason,
            approximate_bytes=path_size(path),
        )
    )


def dedupe_candidates(
    candidates: Sequence[CleanupCandidate],
    *,
    project_root: Path,
) -> list[CleanupCandidate]:
    unique: dict[Path, CleanupCandidate] = {}
    for candidate in candidates:
        current = unique.get(candidate.path)
        if current is None:
            unique[candidate.path] = candidate
            continue
        if current.disposition == DISPOSITION_REVIEW:
            continue
        unique[candidate.path] = candidate

    sorted_candidates = sorted(
        unique.values(),
        key=lambda item: (len(item.path.relative_to(project_root).parts), str(item.path)),
    )
    kept: list[CleanupCandidate] = []
    for candidate in sorted_candidates:
        if any(
            candidate.path != existing.path
            and is_relative_to_resolved(candidate.path, existing.path)
            for existing in kept
        ):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda item: format_rel(item.path, project_root).lower())


def apply_protections(
    candidates: Sequence[CleanupCandidate],
    *,
    project_root: Path,
    source_truth_paths: Sequence[Path],
    audit_references: dict[Path, set[str]],
) -> list[CleanupCandidate]:
    protected: list[CleanupCandidate] = []
    for candidate in candidates:
        source_hit = first_overlap_resolved(candidate.path, source_truth_paths)
        if source_hit is not None:
            protected.append(
                replace(
                    candidate,
                    disposition=DISPOSITION_PROTECTED,
                    protected_reason=(
                        "Overlaps source-of-truth path "
                        f"{format_rel(source_hit, project_root)}."
                    ),
                )
            )
            continue

        refs = sorted(
            {
                source
                for referenced_path, sources in audit_references.items()
                if paths_overlap_resolved(candidate.path, referenced_path)
                for source in sources
            }
        )
        if refs:
            protected.append(
                replace(
                    candidate,
                    disposition=DISPOSITION_REVIEW,
                    audit_reference_count=len(refs),
                    audit_references=tuple(refs),
                    protected_reason=(
                        "Referenced by manuscript audit. No equivalent replacement "
                        "path was proven by this dry-run."
                    ),
                )
            )
            continue

        protected.append(candidate)
    return protected


def scan_audit_references(project_root: Path) -> dict[Path, set[str]]:
    audit_dir = project_root / "paper/manuscript/audit"
    references: dict[Path, set[str]] = {}
    if not audit_dir.exists():
        return references

    for audit_file in sorted(audit_dir.iterdir()):
        if audit_file.suffix.lower() not in {".md", ".csv"}:
            continue
        if audit_file.suffix.lower() == ".csv":
            text = read_csv_as_text(audit_file)
        else:
            text = audit_file.read_text(encoding="utf-8", errors="replace")
        for token in extract_path_tokens(text):
            resolved = resolve_project_path(token, project_root)
            if resolved is None:
                continue
            references.setdefault(resolved, set()).add(format_rel(audit_file, project_root))
    return references


def read_csv_as_text(path: Path) -> str:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        reader = csv.reader(handle)
        return "\n".join("\t".join(row) for row in reader)


def extract_path_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in PATH_TOKEN_RE.finditer(text):
        token = clean_path_token(match.group(0))
        if token:
            tokens.add(token)
    return tokens


def clean_path_token(token: str) -> str:
    cleaned = token.strip().strip("`'\"")
    cleaned = cleaned.rstrip(".,;:)]}")
    cleaned = cleaned.replace("\\", "/")
    return cleaned


def resolve_project_path(token: str, project_root: Path) -> Path | None:
    if not token:
        return None
    path = Path(token)
    if not path.is_absolute():
        path = project_root / token
    path = path.resolve()
    if path.exists():
        return path
    return None


def load_required_waveform_paths(project_root: Path) -> set[Path]:
    csv_path = project_root / "Phase2/results/summary/gamma_final/gamma_tradeoff_evaluated_results.csv"
    if not csv_path.exists():
        return set()
    required: set[Path] = set()
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            value = row.get("raw_json_path_for_waveform") or row.get("raw_json_path")
            resolved = resolve_project_path(str(value or "").replace("\\", "/"), project_root)
            if resolved is not None:
                required.add(resolved)
    return required


def execute_deletions(candidates: Sequence[CleanupCandidate]) -> list[CleanupCandidate]:
    deleted: list[CleanupCandidate] = []
    for candidate in candidates:
        if candidate.disposition != DISPOSITION_DELETE:
            continue
        if candidate.path.is_dir():
            shutil.rmtree(candidate.path)
        elif candidate.path.is_file():
            candidate.path.unlink()
        deleted.append(candidate)
    return deleted


def write_manifest(
    path: Path,
    candidates: Sequence[CleanupCandidate],
    *,
    project_root: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "path",
        "kind",
        "disposition",
        "category",
        "approximate_bytes",
        "approximate_size",
        "reason",
        "audit_reference_count",
        "audit_references",
        "protected_reason",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for candidate in candidates:
            writer.writerow(
                {
                    "path": format_rel(candidate.path, project_root),
                    "kind": candidate.kind,
                    "disposition": candidate.disposition,
                    "category": candidate.category,
                    "approximate_bytes": candidate.approximate_bytes,
                    "approximate_size": format_bytes(candidate.approximate_bytes),
                    "reason": candidate.reason,
                    "audit_reference_count": candidate.audit_reference_count,
                    "audit_references": ";".join(candidate.audit_references),
                    "protected_reason": candidate.protected_reason,
                }
            )


def write_report(
    path: Path,
    candidates: Sequence[CleanupCandidate],
    *,
    project_root: Path,
    source_truth_paths: Sequence[Path],
    audit_references: dict[Path, set[str]],
    required_raw_paths: set[Path],
    dry_run: bool,
    deleted: Sequence[CleanupCandidate],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    delete_candidates = [
        candidate for candidate in candidates if candidate.disposition == DISPOSITION_DELETE
    ]
    review_candidates = [
        candidate for candidate in candidates if candidate.disposition == DISPOSITION_REVIEW
    ]
    protected_candidates = [
        candidate for candidate in candidates if candidate.disposition == DISPOSITION_PROTECTED
    ]
    audit_blocked = [
        candidate for candidate in candidates if candidate.audit_reference_count > 0
    ]

    lines = [
        "# Paper Cleanup Dry-Run Report",
        "",
        f"Generated: {date.today().isoformat()}",
        f"Mode: {'dry-run' if dry_run else 'execute'}",
        "",
        "No MATLAB/Simulink simulations are run by this cleanup tool.",
        "Numerical CSV values are not modified by this cleanup tool.",
        "",
        "## Summary",
        "",
        f"- Safe deletion candidates: {len(delete_candidates)}",
        f"- Review-before-deletion candidates: {len(review_candidates)}",
        f"- Protected candidates: {len(protected_candidates)}",
        f"- Audit-referenced candidates moved to review: {len(audit_blocked)}",
        f"- Total proposed size reduction: {format_bytes(total_size(candidates))}",
        f"- Safe deletion size: {format_bytes(total_size(delete_candidates))}",
        f"- Review-only size: {format_bytes(total_size(review_candidates))}",
        f"- Required waveform JSON paths protected: {len(required_raw_paths)}",
        "",
        "## Source-of-Truth Paths Checked",
        "",
    ]
    lines.extend(f"- `{format_rel(item, project_root)}`" for item in source_truth_paths)

    lines.extend(
        [
            "",
            "## Safe Deletion Candidates",
            "",
        ]
    )
    append_candidate_table(lines, delete_candidates, project_root)

    lines.extend(
        [
            "",
            "## Review Before Deletion",
            "",
            "These paths are intentionally not deleted by --execute.",
            "",
        ]
    )
    append_candidate_table(lines, review_candidates, project_root)

    if protected_candidates:
        lines.extend(["", "## Protected Candidates", ""])
        append_candidate_table(lines, protected_candidates, project_root)

    lines.extend(
        [
            "",
            "## Audit Reference Scan",
            "",
            f"Audit files scanned: {len({source for sources in audit_references.values() for source in sources})}",
            f"Existing referenced paths found: {len(audit_references)}",
            "",
        ]
    )
    if audit_blocked:
        lines.append("Candidates with audit references were not accepted for immediate deletion:")
        lines.append("")
        for candidate in audit_blocked:
            refs = ", ".join(f"`{ref}`" for ref in candidate.audit_references)
            lines.append(f"- `{format_rel(candidate.path, project_root)}` referenced by {refs}")
    else:
        lines.append("No deletion candidate overlapped an existing path referenced by manuscript audit files.")

    lines.extend(
        [
            "",
            "## Required Raw Waveform Protection",
            "",
            (
                "The final figure generator reads raw waveform JSON paths from "
                "`Phase2/results/summary/gamma_final/gamma_tradeoff_evaluated_results.csv`. "
                "Any `Phase2/results/raw/` subfolder containing one of those paths is excluded "
                "from cleanup candidates."
            ),
            "",
            "## Ambiguous Paths Requiring Human Review",
            "",
        ]
    )
    ambiguous = review_candidates + audit_blocked
    if ambiguous:
        for candidate in ambiguous:
            lines.append(
                f"- `{format_rel(candidate.path, project_root)}`: {candidate.reason}"
            )
    else:
        lines.append("- None.")

    if not dry_run:
        lines.extend(["", "## Execute Result", ""])
        if deleted:
            lines.extend(
                f"- Deleted `{format_rel(candidate.path, project_root)}`"
                for candidate in deleted
            )
        else:
            lines.append("- No safe deletion candidates were deleted.")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_candidate_table(
    lines: list[str],
    candidates: Sequence[CleanupCandidate],
    project_root: Path,
) -> None:
    if not candidates:
        lines.append("- None.")
        return
    lines.extend(
        [
            "| Path | Category | Size | Reason |",
            "|---|---|---:|---|",
        ]
    )
    for candidate in candidates:
        reason = candidate.protected_reason or candidate.reason
        lines.append(
            "| "
            f"`{format_rel(candidate.path, project_root)}` | "
            f"{candidate.category} | "
            f"{format_bytes(candidate.approximate_bytes)} | "
            f"{reason} |"
        )


def print_summary(
    candidates: Sequence[CleanupCandidate],
    *,
    project_root: Path,
    manifest_path: Path,
    report_path: Path,
    source_truth_paths: Sequence[Path],
    dry_run: bool,
    deleted: Sequence[CleanupCandidate],
) -> None:
    delete_candidates = [
        candidate for candidate in candidates if candidate.disposition == DISPOSITION_DELETE
    ]
    review_candidates = [
        candidate for candidate in candidates if candidate.disposition == DISPOSITION_REVIEW
    ]
    audit_blocked = [
        candidate for candidate in candidates if candidate.audit_reference_count > 0
    ]
    print(f"Mode: {'dry-run' if dry_run else 'execute'}")
    print(f"Safe deletion candidates: {len(delete_candidates)}")
    print(f"Review-before-deletion candidates: {len(review_candidates)}")
    print(f"Audit-referenced candidates moved to review: {len(audit_blocked)}")
    print(f"Total proposed size reduction: {format_bytes(total_size(candidates))}")
    print(f"Safe deletion size: {format_bytes(total_size(delete_candidates))}")
    print(f"Review-only size: {format_bytes(total_size(review_candidates))}")
    print("Source-of-truth paths checked:")
    for path in source_truth_paths:
        print(f"  - {format_rel(path, project_root)}")
    if deleted:
        print(f"Deleted safe candidates: {len(deleted)}")
    print(f"Manifest: {format_rel(manifest_path, project_root)}")
    print(f"Report: {format_rel(report_path, project_root)}")


def path_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        total = 0
        for current_root, _, filenames in os.walk(path):
            current_path = Path(current_root)
            for filename in filenames:
                try:
                    total += (current_path / filename).stat().st_size
                except OSError:
                    continue
        return total
    return 0


def total_size(candidates: Iterable[CleanupCandidate]) -> int:
    return sum(candidate.approximate_bytes for candidate in candidates)


def format_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB")
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{value} B"


def format_rel(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def paths_overlap(left: Path, right: Path) -> bool:
    left_resolved = left.resolve()
    right_resolved = right.resolve()
    return paths_overlap_resolved(left_resolved, right_resolved)


def paths_overlap_resolved(left_resolved: Path, right_resolved: Path) -> bool:
    return (
        left_resolved == right_resolved
        or is_relative_to_resolved(left_resolved, right_resolved)
        or is_relative_to_resolved(right_resolved, left_resolved)
    )


def first_overlap_resolved(path: Path, candidates: Sequence[Path]) -> Path | None:
    for candidate in candidates:
        if paths_overlap_resolved(path, candidate):
            return candidate
    return None


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def is_relative_to_resolved(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def is_under_any_resolved(path: Path, parents: Iterable[Path]) -> bool:
    return any(path == parent or is_relative_to_resolved(path, parent) for parent in parents)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"cleanup_for_paper failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
