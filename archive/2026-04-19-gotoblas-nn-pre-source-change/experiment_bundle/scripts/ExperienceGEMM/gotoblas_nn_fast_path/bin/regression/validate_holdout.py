#!/usr/bin/env python3
"""Build the first-pass holdout validation report from manifest inputs."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


REQUIRED_CANDIDATE_FIELDS = (
    "unit_id",
    "unit_level",
    "parent_family",
    "candidate_id",
    "kernel",
    "kc",
    "threads",
    "pack_m",
    "pack_n",
)

REQUIRED_HOLDOUT_FIELDS = (
    "unit_id",
    "unit_level",
    "parent_family",
    "scenario",
    "holdout_role",
    "selection_reason",
)

OUTPUT_FIELDS = (
    "unit_id",
    "unit_level",
    "parent_family",
    "candidate_id",
    "holdout_scenario",
    "holdout_role",
    "validation_mode",
    "has_clean_holdout",
    "candidate_kernel",
    "candidate_kc",
    "candidate_threads",
    "candidate_pack_m",
    "candidate_pack_n",
    "result_status",
    "note",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the first-pass holdout validation CSV."
    )
    parser.add_argument("--candidates", type=Path, required=True, help="Candidate manifest CSV path.")
    parser.add_argument("--holdout-cases", type=Path, required=True, help="Holdout cases CSV path.")
    parser.add_argument("--output", type=Path, required=True, help="Output holdout validation CSV path.")
    return parser.parse_args()


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def validate_input_path(path: Path, label: str) -> None:
    if not path.exists():
        fail(f"{label} does not exist: {path}")
    if not path.is_file():
        fail(f"{label} is not a file: {path}")


def load_rows(path: Path, required_fields: tuple[str, ...], label: str) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            fail(f"{label} has no header: {path}")
        missing = [field for field in required_fields if field not in reader.fieldnames]
        if missing:
            fail(f"{label} is missing required fields: {', '.join(missing)}")
        return list(reader)


def classify_validation_mode(holdout_row: dict[str, str]) -> tuple[str, str, str]:
    holdout_role = holdout_row["holdout_role"]
    selection_reason = holdout_row["selection_reason"]

    if holdout_role == "no_holdout_yet":
        return "no_holdout_yet", "no", "defer"
    if "leave-one-batch-out" in selection_reason:
        return "leave_one_batch_out", "no", "planned"
    fail(
        "unsupported holdout mode "
        f"for unit_id={holdout_row['unit_id']}: holdout_role={holdout_role!r}, "
        f"selection_reason={selection_reason!r}"
    )


def index_holdout_rows(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        unit_id = row["unit_id"]
        if unit_id in indexed:
            fail(f"duplicate holdout row for unit_id={unit_id}")
        indexed[unit_id] = row
    return indexed


def build_output_rows(
    candidate_rows: list[dict[str, str]],
    holdout_by_unit: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for candidate in candidate_rows:
        unit_id = candidate["unit_id"]
        holdout = holdout_by_unit.get(unit_id)
        if holdout is None:
            fail(f"missing holdout row for unit_id={unit_id}")

        if holdout["unit_level"] != candidate["unit_level"]:
            fail(f"unit_level mismatch for unit_id={unit_id}")
        if holdout["parent_family"] != candidate["parent_family"]:
            fail(f"parent_family mismatch for unit_id={unit_id}")

        validation_mode, has_clean_holdout, result_status = classify_validation_mode(holdout)

        out.append({
            "unit_id": unit_id,
            "unit_level": candidate["unit_level"],
            "parent_family": candidate["parent_family"],
            "candidate_id": candidate["candidate_id"],
            "holdout_scenario": holdout["scenario"],
            "holdout_role": holdout["holdout_role"],
            "validation_mode": validation_mode,
            "has_clean_holdout": has_clean_holdout,
            "candidate_kernel": candidate["kernel"],
            "candidate_kc": candidate["kc"],
            "candidate_threads": candidate["threads"],
            "candidate_pack_m": candidate["pack_m"],
            "candidate_pack_n": candidate["pack_n"],
            "result_status": result_status,
            "note": holdout["selection_reason"],
        })

    extra_units = sorted(set(holdout_by_unit) - {row["unit_id"] for row in candidate_rows})
    if extra_units:
        fail(f"holdout rows without matching candidates: {', '.join(extra_units)}")
    return out


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    validate_input_path(args.candidates, "candidate manifest")
    validate_input_path(args.holdout_cases, "holdout cases")
    candidate_rows = load_rows(args.candidates, REQUIRED_CANDIDATE_FIELDS, "candidate manifest")
    holdout_rows = load_rows(args.holdout_cases, REQUIRED_HOLDOUT_FIELDS, "holdout cases")
    holdout_by_unit = index_holdout_rows(holdout_rows)
    out_rows = build_output_rows(candidate_rows, holdout_by_unit)
    write_rows(args.output, out_rows)
    print(f"Wrote {args.output}")
    print(f"rows={len(out_rows)}")


if __name__ == "__main__":
    main()
