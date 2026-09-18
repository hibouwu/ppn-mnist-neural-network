#!/usr/bin/env python3
"""Build the layer-4 holdout case table from candidate manifest and layer-3 sweep."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path


REQUIRED_CANDIDATE_FIELDS = (
    "unit_id",
    "unit_level",
    "parent_family",
    "enabled",
)

REQUIRED_SWEEP_FIELDS = (
    "family_id",
    "scenario",
    "M",
    "K",
    "N",
)

OUTPUT_FIELDS = (
    "unit_id",
    "unit_level",
    "parent_family",
    "scenario",
    "m",
    "k",
    "n",
    "holdout_role",
    "selection_reason",
    "enabled",
)

SUBGROUP_PREFIXES = {
    "conv1_dX": "cnn_conv1_dX_",
    "conv2_dX": "cnn_conv2_dX_",
    "cnn_smallk32": "cnn_fc2_smallk_",
}

BATCH_RE = re.compile(r"_b(?P<batch>\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the layer-4 holdout case table."
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="Path to gotoblas_nn_candidate_manifest.csv",
    )
    parser.add_argument(
        "--sweep",
        type=Path,
        required=True,
        help="Path to gotoblas_nn_family_sweep_layer3_all.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path for gotoblas_nn_holdout_cases.csv",
    )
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


def parse_batch(scenario: str) -> int:
    match = BATCH_RE.search(scenario)
    if match is None:
        fail(f"scenario does not end with batch suffix: {scenario!r}")
    return int(match.group("batch"))


def unique_scenarios_for_subgroup(unit_id: str, rows: list[dict[str, str]]) -> list[dict[str, str]]:
    prefix = SUBGROUP_PREFIXES.get(unit_id)
    if prefix is None:
        fail(f"unsupported subgroup unit_id: {unit_id}")
    seen: dict[str, dict[str, str]] = {}
    for row in rows:
        scenario = row["scenario"]
        if scenario.startswith(prefix) and scenario not in seen:
            seen[scenario] = row
    if not seen:
        fail(f"no sweep scenarios found for subgroup unit_id={unit_id}")
    return [seen[name] for name in sorted(seen, key=parse_batch)]


def build_row_for_family(candidate: dict[str, str]) -> dict[str, str]:
    return {
        "unit_id": candidate["unit_id"],
        "unit_level": candidate["unit_level"],
        "parent_family": candidate["parent_family"],
        "scenario": "no_holdout_yet",
        "m": "",
        "k": "",
        "n": "",
        "holdout_role": "no_holdout_yet",
        "selection_reason": "family candidate currently lacks clean holdout split",
        "enabled": candidate["enabled"],
    }


def build_row_for_subgroup(candidate: dict[str, str], sweep_rows: list[dict[str, str]]) -> dict[str, str]:
    scenarios = unique_scenarios_for_subgroup(candidate["unit_id"], sweep_rows)
    if len(scenarios) < 3:
        return {
            "unit_id": candidate["unit_id"],
            "unit_level": candidate["unit_level"],
            "parent_family": candidate["parent_family"],
            "scenario": "no_holdout_yet",
            "m": "",
            "k": "",
            "n": "",
            "holdout_role": "no_holdout_yet",
            "selection_reason": "subgroup candidate currently lacks 3 existing batch cases",
            "enabled": candidate["enabled"],
        }

    holdout = scenarios[0]
    return {
        "unit_id": candidate["unit_id"],
        "unit_level": candidate["unit_level"],
        "parent_family": candidate["parent_family"],
        "scenario": holdout["scenario"],
        "m": holdout["M"],
        "k": holdout["K"],
        "n": holdout["N"],
        "holdout_role": "holdout",
        "selection_reason": "leave-one-batch-out from existing subgroup cases",
        "enabled": candidate["enabled"],
    }


def build_rows(candidates: list[dict[str, str]], sweep_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for candidate in candidates:
        if candidate["enabled"] != "yes":
            continue
        if candidate["unit_level"] == "family":
            output.append(build_row_for_family(candidate))
        elif candidate["unit_level"] == "subgroup":
            output.append(build_row_for_subgroup(candidate, sweep_rows))
        else:
            fail(f"unsupported unit_level={candidate['unit_level']!r} for unit_id={candidate['unit_id']}")
    return output


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    validate_input_path(args.candidates, "candidate manifest")
    validate_input_path(args.sweep, "layer-3 sweep")
    candidates = load_rows(args.candidates, REQUIRED_CANDIDATE_FIELDS, "candidate manifest")
    sweep_rows = load_rows(args.sweep, REQUIRED_SWEEP_FIELDS, "layer-3 sweep")
    out_rows = build_rows(candidates, sweep_rows)
    write_rows(args.output, out_rows)
    print(f"Wrote {args.output}")
    print(f"rows={len(out_rows)}")


if __name__ == "__main__":
    main()
