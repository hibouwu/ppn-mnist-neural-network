#!/usr/bin/env python3
"""Build the layer-4 regression case list from existing manifests and layer-3 sweep."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


REQUIRED_CANDIDATE_FIELDS = (
    "unit_id",
    "unit_level",
    "parent_family",
    "enabled",
)

REQUIRED_HOLDOUT_FIELDS = (
    "unit_id",
    "scenario",
    "holdout_role",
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
    "baseline_kernel",
    "baseline_kc",
    "baseline_threads",
    "baseline_pack_m",
    "baseline_pack_n",
    "comparison_role",
    "selection_reason",
    "enabled",
)

FAMILY_SENTINELS = {
    "fc_forward_mainstream_nn": (
        "mlp_fc1_b64",
        "cnn_fc1_b64",
    ),
    "fc_wide_output_nn": (
        "mlp_fc1_hidden256_b64",
        "cnn_fc1_wide_b64",
    ),
}

SUBGROUP_PREFIXES = {
    "conv1_dX": "cnn_conv1_dX_",
    "conv2_dX": "cnn_conv2_dX_",
    "cnn_smallk32": "cnn_fc2_smallk_",
}

BASELINE = {
    "baseline_kernel": "avx2_8x8",
    "baseline_kc": "128",
    "baseline_threads": "4",
    "baseline_pack_m": "256",
    "baseline_pack_n": "256",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the layer-4 regression case list."
    )
    parser.add_argument("--candidates", type=Path, required=True, help="Candidate manifest CSV path.")
    parser.add_argument("--holdout-cases", type=Path, required=True, help="Holdout cases CSV path.")
    parser.add_argument("--sweep", type=Path, required=True, help="Layer-3 sweep CSV path.")
    parser.add_argument("--output", type=Path, required=True, help="Output regression cases CSV path.")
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


def unique_sweep_scenarios(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        out.setdefault(row["scenario"], row)
    return out


def index_holdout_rows(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        unit_id = row["unit_id"]
        if unit_id in out:
            fail(f"duplicate holdout row for unit_id={unit_id}")
        out[unit_id] = row
    return out


def build_family_rows(candidate: dict[str, str], scenario_rows: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    unit_id = candidate["unit_id"]
    sentinel_scenarios = FAMILY_SENTINELS.get(unit_id)
    if sentinel_scenarios is None:
        fail(f"missing family sentinel definition for unit_id={unit_id}")

    out: list[dict[str, str]] = []
    for scenario in sentinel_scenarios:
        row = scenario_rows.get(scenario)
        if row is None:
            fail(f"missing sweep row for scenario={scenario}")
        out.append({
            "unit_id": unit_id,
            "unit_level": candidate["unit_level"],
            "parent_family": candidate["parent_family"],
            "scenario": scenario,
            "m": row["M"],
            "k": row["K"],
            "n": row["N"],
            **BASELINE,
            "comparison_role": "regression",
            "selection_reason": "fixed family sentinel case",
            "enabled": candidate["enabled"],
        })
    return out


def build_subgroup_rows(
    candidate: dict[str, str],
    holdout_row: dict[str, str],
    scenario_rows: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    unit_id = candidate["unit_id"]
    prefix = SUBGROUP_PREFIXES.get(unit_id)
    if prefix is None:
        fail(f"missing subgroup prefix definition for unit_id={unit_id}")
    holdout_scenario = holdout_row["scenario"]
    scenarios = sorted(
        scenario for scenario in scenario_rows
        if scenario.startswith(prefix) and scenario != holdout_scenario
    )
    if not scenarios:
        fail(f"no regression scenarios remain after excluding holdout for unit_id={unit_id}")

    out: list[dict[str, str]] = []
    for scenario in scenarios:
        row = scenario_rows[scenario]
        out.append({
            "unit_id": unit_id,
            "unit_level": candidate["unit_level"],
            "parent_family": candidate["parent_family"],
            "scenario": scenario,
            "m": row["M"],
            "k": row["K"],
            "n": row["N"],
            **BASELINE,
            "comparison_role": "regression",
            "selection_reason": "existing subgroup case excluding holdout scenario",
            "enabled": candidate["enabled"],
        })
    return out


def build_rows(
    candidate_rows: list[dict[str, str]],
    holdout_by_unit: dict[str, dict[str, str]],
    scenario_rows: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for candidate in candidate_rows:
        if candidate["enabled"] != "yes":
            continue
        unit_id = candidate["unit_id"]
        holdout_row = holdout_by_unit.get(unit_id)
        if holdout_row is None:
            fail(f"missing holdout row for unit_id={unit_id}")

        if candidate["unit_level"] == "family":
            out.extend(build_family_rows(candidate, scenario_rows))
        elif candidate["unit_level"] == "subgroup":
            out.extend(build_subgroup_rows(candidate, holdout_row, scenario_rows))
        else:
            fail(f"unsupported unit_level={candidate['unit_level']!r} for unit_id={unit_id}")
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
    validate_input_path(args.sweep, "layer-3 sweep")

    candidate_rows = load_rows(args.candidates, REQUIRED_CANDIDATE_FIELDS, "candidate manifest")
    holdout_rows = load_rows(args.holdout_cases, REQUIRED_HOLDOUT_FIELDS, "holdout cases")
    sweep_rows = load_rows(args.sweep, REQUIRED_SWEEP_FIELDS, "layer-3 sweep")

    holdout_by_unit = index_holdout_rows(holdout_rows)
    scenario_rows = unique_sweep_scenarios(sweep_rows)
    out_rows = build_rows(candidate_rows, holdout_by_unit, scenario_rows)
    write_rows(args.output, out_rows)
    print(f"Wrote {args.output}")
    print(f"rows={len(out_rows)}")


if __name__ == "__main__":
    main()
