#!/usr/bin/env python3
"""Build the layer-4 candidate manifest from unified recommendations."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path


TARGET_UNITS = (
    "fc_forward_mainstream_nn",
    "fc_wide_output_nn",
    "conv1_dX",
    "conv2_dX",
    "cnn_smallk32",
)

REQUIRED_FIELDS = (
    "unit_id",
    "unit_level",
    "parent_family",
    "rank",
    "kernel",
    "kc",
    "threads",
    "default_status",
    "dispatch_status",
    "evidence_blockers",
    "decision_note",
)

OUTPUT_FIELDS = (
    "unit_id",
    "unit_level",
    "parent_family",
    "candidate_id",
    "kernel",
    "kc",
    "threads",
    "pack_m",
    "pack_n",
    "source_table",
    "source_rank",
    "decision_status",
    "dispatch_status",
    "blockers",
    "note",
    "enabled",
)

PACK_BLOCK_RE = re.compile(r"^(?P<pack_m>\d+)x(?P<pack_n>\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the layer-4 candidate manifest from unified recommendations."
    )
    parser.add_argument(
        "--unified-recommendations",
        type=Path,
        required=True,
        help="Path to gotoblas_nn_unified_recommendations.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path for gotoblas_nn_candidate_manifest.csv",
    )
    return parser.parse_args()


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def validate_input_path(path: Path) -> None:
    if not path.exists():
        fail(f"input file does not exist: {path}")
    if not path.is_file():
        fail(f"input path is not a file: {path}")


def parse_pack_block(pack_block: str) -> tuple[str, str]:
    match = PACK_BLOCK_RE.fullmatch(pack_block.strip())
    if match is None:
        fail(f"invalid pack_block format: {pack_block!r}")
    return match.group("pack_m"), match.group("pack_n")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            fail(f"input file has no header: {path}")
        missing = [field for field in REQUIRED_FIELDS if field not in reader.fieldnames]
        if missing:
            fail(f"input file is missing required fields: {', '.join(missing)}")
        return list(reader)


def get_pack_fields(row: dict[str, str]) -> tuple[str, str]:
    pack_m = row.get("pack_m", "").strip()
    pack_n = row.get("pack_n", "").strip()
    if pack_m and pack_n:
        return pack_m, pack_n
    pack_block = row.get("pack_block", "")
    if not pack_block:
        fail(f"missing pack_m/pack_n and pack_block for unit_id={row.get('unit_id', '')}")
    return parse_pack_block(pack_block)


def get_preferred(row: dict[str, str], new_field: str, old_field: str) -> str:
    value = row.get(new_field, "").strip()
    if value:
        return value
    return row.get(old_field, "").strip()


def build_manifest_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["rank"] != "1":
            continue
        unit_id = row["unit_id"]
        if unit_id not in TARGET_UNITS:
            continue
        if unit_id in selected:
            fail(f"duplicate rank-1 candidate found for unit_id={unit_id}")
        pack_m, pack_n = get_pack_fields(row)
        selected[unit_id] = {
            "unit_id": unit_id,
            "unit_level": row["unit_level"],
            "parent_family": row["parent_family"],
            "candidate_id": f"{unit_id}__r{row['rank']}",
            "kernel": row["kernel"],
            "kc": row["kc"],
            "threads": row["threads"],
            "pack_m": pack_m,
            "pack_n": pack_n,
            "source_table": "gotoblas_nn_unified_recommendations.csv",
            "source_rank": row["rank"],
            "decision_status": get_preferred(row, "decision_status", "default_status"),
            "dispatch_status": row["dispatch_status"],
            "blockers": get_preferred(row, "blockers", "evidence_blockers"),
            "note": get_preferred(row, "note", "decision_note"),
            "enabled": "yes",
        }

    missing_units = [unit_id for unit_id in TARGET_UNITS if unit_id not in selected]
    if missing_units:
        fail(f"missing target rank-1 objects: {', '.join(missing_units)}")

    return [selected[unit_id] for unit_id in TARGET_UNITS]


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    validate_input_path(args.unified_recommendations)
    rows = load_rows(args.unified_recommendations)
    manifest_rows = build_manifest_rows(rows)
    write_rows(args.output, manifest_rows)
    print(f"Wrote {args.output}")
    print(f"rows={len(manifest_rows)}")


if __name__ == "__main__":
    main()
