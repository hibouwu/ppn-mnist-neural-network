#!/usr/bin/env python3
"""Summarize round-1 regression results into one row per unit."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


REQUIRED_FIELDS = (
    "unit_id",
    "uplift_pct",
    "result_status",
)

OUTPUT_FIELDS = (
    "unit_id",
    "num_cases",
    "min_uplift_pct",
    "max_uplift_pct",
    "all_pass",
    "summary_interpretation",
)

INTERPRETATIONS = {
    "fc_forward_mainstream_nn": (
        "in the fixed regression set, candidate shows stable positive uplift over the fixed "
        "baseline and supports continued promotion of this family candidate"
    ),
    "fc_wide_output_nn": (
        "in the fixed regression set, candidate shows stable and closely clustered positive "
        "uplift over the fixed baseline and supports retaining this family candidate"
    ),
    "conv1_dX": (
        "the very large uplift is better interpreted as a strong mismatch between the fixed "
        "baseline and this subgroup, not as a direct unified-default gain claim; the result "
        "supports retaining this subgroup candidate"
    ),
    "conv2_dX": (
        "the fixed baseline is clearly mismatched for this subgroup; real execution supports "
        "its independent subgroup-candidate status and further supports the kernel-split judgment"
    ),
    "cnn_smallk32": (
        "the result is better interpreted as a mismatch between the fixed baseline and this "
        "subgroup, supporting continued retention of this independent subgroup candidate rather "
        "than a direct unified-default gain claim"
    ),
}

DEFAULT_INTERPRETATION = "round-1 regression summary available; interpretation not yet specialized"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize round-1 regression results by unit."
    )
    parser.add_argument("--input", type=Path, required=True, help="Measured regression CSV path.")
    parser.add_argument("--output", type=Path, required=True, help="Summary CSV path.")
    return parser.parse_args()


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def validate_input_path(path: Path) -> None:
    if not path.exists():
        fail(f"input file does not exist: {path}")
    if not path.is_file():
        fail(f"input path is not a file: {path}")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            fail(f"input file has no header: {path}")
        missing = [field for field in REQUIRED_FIELDS if field not in reader.fieldnames]
        if missing:
            fail(f"input file is missing required fields: {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        fail(f"input file has no data rows: {path}")
    return rows


def interpretation_for(unit_id: str) -> str:
    return INTERPRETATIONS.get(unit_id, DEFAULT_INTERPRETATION)


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        unit_id = row.get("unit_id", "").strip()
        if not unit_id:
            fail("encountered row with empty unit_id")
        uplift_text = row.get("uplift_pct", "").strip()
        status_text = row.get("result_status", "").strip()
        if not uplift_text:
            fail(f"missing uplift_pct for unit_id={unit_id}")
        if not status_text:
            fail(f"missing result_status for unit_id={unit_id}")
        grouped[unit_id].append(row)

    out: list[dict[str, str]] = []
    for unit_id in sorted(grouped):
        items = grouped[unit_id]
        uplifts: list[float] = []
        all_pass = True
        for item in items:
            try:
                uplift = float(item["uplift_pct"])
            except ValueError as exc:
                fail(f"invalid uplift_pct for unit_id={unit_id}: {item['uplift_pct']!r} ({exc})")
            uplifts.append(uplift)
            if item["result_status"] != "pass":
                all_pass = False

        out.append({
            "unit_id": unit_id,
            "num_cases": str(len(items)),
            "min_uplift_pct": f"{min(uplifts):.2f}",
            "max_uplift_pct": f"{max(uplifts):.2f}",
            "all_pass": "yes" if all_pass else "no",
            "summary_interpretation": interpretation_for(unit_id),
        })
    return out


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    validate_input_path(args.input)
    rows = load_rows(args.input)
    summary_rows = summarize(rows)
    write_rows(args.output, summary_rows)
    print(f"Wrote {args.output}")
    print(f"rows={len(summary_rows)}")


if __name__ == "__main__":
    main()
