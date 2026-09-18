#!/usr/bin/env python3
"""Write the fixed dispatch v1 4-point sanity summary CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


OUTPUT_FIELDS = (
    "tag",
    "class",
    "legacy_mean_s",
    "experimental_mean_s",
    "delta_pct",
    "summary_note",
)

SANITY_POINTS = (
    {
        "tag": "conv2_dx_like_hit",
        "class": "hit",
        "legacy_mean_s": 0.000278523336,
        "experimental_mean_s": 0.000239718700,
        "summary_note": "hit case; experimental profile dispatch is directionally better",
    },
    {
        "tag": "smallk32_like_hit",
        "class": "hit",
        "legacy_mean_s": 0.000015169823,
        "experimental_mean_s": 0.000010469982,
        "summary_note": "hit case; experimental profile dispatch is directionally better",
    },
    {
        "tag": "conv1_dx_nonhit",
        "class": "non_hit",
        "legacy_mean_s": 0.000351863703,
        "experimental_mean_s": 0.000347831852,
        "summary_note": "non-hit guard case; no meaningful directional regression observed in this minimal sanity check",
    },
    {
        "tag": "mainstream_fc_nonhit",
        "class": "non_hit",
        "legacy_mean_s": 0.000470569299,
        "experimental_mean_s": 0.000475051893,
        "summary_note": "non-hit guard case; slight slowdown observed, but no clear directional regression in this minimal sanity check",
    },
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_output = (
        script_dir.parent.parent
        / "output"
        / "regression"
        / "gotoblas_nn_dispatch_v1_sanity_summary.csv"
    )
    parser = argparse.ArgumentParser(description="Write dispatch v1 sanity summary CSV.")
    parser.add_argument("--output", type=Path, default=default_output, help="Output CSV path.")
    return parser.parse_args()


def delta_pct(legacy_mean_s: float, experimental_mean_s: float) -> str:
    delta = ((legacy_mean_s - experimental_mean_s) / legacy_mean_s) * 100.0
    return f"{delta:.2f}"


def build_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for point in SANITY_POINTS:
        rows.append({
            "tag": point["tag"],
            "class": point["class"],
            "legacy_mean_s": f"{point['legacy_mean_s']:.12f}",
            "experimental_mean_s": f"{point['experimental_mean_s']:.12f}",
            "delta_pct": delta_pct(point["legacy_mean_s"], point["experimental_mean_s"]),
            "summary_note": point["summary_note"],
        })
    return rows


def main() -> None:
    args = parse_args()
    rows = build_rows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")
    print(f"rows={len(rows)}")


if __name__ == "__main__":
    main()
