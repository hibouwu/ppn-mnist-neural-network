#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def geometric_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    if any(v <= 0.0 for v in values):
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = q * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["family_id"],
            row["kernel"],
            row["kc"],
            row["threads"],
            f'{row["pack_m"]}x{row["pack_n"]}',
        )
        grouped[key].append(row)

    summaries: list[dict[str, Any]] = []
    for key, items in grouped.items():
        family_id, kernel, kc, threads, pack_block = key
        gflops_values = [float(item["gflops"]) for item in items]
        time_values = [float(item["time_s"]) for item in items]
        scenarios = sorted({item["scenario"] for item in items})
        scenario_count = len(scenarios)
        total_rows = len(items)
        max_gflops = max(gflops_values) if gflops_values else 0.0
        min_gflops = min(gflops_values) if gflops_values else 0.0
        geomean = geometric_mean(gflops_values)
        p20 = percentile(gflops_values, 0.20)
        median_time = percentile(time_values, 0.50)
        ratio = max_gflops / min_gflops if min_gflops > 0.0 else float("inf")
        shape_split_risk = "yes" if ratio > 1.20 else "no"
        summaries.append(
            {
                "family_id": family_id,
                "kernel": kernel,
                "kc": kc,
                "threads": threads,
                "pack_block": pack_block,
                "scenario_count": scenario_count,
                "row_count": total_rows,
                "gflops_geomean": f"{geomean:.4f}",
                "gflops_p20": f"{p20:.4f}",
                "time_s_median": f"{median_time:.9f}",
                "gflops_max": f"{max_gflops:.4f}",
                "gflops_min": f"{min_gflops:.4f}",
                "shape_split_risk": shape_split_risk,
                "scenarios": ";".join(scenarios),
            }
        )

    summaries.sort(
        key=lambda row: (
            row["family_id"],
            -float(row["gflops_geomean"]),
            -float(row["gflops_p20"]),
            float(row["time_s_median"]),
        )
    )
    return summaries


def top_configs(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    per_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in summaries:
        per_family[row["family_id"]].append(row)

    top_rows: list[dict[str, Any]] = []
    for family_id, items in per_family.items():
        ranked = sorted(
            items,
            key=lambda row: (
                -float(row["gflops_geomean"]),
                -float(row["gflops_p20"]),
                float(row["time_s_median"]),
            ),
        )
        for index, row in enumerate(ranked[:3], start=1):
            out = dict(row)
            out["rank"] = index
            top_rows.append(out)
    return top_rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    root_dir = script_dir.parent.parent
    parser = argparse.ArgumentParser(description="Summarize GotoBLAS NN family sweep CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=root_dir / "output" / "sweep" / "gotoblas_nn_family_sweep.csv",
        help="Sweep CSV path.",
    )
    parser.add_argument(
        "--recommendations",
        type=Path,
        default=root_dir / "output" / "sweep" / "gotoblas_nn_family_recommendations.csv",
        help="Aggregated recommendation CSV path.",
    )
    parser.add_argument(
        "--top-configs",
        type=Path,
        default=root_dir / "output" / "sweep" / "gotoblas_nn_family_top_configs.csv",
        help="Top-config CSV path.",
    )
    parser.add_argument(
        "--coverage-audit",
        type=Path,
        default=None,
        help="Optional coverage-audit CSV from audit_sensitivity.py. "
             "When provided, merges subgroup_split_risk into recommendations.",
    )
    args = parser.parse_args()

    rows = load_rows(args.input)
    if not rows:
        raise SystemExit(f"no rows in {args.input}")

    summaries = summarize(rows)
    top_rows = top_configs(summaries)

    # Merge coverage audit if available
    coverage_lookup: dict[str, dict[str, Any]] = {}
    if args.coverage_audit is not None and args.coverage_audit.exists():
        coverage_rows = load_rows(args.coverage_audit)
        coverage_lookup = {r["family_id"]: r for r in coverage_rows}
    for row in summaries:
        cov = coverage_lookup.get(row["family_id"], {})
        row["subgroup_split_risk"] = cov.get("subgroup_split_risk", "")
        row["split_parameters"] = cov.get("split_parameters", "")
    for row in top_rows:
        cov = coverage_lookup.get(row["family_id"], {})
        row["subgroup_split_risk"] = cov.get("subgroup_split_risk", "")
        row["split_parameters"] = cov.get("split_parameters", "")

    summary_fields = [
        "family_id",
        "kernel",
        "kc",
        "threads",
        "pack_block",
        "scenario_count",
        "row_count",
        "gflops_geomean",
        "gflops_p20",
        "time_s_median",
        "gflops_max",
        "gflops_min",
        "shape_split_risk",
        "subgroup_split_risk",
        "split_parameters",
        "scenarios",
    ]
    top_fields = ["family_id", "rank"] + summary_fields[1:]

    write_csv(args.recommendations, summaries, summary_fields)
    write_csv(args.top_configs, top_rows, top_fields)

    print(f"Wrote {args.recommendations}")
    print(f"Wrote {args.top_configs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
