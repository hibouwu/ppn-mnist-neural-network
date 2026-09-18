#!/usr/bin/env python3
"""
Produce summary CSVs from screening/rescreen results.

Usage:
    python3 summarize.py omp_blocked       [--phase screening_small|rescreen_large]
    python3 summarize.py omp_blocked_packb [--phase screening_small|rescreen_large]
    python3 summarize.py omp_blocked_packab [--phase screening_small|rescreen_large]
    python3 summarize.py all               [--phase screening_small|rescreen_large]

Reads from: output/ExperienceGEMM/Blocked/<impl>/<phase>/results.csv

Writes to:
    output/ExperienceGEMM/Blocked/<impl>/summary/<phase>_summary.csv
        Per-(size, threads, param_tuple) row with rank_within_size_thread.

    output/ExperienceGEMM/Blocked/<impl>/summary/<phase>_aggregates.csv
        Per-(size, param_tuple) row aggregated across all thread counts:
        mean_time_us_across_threads, best_time_us, best_threads,
        mean_rank_across_threads.
        Used directly by select_candidates.py for top-N candidate selection.
"""

import argparse
import csv
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_BASE = REPO_ROOT / "output" / "ExperienceGEMM" / "Blocked"

IMPLS = ["omp_blocked", "omp_blocked_packb", "omp_blocked_packab"]
PHASES = ["screening_small", "rescreen_large"]


def _param_tuple(impl: str, row: dict) -> str:
    if impl == "omp_blocked_packab":
        return f"Mc={row['pack_m']}_Nc={row['pack_n']}_Kc={row['pack_k']}"
    return f"bs={row['block_size']}"


def _load_valid_rows(src: Path, impl: str) -> list:
    rows = []
    with open(src, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("time_us", "ERR") in ("ERR", ""):
                continue
            try:
                t = float(r["time_us"])
            except (ValueError, KeyError):
                continue
            rows.append({
                "implementation": impl,
                "param_tuple": _param_tuple(impl, r),
                "size": r.get("size", ""),
                "threads": r.get("threads", ""),
                "time_us": t,
                "stddev_us": float(r.get("stddev_us", 0) or 0),
                "reps": r.get("reps", ""),
            })
    return rows


def _write_summary(rows: list, out_csv: Path) -> list:
    """Per-(size, threads, param_tuple) with rank_within_size_thread."""
    rows.sort(key=lambda r: (r["size"], r["threads"], r["time_us"]))
    ranked = []
    for _, group in groupby(rows, key=lambda r: (r["size"], r["threads"])):
        for rank, row in enumerate(group, start=1):
            ranked.append({**row, "rank_within_size_thread": rank})

    ranked.sort(key=lambda r: (int(r["size"]), int(r["threads"]),
                                r["rank_within_size_thread"]))

    fieldnames = ["implementation", "param_tuple", "size", "threads",
                  "time_us", "stddev_us", "reps", "rank_within_size_thread"]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ranked)
    return ranked


def _write_aggregates(ranked: list, out_csv: Path) -> list:
    """Per-(size, param_tuple) aggregated across all thread counts.

    Columns: implementation, param_tuple, size,
             mean_time_us_across_threads, best_time_us, best_threads,
             mean_rank_across_threads
    """
    acc: dict[tuple, dict] = defaultdict(lambda: {
        "times": [], "ranks": [], "impl": "",
        "best_time": float("inf"), "best_threads": "",
    })
    for r in ranked:
        key = (r["size"], r["param_tuple"])
        a = acc[key]
        a["impl"] = r["implementation"]
        a["times"].append(r["time_us"])
        a["ranks"].append(r["rank_within_size_thread"])
        if r["time_us"] < a["best_time"]:
            a["best_time"] = r["time_us"]
            a["best_threads"] = r["threads"]

    agg_rows = []
    for (size, pt), a in sorted(acc.items(), key=lambda x: (int(x[0][0]), x[0][1])):
        agg_rows.append({
            "implementation": a["impl"],
            "param_tuple": pt,
            "size": size,
            "mean_time_us_across_threads": round(sum(a["times"]) / len(a["times"]), 2),
            "best_time_us": round(a["best_time"], 2),
            "best_threads": a["best_threads"],
            "mean_rank_across_threads": round(sum(a["ranks"]) / len(a["ranks"]), 2),
        })

    fieldnames = ["implementation", "param_tuple", "size",
                  "mean_time_us_across_threads", "best_time_us",
                  "best_threads", "mean_rank_across_threads"]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(agg_rows)
    return agg_rows


def summarize_impl(impl: str, phase: str):
    src = OUT_BASE / impl / phase / "results.csv"
    if not src.exists():
        print(f"  [SKIP] {src} not found", file=sys.stderr)
        return

    out_dir = OUT_BASE / impl / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_valid_rows(src, impl)
    if not rows:
        print(f"  [SKIP] {src} has no valid rows", file=sys.stderr)
        return

    summary_csv = out_dir / f"{phase}_summary.csv"
    ranked = _write_summary(rows, summary_csv)
    print(f"  -> {summary_csv}  ({len(ranked)} rows)")

    agg_csv = out_dir / f"{phase}_aggregates.csv"
    agg_rows = _write_aggregates(ranked, agg_csv)
    print(f"  -> {agg_csv}  ({len(agg_rows)} rows)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("impl", choices=IMPLS + ["all"])
    parser.add_argument("--phase", choices=PHASES + ["all"], default="all")
    args = parser.parse_args()

    impls = IMPLS if args.impl == "all" else [args.impl]
    phases = PHASES if args.phase == "all" else [args.phase]

    for impl in impls:
        for phase in phases:
            print(f"Summarizing {impl} / {phase}")
            summarize_impl(impl, phase)


if __name__ == "__main__":
    main()
