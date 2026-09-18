#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def geometric_mean(values: list[float]) -> float:
    if not values or any(v <= 0.0 for v in values):
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def family_baseline_rows(
    rows: list[dict[str, str]],
    kernel: str,
    kc: str,
    threads: str,
    pack_m: str,
    pack_n: str,
) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if row["kernel"] == kernel
        and row["kc"] == kc
        and row["threads"] == threads
        and row["pack_m"] == pack_m
        and row["pack_n"] == pack_n
    ]


def slice_param_rows(
    rows: list[dict[str, str]],
    param: str,
    kernel: str,
    kc: str,
    threads: str,
    pack_m: str,
    pack_n: str,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for row in rows:
        if param != "kernel" and row["kernel"] != kernel:
            continue
        if param != "kc" and row["kc"] != kc:
            continue
        if param != "threads" and row["threads"] != threads:
            continue
        if param != "pack_m" and row["pack_m"] != pack_m:
            continue
        if param != "pack_n" and row["pack_n"] != pack_n:
            continue
        out.append(row)
    return out


def summarize_param(
    rows: list[dict[str, str]],
    family_id: str,
    param: str,
    baseline_value: str,
    baseline_geomean: float,
    strong_threshold_pct: float,
    weak_threshold_pct: float,
) -> dict[str, str] | None:
    by_value: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_value[row[param]].append(row)
    if not by_value:
        return None

    value_scores: list[tuple[str, float]] = []
    scenario_best: dict[str, tuple[str, float]] = {}

    for value, items in sorted(by_value.items()):
        gflops = [float(item["gflops"]) for item in items]
        geomean = geometric_mean(gflops)
        value_scores.append((value, geomean))
        for item in items:
            scenario = item["scenario"]
            score = float(item["gflops"])
            current = scenario_best.get(scenario)
            if current is None or score > current[1]:
                scenario_best[scenario] = (value, score)

    best_value, best_geomean = max(value_scores, key=lambda item: item[1])
    uplift_pct = ((best_geomean / baseline_geomean) - 1.0) * 100.0 if baseline_geomean > 0.0 else 0.0
    winning_values = sorted({value for value, _ in scenario_best.values()})
    shape_split_risk = "yes" if len(winning_values) > 1 else "no"

    if uplift_pct >= strong_threshold_pct:
        sensitivity = "strong"
    elif uplift_pct < weak_threshold_pct:
        sensitivity = "weak"
    else:
        sensitivity = "borderline"

    return {
        "family_id": family_id,
        "parameter": param,
        "baseline_value": baseline_value,
        "best_value": best_value,
        "baseline_gflops_geomean": f"{baseline_geomean:.4f}",
        "best_gflops_geomean": f"{best_geomean:.4f}",
        "uplift_pct": f"{uplift_pct:.2f}",
        "candidate_values": ";".join(value for value, _ in value_scores),
        "winning_values_by_scenario": ";".join(winning_values),
        "shape_split_risk": shape_split_risk,
        "sensitivity": sensitivity,
        "enter_next_round": "yes" if uplift_pct >= strong_threshold_pct else "no",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze family-level parameter sensitivity from sweep CSV.")
    parser.add_argument("--input", type=Path, required=True, help="Sweep CSV path.")
    parser.add_argument("--output", type=Path, required=True, help="Output sensitivity CSV path.")
    parser.add_argument("--baseline-kernel", default="avx2_8x8")
    parser.add_argument("--baseline-kc", default="128")
    parser.add_argument("--baseline-threads", default="4")
    parser.add_argument("--baseline-pack-m", default="256")
    parser.add_argument("--baseline-pack-n", default="256")
    parser.add_argument("--strong-threshold-pct", type=float, default=10.0)
    parser.add_argument("--weak-threshold-pct", type=float, default=5.0)
    args = parser.parse_args()

    rows = load_rows(args.input)
    by_family: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_family[row["family_id"]].append(row)

    out_rows: list[dict[str, str]] = []
    for family_id, family_rows in sorted(by_family.items()):
        baseline_rows = family_baseline_rows(
            family_rows,
            kernel=args.baseline_kernel,
            kc=args.baseline_kc,
            threads=args.baseline_threads,
            pack_m=args.baseline_pack_m,
            pack_n=args.baseline_pack_n,
        )
        if not baseline_rows:
            continue
        baseline_geomean = geometric_mean([float(row["gflops"]) for row in baseline_rows])
        for param, baseline_value in [
            ("kernel", args.baseline_kernel),
            ("kc", args.baseline_kc),
            ("threads", args.baseline_threads),
            ("pack_m", args.baseline_pack_m),
            ("pack_n", args.baseline_pack_n),
        ]:
            param_rows = slice_param_rows(
                family_rows,
                param=param,
                kernel=args.baseline_kernel,
                kc=args.baseline_kc,
                threads=args.baseline_threads,
                pack_m=args.baseline_pack_m,
                pack_n=args.baseline_pack_n,
            )
            summary = summarize_param(
                param_rows,
                family_id=family_id,
                param=param,
                baseline_value=baseline_value,
                baseline_geomean=baseline_geomean,
                strong_threshold_pct=args.strong_threshold_pct,
                weak_threshold_pct=args.weak_threshold_pct,
            )
            if summary is not None:
                out_rows.append(summary)

    fieldnames = [
        "family_id",
        "parameter",
        "baseline_value",
        "best_value",
        "baseline_gflops_geomean",
        "best_gflops_geomean",
        "uplift_pct",
        "candidate_values",
        "winning_values_by_scenario",
        "shape_split_risk",
        "sensitivity",
        "enter_next_round",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
