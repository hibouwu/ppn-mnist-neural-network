#!/usr/bin/env python3

import csv
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "build"
BENCH = BUILD_DIR / "test_benchmark_large"
OUT_DIR = ROOT / "output" / "ExperienceGEMM"
RAW_CSV = OUT_DIR / "block_size_stability_raw.csv"
SUMMARY_CSV = OUT_DIR / "block_size_stability_summary.csv"
MANIFEST_TXT = OUT_DIR / "block_size_stability_manifest.txt"

CONFIGS = [
    {"matrix_size": 128, "threads": 4, "expected_better": 32},
    {"matrix_size": 256, "threads": 4, "expected_better": 32},
    {"matrix_size": 256, "threads": 8, "expected_better": 32},
    {"matrix_size": 512, "threads": 4, "expected_better": 64},
    {"matrix_size": 512, "threads": 8, "expected_better": 64},
]
BLOCK_SIZES = [32, 64]
RUNS_PER_CONFIG = 5
REPS = 1000
CPUSET = "0-7"

MEAN_RE = re.compile(r"Mean:\s+([0-9.]+)\s+s,\s+StdDev:\s+([0-9.]+)\s+s,\s+Reps:\s+([0-9]+)")


def run(cmd, env):
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def parse_bench_output(text):
    match = MEAN_RE.search(text)
    if not match:
        raise RuntimeError(f"Failed to parse benchmark output:\n{text}")
    mean_s = float(match.group(1))
    std_s = float(match.group(2))
    reps = int(match.group(3))
    return mean_s * 1_000_000.0, std_s * 1_000_000.0, reps


def ensure_benchmark():
    if BENCH.exists():
        return
    subprocess.run(
        ["cmake", "..", "-DENABLE_PROFILE_MATMUL=OFF", "-DCMAKE_BUILD_TYPE=Release"],
        cwd=BUILD_DIR,
        check=True,
    )
    subprocess.run(["make", "-j4", "test_benchmark_large"], cwd=BUILD_DIR, check=True)


def write_manifest():
    lines = [
        "Block-size stability validation",
        f"Benchmark binary: {BENCH}",
        f"Raw CSV: {RAW_CSV}",
        f"Summary CSV: {SUMMARY_CSV}",
        f"CPU affinity: taskset -c {CPUSET}",
        f"Benchmark repetitions per benchmark invocation: {REPS}",
        f"Repeated runs per configuration: {RUNS_PER_CONFIG}",
        "Environment:",
        "  MATMUL_IMPL=omp_blocked",
        "  MATMUL_BLOCK_SIZE=32|64",
        "  OMP_DYNAMIC=false",
        "  OMP_PROC_BIND=true",
        "  OMP_PLACES=cores",
        "  OPENBLAS_NUM_THREADS=1",
        "  MKL_NUM_THREADS=1",
    ]
    MANIFEST_TXT.write_text("\n".join(lines) + "\n", encoding="ascii")


def run_experiments():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_benchmark()
    write_manifest()

    raw_rows = []

    for cfg in CONFIGS:
        size = cfg["matrix_size"]
        threads = cfg["threads"]
        for run_id in range(1, RUNS_PER_CONFIG + 1):
            for block_size in BLOCK_SIZES:
                env = os.environ.copy()
                env.update(
                    {
                        "MATMUL_IMPL": "omp_blocked",
                        "MATMUL_BLOCK_SIZE": str(block_size),
                        "OMP_NUM_THREADS": str(threads),
                        "OMP_DYNAMIC": "false",
                        "OMP_PROC_BIND": "true",
                        "OMP_PLACES": "cores",
                        "OPENBLAS_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                    }
                )
                cmd = [
                    "taskset",
                    "-c",
                    CPUSET,
                    str(BENCH),
                    str(size),
                    str(size),
                    str(size),
                    str(REPS),
                ]
                print(f"Running size={size} threads={threads} bs={block_size} run={run_id}", flush=True)
                output = run(cmd, env)
                time_us, bench_std_us, actual_reps = parse_bench_output(output)
                raw_rows.append(
                    {
                        "matrix_size": size,
                        "threads": threads,
                        "block_size": block_size,
                        "run_id": run_id,
                        "time_us": round(time_us, 2),
                        "bench_stddev_us": round(bench_std_us, 2),
                        "benchmark_reps": actual_reps,
                    }
                )

    with RAW_CSV.open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "matrix_size",
                "threads",
                "block_size",
                "run_id",
                "time_us",
                "bench_stddev_us",
                "benchmark_reps",
            ],
        )
        writer.writeheader()
        writer.writerows(raw_rows)

    return raw_rows


def summarize(raw_rows):
    grouped = {}
    pair_wins = {}

    for row in raw_rows:
        key = (row["matrix_size"], row["threads"], row["block_size"])
        grouped.setdefault(key, []).append(float(row["time_us"]))

    # Pairwise wins by matching run_id
    by_pair = {}
    for row in raw_rows:
        key = (row["matrix_size"], row["threads"], row["run_id"])
        by_pair.setdefault(key, {})[row["block_size"]] = float(row["time_us"])

    for cfg in CONFIGS:
        pair_key = (cfg["matrix_size"], cfg["threads"])
        pair_wins[pair_key] = {32: 0, 64: 0}

    for (size, threads, run_id), result in by_pair.items():
        if 32 not in result or 64 not in result:
            continue
        if result[32] < result[64]:
            pair_wins[(size, threads)][32] += 1
        elif result[64] < result[32]:
            pair_wins[(size, threads)][64] += 1

    summary_rows = []
    for cfg in CONFIGS:
        size = cfg["matrix_size"]
        threads = cfg["threads"]
        mean_by_bs = {}
        for block_size in BLOCK_SIZES:
            vals = grouped[(size, threads, block_size)]
            mean = statistics.mean(vals)
            stddev = statistics.stdev(vals) if len(vals) > 1 else 0.0
            mean_by_bs[block_size] = mean
            cv = (stddev / mean * 100.0) if mean else 0.0
            summary_rows.append(
                {
                    "matrix_size": size,
                    "threads": threads,
                    "block_size": block_size,
                    "mean_time_us": round(mean, 2),
                    "stddev_time_us": round(stddev, 2),
                    "min_time_us": round(min(vals), 2),
                    "max_time_us": round(max(vals), 2),
                    "cv_percent": round(cv, 2),
                    "wins_within_pair": pair_wins[(size, threads)][block_size],
                    "relative_gap_percent": 0.0,  # filled below
                }
            )

        mean32 = mean_by_bs[32]
        mean64 = mean_by_bs[64]
        gap32 = ((mean64 - mean32) / mean64 * 100.0) if mean64 else 0.0
        gap64 = ((mean32 - mean64) / mean32 * 100.0) if mean32 else 0.0
        for row in summary_rows[-2:]:
            if row["block_size"] == 32:
                row["relative_gap_percent"] = round(gap32, 2)
            else:
                row["relative_gap_percent"] = round(gap64, 2)

    with SUMMARY_CSV.open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "matrix_size",
                "threads",
                "block_size",
                "mean_time_us",
                "stddev_time_us",
                "min_time_us",
                "max_time_us",
                "cv_percent",
                "wins_within_pair",
                "relative_gap_percent",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)


def main():
    raw_rows = run_experiments()
    summarize(raw_rows)
    print(f"Saved raw results to {RAW_CSV}")
    print(f"Saved summary to {SUMMARY_CSV}")
    print(f"Saved manifest to {MANIFEST_TXT}")


if __name__ == "__main__":
    main()
