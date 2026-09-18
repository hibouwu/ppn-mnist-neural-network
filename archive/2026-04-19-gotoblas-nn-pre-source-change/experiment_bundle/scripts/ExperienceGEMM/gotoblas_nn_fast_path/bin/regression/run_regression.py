#!/usr/bin/env python3
"""Run candidate-vs-baseline regression benchmarks or print the commands."""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path


WARNING_THRESHOLD_PCT = 10.0
FAIL_THRESHOLD_PCT = 20.0
COMPARISON_MODE = "candidate_vs_fixed_baseline"
RESULT_PASS = "pass"
RESULT_WARNING = "warning"
RESULT_FAIL = "fail"
RESULT_PLANNED = "planned"
RESULT_ERROR = "error"
BENCHMARK_RE = re.compile(
    r"Mean: (?P<mean>[0-9.]+) s, StdDev: (?P<stddev>[0-9.]+) s, Reps: (?P<reps>[0-9]+)"
)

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
    "enabled",
)

REQUIRED_REGRESSION_FIELDS = (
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

OUTPUT_FIELDS = (
    "unit_id",
    "unit_level",
    "parent_family",
    "candidate_id",
    "scenario",
    "validation_role",
    "m",
    "k",
    "n",
    "candidate_kernel",
    "candidate_kc",
    "candidate_threads",
    "candidate_pack_m",
    "candidate_pack_n",
    "baseline_kernel",
    "baseline_kc",
    "baseline_threads",
    "baseline_pack_m",
    "baseline_pack_n",
    "comparison_mode",
    "warning_threshold_pct",
    "fail_threshold_pct",
    "repetitions",
    "use_taskset",
    "core_range",
    "omp_proc_bind",
    "omp_places",
    "candidate_time_s",
    "candidate_stddev_s",
    "candidate_reps_done",
    "candidate_gflops",
    "baseline_time_s",
    "baseline_stddev_s",
    "baseline_reps_done",
    "baseline_gflops",
    "uplift_pct",
    "time_change_pct",
    "result_status",
    "candidate_command",
    "baseline_command",
    "note",
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    root_dir = script_dir.parent.parent
    repo_root = root_dir.parent.parent.parent

    parser = argparse.ArgumentParser(
        description="Run candidate-vs-baseline regression benchmarks."
    )
    parser.add_argument("--candidates", type=Path, required=True, help="Candidate manifest CSV path.")
    parser.add_argument("--regression-cases", type=Path, required=True, help="Regression cases CSV path.")
    parser.add_argument("--output", type=Path, required=True, help="Output regression CSV path.")
    parser.add_argument(
        "--bench-bin",
        type=Path,
        default=repo_root / "build" / "test_benchmark_large",
        help="Benchmark binary path.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=int(os.environ.get("REGRESSION_REPEATS", "5")),
        help="Benchmark repetitions for both candidate and baseline runs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of regression rows to process.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands and emit planned rows without executing benchmarks.",
    )
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Alias of --dry-run.",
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


def row_validation_role(row: dict[str, str]) -> str:
    return row.get("validation_role", "").strip() or row.get("comparison_role", "").strip()


def index_candidates(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["enabled"] != "yes":
            continue
        unit_id = row["unit_id"]
        if unit_id in out:
            fail(f"duplicate candidate row for unit_id={unit_id}")
        out[unit_id] = row
    return out


def get_execution_env() -> dict[str, str]:
    use_taskset = os.environ.get("USE_TASKSET", "false").lower()
    core_range = os.environ.get("CORE_RANGE", "0-7")
    omp_proc_bind = os.environ.get(
        "OMP_PROC_BIND",
        os.environ.get("OMP_PROC_BIND_DEFAULT", "true"),
    )
    omp_places = os.environ.get(
        "OMP_PLACES",
        os.environ.get("OMP_PLACES_DEFAULT", "cores"),
    )
    return {
        "use_taskset": use_taskset,
        "core_range": core_range,
        "omp_proc_bind": omp_proc_bind,
        "omp_places": omp_places,
    }


def build_command(
    bench_bin: Path,
    row: dict[str, str],
    kernel: str,
    kc: str,
    threads: str,
    pack_m: str,
    pack_n: str,
    repetitions: int,
    exec_env: dict[str, str],
) -> tuple[list[str], dict[str, str]]:
    child_env = os.environ.copy()
    child_env["MATMUL_IMPL"] = "omp_gotoblas_avx2"
    child_env["MATMUL_GOTO_KERNEL"] = kernel
    child_env["MATMUL_PACK_M"] = pack_m
    child_env["MATMUL_PACK_N"] = pack_n
    child_env["MATMUL_PACK_K"] = kc
    child_env["OMP_NUM_THREADS"] = threads
    child_env["OMP_PROC_BIND"] = exec_env["omp_proc_bind"]
    child_env["OMP_PLACES"] = exec_env["omp_places"]

    cmd = [str(bench_bin), row["m"], row["k"], row["n"], str(repetitions)]
    if exec_env["use_taskset"] == "true" and shutil_which("taskset") is not None:
        cmd = ["taskset", "-c", exec_env["core_range"], *cmd]
    return cmd, child_env


def shutil_which(program: str) -> str | None:
    for path_dir in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(path_dir) / program
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def command_to_string(cmd: list[str], env: dict[str, str]) -> str:
    env_prefix = [
        f"{key}={shlex.quote(env[key])}"
        for key in (
            "MATMUL_IMPL",
            "MATMUL_GOTO_KERNEL",
            "MATMUL_PACK_M",
            "MATMUL_PACK_N",
            "MATMUL_PACK_K",
            "OMP_NUM_THREADS",
            "OMP_PROC_BIND",
            "OMP_PLACES",
        )
    ]
    return " ".join([*env_prefix, *[shlex.quote(part) for part in cmd]])


def parse_benchmark_output(output: str) -> tuple[float, float, int]:
    match = BENCHMARK_RE.search(output)
    if match is None:
        fail(f"failed to parse benchmark output:\n{output}")
    return (
        float(match.group("mean")),
        float(match.group("stddev")),
        int(match.group("reps")),
    )


def gflops_for_shape(m: str, k: str, n: str, mean_s: float) -> float:
    if mean_s <= 0.0:
        return 0.0
    return (2.0 * float(m) * float(k) * float(n)) / mean_s / 1e9


def classify_result(
    candidate_time_s: float,
    baseline_time_s: float,
    candidate_gflops: float,
    baseline_gflops: float,
) -> tuple[float, float, str]:
    uplift_pct = 0.0
    if baseline_gflops > 0.0:
        uplift_pct = ((candidate_gflops / baseline_gflops) - 1.0) * 100.0

    time_change_pct = 0.0
    if baseline_time_s > 0.0:
        time_change_pct = ((candidate_time_s / baseline_time_s) - 1.0) * 100.0

    gflops_drop_pct = max(0.0, -uplift_pct)
    time_increase_pct = max(0.0, time_change_pct)

    if gflops_drop_pct > FAIL_THRESHOLD_PCT or time_increase_pct > FAIL_THRESHOLD_PCT:
        status = RESULT_FAIL
    elif gflops_drop_pct > WARNING_THRESHOLD_PCT or time_increase_pct > WARNING_THRESHOLD_PCT:
        status = RESULT_WARNING
    else:
        status = RESULT_PASS
    return uplift_pct, time_change_pct, status


def execute_benchmark(cmd: list[str], env: dict[str, str]) -> tuple[float, float, int, float]:
    proc = subprocess.run(
        cmd,
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    mean_s, stddev_s, reps_done = parse_benchmark_output(proc.stdout + "\n" + proc.stderr)
    gflops = gflops_for_shape(cmd[-4], cmd[-3], cmd[-2], mean_s)
    return mean_s, stddev_s, reps_done, gflops


def build_output_rows(
    candidate_by_unit: dict[str, dict[str, str]],
    regression_rows: list[dict[str, str]],
    bench_bin: Path,
    repetitions: int,
    exec_env: dict[str, str],
    execute: bool,
    limit: int | None,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen_units: set[str] = set()
    processed = 0

    for row in regression_rows:
        if row["enabled"] != "yes":
            continue
        if limit is not None and processed >= limit:
            break

        unit_id = row["unit_id"]
        candidate = candidate_by_unit.get(unit_id)
        if candidate is None:
            fail(f"missing candidate row for unit_id={unit_id}")
        if row["unit_level"] != candidate["unit_level"]:
            fail(f"unit_level mismatch for unit_id={unit_id}")
        if row["parent_family"] != candidate["parent_family"]:
            fail(f"parent_family mismatch for unit_id={unit_id}")

        seen_units.add(unit_id)
        processed += 1

        cand_cmd, cand_env = build_command(
            bench_bin=bench_bin,
            row=row,
            kernel=candidate["kernel"],
            kc=candidate["kc"],
            threads=candidate["threads"],
            pack_m=candidate["pack_m"],
            pack_n=candidate["pack_n"],
            repetitions=repetitions,
            exec_env=exec_env,
        )
        base_cmd, base_env = build_command(
            bench_bin=bench_bin,
            row=row,
            kernel=row["baseline_kernel"],
            kc=row["baseline_kc"],
            threads=row["baseline_threads"],
            pack_m=row["baseline_pack_m"],
            pack_n=row["baseline_pack_n"],
            repetitions=repetitions,
            exec_env=exec_env,
        )

        cand_cmd_str = command_to_string(cand_cmd, cand_env)
        base_cmd_str = command_to_string(base_cmd, base_env)
        print(f"[candidate] {cand_cmd_str}")
        print(f"[baseline ] {base_cmd_str}")

        candidate_time_s = ""
        candidate_stddev_s = ""
        candidate_reps_done = ""
        candidate_gflops = ""
        baseline_time_s = ""
        baseline_stddev_s = ""
        baseline_reps_done = ""
        baseline_gflops = ""
        uplift_pct = ""
        time_change_pct = ""
        result_status = RESULT_PLANNED if not execute else RESULT_ERROR
        note_parts = [row["selection_reason"]]
        validation_role = row_validation_role(row)
        if validation_role:
            note_parts.append(f"validation_role={validation_role}")

        if execute:
            cand_mean, cand_std, cand_reps, cand_gflops = execute_benchmark(cand_cmd, cand_env)
            base_mean, base_std, base_reps, base_gflops = execute_benchmark(base_cmd, base_env)

            uplift_value, time_change_value, result_status = classify_result(
                candidate_time_s=cand_mean,
                baseline_time_s=base_mean,
                candidate_gflops=cand_gflops,
                baseline_gflops=base_gflops,
            )

            candidate_time_s = f"{cand_mean:.12f}"
            candidate_stddev_s = f"{cand_std:.12f}"
            candidate_reps_done = str(cand_reps)
            candidate_gflops = f"{cand_gflops:.4f}"
            baseline_time_s = f"{base_mean:.12f}"
            baseline_stddev_s = f"{base_std:.12f}"
            baseline_reps_done = str(base_reps)
            baseline_gflops = f"{base_gflops:.4f}"
            uplift_pct = f"{uplift_value:.2f}"
            time_change_pct = f"{time_change_value:.2f}"
            note_parts.append(
                f"candidate threads override external OMP_NUM_THREADS; exec env uses "
                f"OMP_PROC_BIND={exec_env['omp_proc_bind']} OMP_PLACES={exec_env['omp_places']}"
            )
        else:
            note_parts.append("dry-run only; benchmark not executed")

        out.append({
            "unit_id": unit_id,
            "unit_level": candidate["unit_level"],
            "parent_family": candidate["parent_family"],
            "candidate_id": candidate["candidate_id"],
            "scenario": row["scenario"],
            "validation_role": validation_role,
            "m": row["m"],
            "k": row["k"],
            "n": row["n"],
            "candidate_kernel": candidate["kernel"],
            "candidate_kc": candidate["kc"],
            "candidate_threads": candidate["threads"],
            "candidate_pack_m": candidate["pack_m"],
            "candidate_pack_n": candidate["pack_n"],
            "baseline_kernel": row["baseline_kernel"],
            "baseline_kc": row["baseline_kc"],
            "baseline_threads": row["baseline_threads"],
            "baseline_pack_m": row["baseline_pack_m"],
            "baseline_pack_n": row["baseline_pack_n"],
            "comparison_mode": COMPARISON_MODE,
            "warning_threshold_pct": f"{WARNING_THRESHOLD_PCT:.0f}",
            "fail_threshold_pct": f"{FAIL_THRESHOLD_PCT:.0f}",
            "repetitions": str(repetitions),
            "use_taskset": exec_env["use_taskset"],
            "core_range": exec_env["core_range"],
            "omp_proc_bind": exec_env["omp_proc_bind"],
            "omp_places": exec_env["omp_places"],
            "candidate_time_s": candidate_time_s,
            "candidate_stddev_s": candidate_stddev_s,
            "candidate_reps_done": candidate_reps_done,
            "candidate_gflops": candidate_gflops,
            "baseline_time_s": baseline_time_s,
            "baseline_stddev_s": baseline_stddev_s,
            "baseline_reps_done": baseline_reps_done,
            "baseline_gflops": baseline_gflops,
            "uplift_pct": uplift_pct,
            "time_change_pct": time_change_pct,
            "result_status": result_status,
            "candidate_command": cand_cmd_str,
            "baseline_command": base_cmd_str,
            "note": "; ".join(note_parts),
        })

    if limit is None:
        missing_units = sorted(set(candidate_by_unit) - seen_units)
        if missing_units:
            fail(f"candidates without regression cases: {', '.join(missing_units)}")
    return out


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    execute = not (args.dry_run or args.print_only)

    validate_input_path(args.candidates, "candidate manifest")
    validate_input_path(args.regression_cases, "regression cases")
    if execute:
        validate_input_path(args.bench_bin, "benchmark binary")

    candidate_rows = load_rows(args.candidates, REQUIRED_CANDIDATE_FIELDS, "candidate manifest")
    regression_rows = load_rows(args.regression_cases, REQUIRED_REGRESSION_FIELDS, "regression cases")
    candidate_by_unit = index_candidates(candidate_rows)
    exec_env = get_execution_env()
    out_rows = build_output_rows(
        candidate_by_unit=candidate_by_unit,
        regression_rows=regression_rows,
        bench_bin=args.bench_bin,
        repetitions=args.repetitions,
        exec_env=exec_env,
        execute=execute,
        limit=args.limit,
    )
    write_rows(args.output, out_rows)
    print(f"Wrote {args.output}")
    print(f"rows={len(out_rows)}")


if __name__ == "__main__":
    main()
