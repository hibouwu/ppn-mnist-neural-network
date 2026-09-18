#!/usr/bin/env python3

import csv
from pathlib import Path

import matplotlib.pyplot as plt


CSV_PATH = Path("output/ExperienceGEMM/pure_microkernel_shapes.csv")
OUT_MAIN_PATH = Path("output/ExperienceGEMM/pure_microkernel_shapes_gflops.png")
OUT_DIAG_PATH = Path("output/ExperienceGEMM/pure_microkernel_shapes_diagnostics.png")


def load_rows(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def to_float(value: str):
    if value in ("", "N/A"):
        return None
    return float(value)


def infer_shape_from_name(kernel_name: str):
    try:
        _, shape = kernel_name.split("_", 1)
        mr_str, nr_str = shape.split("x", 1)
        return float(mr_str), float(nr_str)
    except ValueError:
        return None, None


def compute_derived_metrics(row):
    mr = to_float(row.get("MR", ""))
    nr = to_float(row.get("NR", ""))
    if mr is None or nr is None:
        mr, nr = infer_shape_from_name(row["KernelShape"])
    kc = to_float(row.get("KC", ""))
    inner_iters = to_float(row.get("InnerIters", ""))
    time_ns = to_float(row.get("Time_ns", ""))
    time_std_ns = to_float(row.get("StdDev_ns", ""))
    instructions = to_float(row.get("Instructions", ""))
    instr_std = to_float(row.get("Instr_StdDev", ""))
    cycles = to_float(row.get("Cycles", ""))
    cycles_std = to_float(row.get("Cycles_StdDev", ""))
    l1d_misses = to_float(row.get("L1DMisses", ""))
    l1d_misses_std = to_float(row.get("L1DMisses_StdDev", ""))
    dtlb_misses = to_float(row.get("DTLBMisses", ""))
    dtlb_misses_std = to_float(row.get("DTLBMisses_StdDev", ""))
    reps = to_float(row.get("Reps", ""))
    perf_calls = to_float(row.get("PerfCalls", ""))
    perf_flops = to_float(row.get("PerfFLOPs", ""))

    if mr is None or nr is None or kc is None or inner_iters is None:
        return

    flops_per_call = 2.0 * mr * nr * kc
    timed_calls = inner_iters * reps if reps is not None else inner_iters
    total_flops = flops_per_call * timed_calls
    if perf_calls is None:
        perf_calls = timed_calls
    if perf_flops is None:
        perf_flops = flops_per_call * perf_calls
    row["FLOPsPerCall"] = flops_per_call
    row["TimedCalls"] = timed_calls
    row["TimedFLOPs"] = total_flops
    row["PerfCalls"] = perf_calls
    row["PerfFLOPs"] = perf_flops

    if time_ns not in (None, 0.0):
        row["GFLOPS"] = flops_per_call / time_ns
        row["GFLOPS_StdDev"] = row["GFLOPS"] * (time_std_ns / time_ns) if time_std_ns is not None else None

    if instructions is not None and perf_flops:
        row["InstrPerFlop"] = instructions / perf_flops
        row["InstrPerFlop_StdDev"] = instr_std / perf_flops if instr_std is not None else None

    if cycles is not None and perf_flops:
        row["CyclesPerFlop"] = cycles / perf_flops
        row["CyclesPerFlop_StdDev"] = cycles_std / perf_flops if cycles_std is not None else None

    if l1d_misses is not None and perf_calls:
        row["L1DMissesPerPerfCall"] = l1d_misses / perf_calls
        row["L1DMissesPerPerfCall_StdDev"] = l1d_misses_std / perf_calls if l1d_misses_std is not None else None
        if instructions not in (None, 0.0):
            row["L1DMissesPerKInst"] = l1d_misses * 1000.0 / instructions
            if l1d_misses_std is not None and instr_std is not None and l1d_misses != 0.0 and instructions != 0.0:
                rel = ((l1d_misses_std / l1d_misses) ** 2 + (instr_std / instructions) ** 2) ** 0.5
                row["L1DMissesPerKInst_StdDev"] = row["L1DMissesPerKInst"] * rel

    if dtlb_misses is not None and perf_calls:
        row["DTLBMissesPerPerfCall"] = dtlb_misses / perf_calls
        row["DTLBMissesPerPerfCall_StdDev"] = dtlb_misses_std / perf_calls if dtlb_misses_std is not None else None
        if instructions not in (None, 0.0):
            row["DTLBMissesPerKInst"] = dtlb_misses * 1000.0 / instructions
            if dtlb_misses_std is not None and instr_std is not None and dtlb_misses != 0.0 and instructions != 0.0:
                rel = ((dtlb_misses_std / dtlb_misses) ** 2 + (instr_std / instructions) ** 2) ** 0.5
                row["DTLBMissesPerKInst_StdDev"] = row["DTLBMissesPerKInst"] * rel


def main():
    rows = load_rows(CSV_PATH)
    if not rows:
        raise SystemExit(f"No rows found in {CSV_PATH}")

    for row in rows:
        compute_derived_metrics(row)

    kernels = sorted({row["KernelShape"] for row in rows})
    kcs = sorted({int(row["KC"]) for row in rows})
    reps = sorted({int(row["Reps"]) for row in rows if row.get("Reps")})
    inner_iters = sorted({int(row["InnerIters"]) for row in rows if row.get("InnerIters")})

    colors = plt.cm.tab10.colors

    def plot_metric(ax, metric_key, std_key, metric_label):
        for idx, kernel in enumerate(kernels):
            kernel_rows = [r for r in rows if r["KernelShape"] == kernel]
            kernel_rows.sort(key=lambda r: int(r["KC"]))
            xs = [int(r["KC"]) for r in kernel_rows]
            ys = [to_float(r[metric_key]) for r in kernel_rows]
            errs = [to_float(r[std_key]) for r in kernel_rows]
            points = [(x, y, e) for x, y, e in zip(xs, ys, errs) if y is not None]
            if not points:
                continue
            ax.errorbar(
                [p[0] for p in points],
                [p[1] for p in points],
                yerr=[p[2] for p in points],
                marker="o",
                linewidth=2,
                capsize=4,
                label=kernel,
                color=colors[idx % len(colors)],
            )

        ax.set_title(metric_label)
        ax.set_xlabel("KC")
        ax.set_xticks(kcs)
        ax.grid(True, alpha=0.3)

    subtitle_parts = []
    if reps:
        subtitle_parts.append(f"reps={','.join(map(str, reps))}")
    if inner_iters:
        subtitle_parts.append(f"inner_iters={','.join(map(str, inner_iters))}")
    subtitle = " | ".join(subtitle_parts)

    fig_main, ax_main = plt.subplots(1, 1, figsize=(8, 5), constrained_layout=True)
    plot_metric(ax_main, "GFLOPS", "GFLOPS_StdDev", "Throughput (GFLOPS)")
    ax_main.legend(loc="best")
    main_title = "Pure Micro-kernel Shape Throughput"
    if subtitle:
        main_title += f"\n{subtitle}"
    fig_main.suptitle(main_title, fontsize=14)

    fig_diag, axes_diag = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    diag_metrics = [
        ("CyclesPerFlop", "CyclesPerFlop_StdDev", "Cycles / FLOP"),
        ("InstrPerFlop", "InstrPerFlop_StdDev", "Instructions / FLOP"),
        ("L1DMissesPerKInst", "L1DMissesPerKInst_StdDev", "L1D misses / 1k instr"),
    ]
    for ax, (metric_key, std_key, metric_label) in zip(axes_diag, diag_metrics):
        plot_metric(ax, metric_key, std_key, metric_label)
    diag_title = "Pure Micro-kernel Diagnostics"
    if subtitle:
        diag_title += f"\n{subtitle}"
    fig_diag.suptitle(diag_title, fontsize=14)

    OUT_MAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig_main.savefig(OUT_MAIN_PATH, dpi=180)
    fig_diag.savefig(OUT_DIAG_PATH, dpi=180)
    print(f"Saved plot to {OUT_MAIN_PATH}")
    print(f"Saved plot to {OUT_DIAG_PATH}")


if __name__ == "__main__":
    main()
