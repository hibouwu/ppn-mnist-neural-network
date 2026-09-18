#!/usr/bin/env python3

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


CSV_PATH = Path("output/ExperienceGEMM/gotoblas_avx2_kc_sweep.csv")
MAIN_OUT_PATH = Path("output/ExperienceGEMM/gotoblas_avx2_main_comparison.png")
KC_OUT_PATH = Path("output/ExperienceGEMM/gotoblas_avx2_kc_sensitivity.png")
TIME_OUT_PATH = Path("output/ExperienceGEMM/gotoblas_avx2_time_strong_scaling.png")
RATIO_OUT_PATH = Path("output/ExperienceGEMM/gotoblas_avx2_time_ratio_8x8_over_4x16.png")
PREFERRED_THREADS = [1, 2, 4, 8]
MAIN_COMPARISON_KC = 128
ERROR_BAR_SCALE = 0.1


def load_rows(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def to_float(value: str):
    if value in ("", "N/A"):
        return None
    return float(value)


def gflops_std(row):
    gflops = to_float(row["GFLOPS"])
    time_us = to_float(row["Time_us"])
    std_us = to_float(row["StdDev_us"])
    if gflops is None or time_us in (None, 0.0) or std_us is None:
        return None
    return ERROR_BAR_SCALE * gflops * std_us / time_us


def scaled_time_std(row):
    std_us = to_float(row["StdDev_us"])
    if std_us is None:
        return None
    return ERROR_BAR_SCALE * std_us


def grouped_by(rows, key_fn):
    out = {}
    for row in rows:
        out.setdefault(key_fn(row), []).append(row)
    return out


def thread_axis(rows):
    available = {int(row["Threads"]) for row in rows}
    ordered_threads = [thread for thread in PREFERRED_THREADS if thread in available]
    if not ordered_threads:
        ordered_threads = sorted(available)
    positions = {thread: idx for idx, thread in enumerate(ordered_threads)}
    return ordered_threads, positions


def rows_by_size_threads_kernel(rows):
    indexed = {}
    for row in rows:
        key = (int(row["Size"]), int(row["Threads"]), row["KernelShape"])
        indexed[key] = row
    return indexed


def main():
    rows = load_rows(CSV_PATH)
    if not rows:
        raise SystemExit(f"No rows found in {CSV_PATH}")

    sizes = sorted({int(row["Size"]) for row in rows})
    threads_list, thread_positions = thread_axis(rows)
    kernels = sorted({row["KernelShape"] for row in rows})
    kcs = sorted({int(row["KC"]) for row in rows})

    colors = {"avx2_4x16": "#1f77b4", "avx2_8x8": "#ff7f0e"}
    linestyles = {128: "-", 192: "--", 256: ":"}

    # Figure 1: main comparison at a fixed KC to isolate thread scaling vs kernel choice.
    fig, axes = plt.subplots(
        1,
        len(sizes),
        figsize=(4.8 * len(sizes), 4.2),
        constrained_layout=True,
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    best_rows = []
    for size in sizes:
        for threads in threads_list:
            panel_rows = [
                row for row in rows
                if int(row["Size"]) == size
                and int(row["Threads"]) == threads
                and int(row["KC"]) == MAIN_COMPARISON_KC
            ]
            for kernel in kernels:
                kernel_rows = [row for row in panel_rows if row["KernelShape"] == kernel]
                if not kernel_rows:
                    continue
                best_rows.append(kernel_rows[0])

    all_gflops = [to_float(row["GFLOPS"]) for row in best_rows if to_float(row["GFLOPS"]) is not None]
    y_min = min(all_gflops) * 0.98
    y_max = max(all_gflops) * 1.02

    for c, size in enumerate(sizes):
        ax = axes[0][c]
        panel_rows = [row for row in best_rows if int(row["Size"]) == size]
        grouped = grouped_by(panel_rows, lambda row: row["KernelShape"])
        for kernel in kernels:
            kernel_rows = sorted(grouped.get(kernel, []), key=lambda row: int(row["Threads"]))
            xs = [thread_positions[int(row["Threads"])] for row in kernel_rows if int(row["Threads"]) in thread_positions]
            ys = [to_float(row["GFLOPS"]) for row in kernel_rows]
            errs = [gflops_std(row) for row in kernel_rows]
            filtered_rows = [row for row in kernel_rows if int(row["Threads"]) in thread_positions]
            points = [(x, y, e, int(row["KC"])) for x, y, e, row in zip(xs, ys, errs, filtered_rows) if y is not None]
            if not points:
                continue
            ax.errorbar(
                [p[0] for p in points],
                [p[1] for p in points],
                yerr=[p[2] for p in points],
                marker="o",
                linewidth=2.4,
                capsize=4,
                color=colors[kernel],
                label=kernel,
            )
            for x, y, _, kc in points:
                ax.annotate(
                    f"{y:.1f}",
                    xy=(x, y),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=colors[kernel],
                )

        ax.set_title(f"Size={size}")
        ax.set_xlabel("Threads")
        if c == 0:
            ax.set_ylabel("GFLOPS")
        ax.set_xticks(range(len(threads_list)), [str(thread) for thread in threads_list])
        ax.set_ylim(y_min, y_max)
        ax.grid(True, alpha=0.3)

    handles = [Line2D([0], [0], color=colors[kernel], marker="o", linewidth=2.4, label=kernel) for kernel in kernels]
    axes[0][0].legend(handles=handles, loc="upper left", frameon=True)
    fig.suptitle(f"Full GEMM AVX2: Kernel Comparison at KC={MAIN_COMPARISON_KC}", fontsize=14)
    MAIN_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(MAIN_OUT_PATH, dpi=180)

    # Figure 2: strong scaling in runtime at a fixed KC.
    fig_time, axes_time = plt.subplots(
        1,
        len(sizes),
        figsize=(4.8 * len(sizes), 4.0),
        constrained_layout=True,
        squeeze=False,
        sharex=True,
        sharey=False,
    )
    time_rows = [
        row for row in rows
        if int(row["KC"]) == MAIN_COMPARISON_KC and to_float(row["Time_us"]) is not None
    ]

    for c, size in enumerate(sizes):
        ax = axes_time[0][c]
        panel_rows = [
            row for row in time_rows
            if int(row["Size"]) == size
        ]
        grouped = grouped_by(panel_rows, lambda row: row["KernelShape"])
        for kernel in kernels:
            kernel_rows = sorted(grouped.get(kernel, []), key=lambda row: int(row["Threads"]))
            filtered_rows = [row for row in kernel_rows if int(row["Threads"]) in thread_positions]
            xs = [thread_positions[int(row["Threads"])] for row in filtered_rows]
            ys = [to_float(row["Time_us"]) for row in filtered_rows]
            errs = [scaled_time_std(row) for row in filtered_rows]
            points = [(x, y, e) for x, y, e in zip(xs, ys, errs) if y is not None]
            if not points:
                continue
            ax.errorbar(
                [p[0] for p in points],
                [p[1] for p in points],
                yerr=[p[2] for p in points],
                marker="o",
                linewidth=2.4,
                capsize=4,
                color=colors[kernel],
                label=kernel,
            )

        ax.set_title(f"Size={size}")
        ax.set_xlabel("Threads")
        if c == 0:
            ax.set_ylabel("Time (us)")
        ax.set_xticks(range(len(threads_list)), [str(thread) for thread in threads_list])
        panel_times = [to_float(row["Time_us"]) for row in panel_rows if to_float(row["Time_us"]) is not None]
        if panel_times:
            ax.set_ylim(min(panel_times) * 0.9, max(panel_times) * 1.15)
        ax.grid(True, alpha=0.3)

    axes_time[0][0].legend(handles=handles, loc="upper right", frameon=True)
    fig_time.suptitle(f"Full GEMM AVX2: Strong Scaling Time at KC={MAIN_COMPARISON_KC}", fontsize=14)
    fig_time.savefig(TIME_OUT_PATH, dpi=180)

    # Figure 3: direct kernel advantage as a runtime ratio.
    fig_ratio, axes_ratio = plt.subplots(
        1,
        len(sizes),
        figsize=(4.8 * len(sizes), 3.8),
        constrained_layout=True,
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    fixed_kc_rows = [
        row for row in rows
        if int(row["KC"]) == MAIN_COMPARISON_KC and to_float(row["Time_us"]) is not None
    ]
    indexed_rows = rows_by_size_threads_kernel(fixed_kc_rows)
    ratio_values = []
    for c, size in enumerate(sizes):
        ax = axes_ratio[0][c]
        xs = []
        ys = []
        for thread in threads_list:
            row_4x16 = indexed_rows.get((size, thread, "avx2_4x16"))
            row_8x8 = indexed_rows.get((size, thread, "avx2_8x8"))
            if row_4x16 is None or row_8x8 is None:
                continue
            time_4x16 = to_float(row_4x16["Time_us"])
            time_8x8 = to_float(row_8x8["Time_us"])
            if time_4x16 in (None, 0.0) or time_8x8 is None:
                continue
            ratio = time_8x8 / time_4x16
            xs.append(thread_positions[thread])
            ys.append(ratio)
            ratio_values.append(ratio)
        if ys:
            ax.plot(xs, ys, marker="o", linewidth=2.4, color="#2a7f62")
            end_x = xs[-1]
            end_y = ys[-1]
            ax.annotate(
                f"{end_y:.3f}x",
                xy=(end_x, end_y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color="#2a7f62",
            )
        ax.axhline(1.0, color="#666666", linestyle="--", linewidth=1.2)
        ax.set_title(f"Size={size}")
        ax.set_xlabel("Threads")
        if c == 0:
            ax.set_ylabel("Time(8x8) / Time(4x16)")
        ax.set_xticks(range(len(threads_list)), [str(thread) for thread in threads_list])
        ax.grid(True, alpha=0.3)

    if ratio_values:
        r_min = min(ratio_values)
        r_max = max(ratio_values)
        pad = max(0.08, (r_max - r_min) * 0.35)
        for ax in axes_ratio[0]:
            ax.set_ylim(min(1.0, r_min - pad), r_max + pad)

    fig_ratio.suptitle(f"Full GEMM AVX2: Runtime Ratio at KC={MAIN_COMPARISON_KC}", fontsize=14)
    fig_ratio.savefig(RATIO_OUT_PATH, dpi=180)

    # Figure 4: KC sensitivity for the winning kernel only.
    fig2, axes2 = plt.subplots(
        1,
        len(sizes),
        figsize=(4.8 * len(sizes), 4.0),
        constrained_layout=True,
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    winning_kernel = "avx2_4x16"
    sensitivity_values = []
    for c, size in enumerate(sizes):
        ax = axes2[0][c]
        panel_rows = [row for row in rows if int(row["Size"]) == size]
        for kc in kcs:
            line_rows = [
                row for row in panel_rows
                if row["KernelShape"] == winning_kernel and int(row["KC"]) == kc
            ]
            line_rows.sort(key=lambda row: int(row["Threads"]))
            xs = [thread_positions[int(row["Threads"])] for row in line_rows if int(row["Threads"]) in thread_positions]
            ys = [to_float(row["GFLOPS"]) for row in line_rows]
            errs = [gflops_std(row) for row in line_rows]
            filtered_rows = [row for row in line_rows if int(row["Threads"]) in thread_positions]
            points = [(x, y, e) for x, y, e, _ in zip(xs, ys, errs, filtered_rows) if y is not None]
            if not points:
                continue
            sensitivity_values.extend([p[1] for p in points])
            ax.errorbar(
                [p[0] for p in points],
                [p[1] for p in points],
                yerr=[p[2] for p in points],
                marker="o",
                linewidth=2.2,
                capsize=4,
                color="#1f77b4",
                linestyle=linestyles.get(kc, "-"),
                label=f"KC={kc}",
            )

        ax.set_title(f"Size={size}")
        ax.set_xlabel("Threads")
        if c == 0:
            ax.set_ylabel("GFLOPS")
        ax.set_xticks(range(len(threads_list)), [str(thread) for thread in threads_list])
        ax.grid(True, alpha=0.3)

    if sensitivity_values:
        s_min = min(sensitivity_values)
        s_max = max(sensitivity_values)
        pad = max(1.0, (s_max - s_min) * 0.15)
        for ax in axes2[0]:
            ax.set_ylim(s_min - pad, s_max + pad)

    handles2, labels2 = axes2[0][0].get_legend_handles_labels()
    axes2[0][0].legend(handles2, labels2, loc="upper left", frameon=True)
    fig2.suptitle("Full GEMM AVX2: KC Sensitivity of 4x16", fontsize=14)
    fig2.savefig(KC_OUT_PATH, dpi=180)

    print(f"Saved plot to {MAIN_OUT_PATH}")
    print(f"Saved plot to {TIME_OUT_PATH}")
    print(f"Saved plot to {RATIO_OUT_PATH}")
    print(f"Saved plot to {KC_OUT_PATH}")


if __name__ == "__main__":
    main()
