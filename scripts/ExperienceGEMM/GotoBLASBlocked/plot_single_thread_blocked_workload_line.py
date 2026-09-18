#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent.parent
DEFAULT_SUMMARY_DIR = REPO_ROOT / "output" / "ExperienceGEMM" / "GotoBLASBlocked" / "summary"
DEFAULT_OUTPUT_DIR = DEFAULT_SUMMARY_DIR / "plots"
DEFAULT_SHAPE_ORDER = ["8x8", "12x8", "13x8", "4x16", "5x16", "6x16"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot absolute GFLOPS by micro-kernel shape for one representative single-thread workload."
    )
    parser.add_argument("--summary-dir", type=Path, default=DEFAULT_SUMMARY_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workload-family", default="fc_forward_mainstream_nn")
    parser.add_argument("--workload-id", default="mlp_fc1_b32")
    parser.add_argument(
        "--shape-order",
        nargs="+",
        default=DEFAULT_SHAPE_ORDER,
        help="Kernel-shape order used on the x-axis.",
    )
    parser.add_argument(
        "--output-filename",
        default="fc_forward_mainstream_nn_mlp_fc1_b32_gflops_by_kernel_shape.png",
    )
    parser.add_argument("--dpi", type=int, default=180)
    return parser


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = build_parser().parse_args()
    candidate_path = args.summary_dir / "candidate_aggregates.csv"
    if not candidate_path.exists():
        raise FileNotFoundError(f"missing summary file: {candidate_path}")

    rows = read_csv(candidate_path)
    custom_rows = [
        row for row in rows
        if row["Implementation"] == "omp_gotoblas_avx2"
        and row["RunType"] == "custom"
        and row["AggregationStatus"] == "ok"
        and row["Threads"] == "1"
        and row["WorkloadFamily"] == args.workload_family
        and row["WorkloadId"] == args.workload_id
        and row["KernelShape"] in args.shape_order
    ]
    if not custom_rows:
        raise ValueError("no matching custom rows found for requested workload")

    sample_row = custom_rows[0]
    size_label = sample_row.get("Size", "").strip()

    # For each kernel shape, keep the best candidate by median time.
    best_per_shape: dict[str, dict[str, str]] = {}
    for shape in args.shape_order:
        shape_rows = [row for row in custom_rows if row["KernelShape"] == shape]
        if not shape_rows:
            continue
        best_per_shape[shape] = min(
            shape_rows,
            key=lambda row: (
                float(row["MedianTime_us"]),
                float(row["BestTime_us"]),
            ),
        )

    x_labels = [shape for shape in args.shape_order if shape in best_per_shape]
    y_gflops = [float(best_per_shape[shape]["MedianGFLOPS"]) for shape in x_labels]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    bars = ax.bar(
        x_labels,
        y_gflops,
        color="tab:blue",
        edgecolor="white",
        linewidth=0.8,
        label="Custom GotoBLAS (best blocked config)",
    )

    for bar, y in zip(bars, y_gflops):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y,
            f"{y:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xlabel("Micro-kernel shape")
    ax.set_ylabel("Median GFLOPS")
    title = f"{args.workload_family} / {args.workload_id}"
    if size_label:
        title += f" ({size_label})"
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / args.output_filename
    fig.savefig(output_path, dpi=args.dpi)
    plt.close(fig)
    print(f"Wrote workload line plot to {output_path}")


if __name__ == "__main__":
    main()
