import argparse
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot omp_blocked block-size scaling results."
    )
    parser.add_argument(
        "--csv",
        default="output/ExperienceGEMM/thread_scaling_omp_blocked_block_sizes.csv",
        help="Input CSV file.",
    )
    parser.add_argument(
        "--output-prefix",
        default="omp_blocked_block_sizes",
        help="Output filename stem.",
    )
    return parser.parse_args()


def ensure_numeric(df, columns):
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")


def save_grid(df, metric, ylabel, base_name, logy=False):
    sizes = sorted(df["Size"].dropna().unique())
    block_sizes = sorted(df["BlockSize"].dropna().unique())
    colors = {32: "tab:blue", 48: "tab:orange", 64: "tab:green"}
    markers = {32: "o", 48: "s", 64: "^"}

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()

    for i, size in enumerate(sizes):
        if i >= len(axes):
            break
        ax = axes[i]
        size_df = df[df["Size"] == size]
        for bs in block_sizes:
            bs_df = size_df[size_df["BlockSize"] == bs].sort_values("Threads")
            if bs_df.empty:
                continue
            ax.plot(
                bs_df["Threads"],
                bs_df[metric],
                marker=markers.get(bs, "o"),
                color=colors.get(bs, None),
                linewidth=2,
                label=f"BS={bs}",
            )
        ax.set_title(f"Matrix Size: {size}x{size}")
        ax.set_xlabel("Threads")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(size_df["Threads"].dropna().unique()))
        ax.grid(True, linestyle="--", alpha=0.6)
        if logy:
            ax.set_yscale("log")
        if i == 0:
            ax.legend()

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    out = os.path.join("output/ExperienceGEMM", f"{base_name}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close()


def main():
    args = parse_args()
    os.makedirs("output/ExperienceGEMM", exist_ok=True)

    if not os.path.exists(args.csv):
        print(f"Error: {args.csv} not found.")
        sys.exit(1)

    df = pd.read_csv(args.csv)
    required = ["Implementation", "BlockSize", "Size", "Threads", "Time_us"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"Error: missing required columns: {missing}")
        sys.exit(1)

    df = df[df["Implementation"] == "omp_blocked"].copy()
    ensure_numeric(
        df,
        [
            "BlockSize",
            "Size",
            "Threads",
            "Time_us",
            "IPC",
            "CacheMisses",
            "CS",
            "CpuMigrations",
        ],
    )

    save_grid(
        df,
        metric="Time_us",
        ylabel="Time (us)",
        base_name=f"{args.output_prefix}_time",
        logy=False,
    )

    if "IPC" in df.columns:
        save_grid(
            df,
            metric="IPC",
            ylabel="IPC",
            base_name=f"{args.output_prefix}_ipc",
            logy=False,
        )

    if "CacheMisses" in df.columns:
        save_grid(
            df,
            metric="CacheMisses",
            ylabel="Cache Misses",
            base_name=f"{args.output_prefix}_cache_misses",
            logy=True,
        )

    if "CS" in df.columns:
        save_grid(
            df,
            metric="CS",
            ylabel="Context Switches",
            base_name=f"{args.output_prefix}_context_switches",
            logy=True,
        )


if __name__ == "__main__":
    main()
