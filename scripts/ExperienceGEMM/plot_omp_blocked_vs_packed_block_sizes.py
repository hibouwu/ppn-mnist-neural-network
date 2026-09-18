import os
import sys

import matplotlib.pyplot as plt
import pandas as pd


BLOCKED_CSV = "output/ExperienceGEMM/thread_scaling_omp_blocked_block_sizes.csv"
PACKED_CSV = "output/ExperienceGEMM/thread_scaling_omp_blocked_packed_block_sizes.csv"
OUT_PATH = "output/ExperienceGEMM/omp_blocked_vs_packed_block_sizes_time.png"


def load_csv(path):
    if not os.path.exists(path):
        print(f"Missing input CSV: {path}")
        sys.exit(1)
    df = pd.read_csv(path)
    for col in ["BlockSize", "Size", "Threads", "Time_us", "StdDev_us"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def main():
    blocked = load_csv(BLOCKED_CSV)
    packed = load_csv(PACKED_CSV)

    sizes = sorted(set(blocked["Size"].dropna().unique()).intersection(packed["Size"].dropna().unique()))
    if not sizes:
        print("No overlapping matrix sizes found.")
        sys.exit(1)

    colors = {32: "tab:blue", 48: "tab:orange", 64: "tab:green"}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, size in enumerate(sizes):
        if i >= len(axes):
            break
        ax = axes[i]

        for bs in [32, 48, 64]:
            b = blocked[(blocked["BlockSize"] == bs) & (blocked["Size"] == size)].sort_values("Threads")
            p = packed[(packed["BlockSize"] == bs) & (packed["Size"] == size)].sort_values("Threads")

            if not b.empty:
                ax.plot(
                    b["Threads"], b["Time_us"],
                    marker="o", linestyle="-", linewidth=2,
                    color=colors[bs], label=f"blocked BS={bs}",
                )
                if "StdDev_us" in b.columns:
                    ax.fill_between(
                        b["Threads"], b["Time_us"] - b["StdDev_us"], b["Time_us"] + b["StdDev_us"],
                        color=colors[bs], alpha=0.10
                    )

            if not p.empty:
                ax.plot(
                    p["Threads"], p["Time_us"],
                    marker="s", linestyle="--", linewidth=2,
                    color=colors[bs], label=f"packed BS={bs}",
                )
                if "StdDev_us" in p.columns:
                    ax.fill_between(
                        p["Threads"], p["Time_us"] - p["StdDev_us"], p["Time_us"] + p["StdDev_us"],
                        color=colors[bs], alpha=0.06
                    )

        ax.set_title(f"Matrix Size: {int(size)}x{int(size)}")
        ax.set_xlabel("Threads")
        ax.set_ylabel("Time (us)")
        ax.set_xticks(sorted(set(blocked[blocked["Size"] == size]["Threads"]).union(
            set(packed[packed["Size"] == size]["Threads"]))))
        ax.grid(True, linestyle="--", alpha=0.6)
        if i == 0:
            ax.legend(fontsize=9)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
