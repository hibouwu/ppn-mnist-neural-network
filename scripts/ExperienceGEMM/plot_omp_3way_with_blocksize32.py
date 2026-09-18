import os
import sys

import matplotlib.pyplot as plt
import pandas as pd


BASELINE_CSV = "output/ExperienceGEMM/thread_scaling_baseline.csv"
FIRST_TOUCH_CSV = "output/ExperienceGEMM/thread_scaling_omp_first_touch.csv"
BLOCKED_CSV = "output/ExperienceGEMM/thread_scaling_omp_blocked_block_sizes.csv"
STABILITY_RAW_CSV = "output/ExperienceGEMM/block_size_stability_raw.csv"
OUT_PATH = "output/ExperienceGEMM/scaling_plot_omp_3way_compare_bs32.png"


def load_csv(path):
    if not os.path.exists(path):
        print(f"Missing input CSV: {path}")
        sys.exit(1)
    df = pd.read_csv(path)
    df["Threads"] = pd.to_numeric(df["Threads"], errors="coerce")
    df["Size"] = pd.to_numeric(df["Size"], errors="coerce")
    df["Time_us"] = pd.to_numeric(df["Time_us"], errors="coerce")
    if "StdDev_us" in df.columns:
        df["StdDev_us"] = pd.to_numeric(df["StdDev_us"], errors="coerce")
    return df


def load_blocked_bs32():
    blocked = load_csv(BLOCKED_CSV)
    blocked = blocked[
        (blocked["Implementation"] == "omp_blocked") & (blocked["BlockSize"] == 32)
    ].copy()

    if os.path.exists(STABILITY_RAW_CSV):
        raw = pd.read_csv(STABILITY_RAW_CSV)
        raw["matrix_size"] = pd.to_numeric(raw["matrix_size"], errors="coerce")
        raw["threads"] = pd.to_numeric(raw["threads"], errors="coerce")
        raw["block_size"] = pd.to_numeric(raw["block_size"], errors="coerce")
        raw["time_us"] = pd.to_numeric(raw["time_us"], errors="coerce")
        raw = raw[raw["block_size"] == 32].copy()

        if not raw.empty:
            agg = (
                raw.groupby(["matrix_size", "threads"], as_index=False)["time_us"]
                .agg(["mean", "std"])
                .reset_index()
                .rename(
                    columns={
                        "matrix_size": "Size",
                        "threads": "Threads",
                        "mean": "Time_us",
                        "std": "StdDev_us",
                    }
                )
            )
            agg["Implementation"] = "omp_blocked"
            agg["StdDev_us"] = agg["StdDev_us"].fillna(0.0)

            covered = set(zip(agg["Size"], agg["Threads"]))
            blocked = blocked[~blocked.apply(lambda r: (r["Size"], r["Threads"]) in covered, axis=1)].copy()
            blocked = pd.concat([blocked, agg], ignore_index=True, sort=False)

    return blocked


def main():
    os.makedirs("output/ExperienceGEMM", exist_ok=True)

    baseline = load_csv(BASELINE_CSV)
    first_touch = load_csv(FIRST_TOUCH_CSV)
    baseline = baseline[baseline["Implementation"] == "omp"].copy()
    first_touch = first_touch[first_touch["Implementation"] == "omp"].copy()
    blocked = load_blocked_bs32()

    sizes = sorted(set(baseline["Size"]).intersection(first_touch["Size"]).intersection(blocked["Size"]))
    if not sizes:
        print("No overlapping sizes found.")
        sys.exit(1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()

    for i, size in enumerate(sizes):
        if i >= len(axes):
            break
        ax = axes[i]

        b = baseline[baseline["Size"] == size].sort_values("Threads")
        f = first_touch[first_touch["Size"] == size].sort_values("Threads")
        blk = blocked[blocked["Size"] == size].sort_values("Threads")

        ax.plot(b["Threads"], b["Time_us"], "o-", color="tab:blue", linewidth=2, label="OMP baseline")
        ax.plot(f["Threads"], f["Time_us"], "s-", color="tab:green", linewidth=2, label="OMP first touch")
        ax.plot(blk["Threads"], blk["Time_us"], "^-", color="tab:red", linewidth=2, label="OMP blocked BS=32")

        if "StdDev_us" in b.columns:
            ax.fill_between(b["Threads"], b["Time_us"] - b["StdDev_us"], b["Time_us"] + b["StdDev_us"], color="tab:blue", alpha=0.12)
        if "StdDev_us" in f.columns:
            ax.fill_between(f["Threads"], f["Time_us"] - f["StdDev_us"], f["Time_us"] + f["StdDev_us"], color="tab:green", alpha=0.12)
        if "StdDev_us" in blk.columns:
            ax.fill_between(blk["Threads"], blk["Time_us"] - blk["StdDev_us"], blk["Time_us"] + blk["StdDev_us"], color="tab:red", alpha=0.12)

        ax.set_title(f"Matrix Size: {int(size)}x{int(size)}")
        ax.set_xlabel("Threads")
        ax.set_ylabel("Time (us)")
        ax.set_xticks(sorted(set(b["Threads"]).union(f["Threads"]).union(blk["Threads"])))
        ax.grid(True, linestyle="--", alpha=0.6)
        if i == 0:
            ax.legend()

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
