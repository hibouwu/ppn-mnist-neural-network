#!/usr/bin/env python3
"""
Plot the first-round omp_blocked screening results.

X-axis: square matrix size
Y-axis: mean time_us averaged across threads {1,2,4,8}
One line per BlockSize candidate.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = REPO_ROOT / "output" / "ExperienceGEMM" / "Blocked" / "omp_blocked" / "screening_small" / "results.csv"
OUT_PATH = REPO_ROOT / "output" / "ExperienceGEMM" / "Blocked" / "omp_blocked" / "summary" / "screening_small_avg_over_threads.png"


def main() -> None:
    if not CSV_PATH.exists():
        raise SystemExit(f"Missing input CSV: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    needed = {"block_size", "size", "threads", "time_us"}
    missing = needed - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns in CSV: {sorted(missing)}")

    df = df.copy()
    for col in ["block_size", "size", "threads", "time_us"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["block_size", "size", "threads", "time_us"])

    # Keep only the protocol thread set, even if extra rows appear later.
    df = df[df["threads"].isin([1, 2, 4, 8])]

    grouped = (
        df.groupby(["block_size", "size"], as_index=False)["time_us"]
        .mean()
        .sort_values(["block_size", "size"])
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5.2))
    for block_size in sorted(grouped["block_size"].unique()):
        part = grouped[grouped["block_size"] == block_size]
        plt.plot(
            part["size"],
            part["time_us"],
            marker="o",
            linewidth=2,
            label=f"BS={int(block_size)}",
        )

    plt.xlabel("Matrix Size (M = K = N)")
    plt.ylabel("Mean Time over Threads 1,2,4,8 (us)")
    plt.title("omp_blocked Screening: Mean Time vs Matrix Size")
    plt.xticks(sorted(grouped["size"].unique()))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=160, bbox_inches="tight")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
