"""
Plot MPI scaling from mpi_scaling.csv produced by compare_mpi_scaling.sh.

CSV format: np,global_batch,local_batch,epochs,final_test_accuracy_pct,real_s,
            samples_per_s,speedup_vs_np1,log_file

Usage:
    python3 scripts/Performance/plot_mpi_scaling.py --csv output/mpi_scaling/mpi_scaling.csv
    python3 scripts/Performance/plot_mpi_scaling.py \
        --csv output/mpi_scaling/mpi_scaling.csv \
        --out_dir output/ExperienceIST/scaling
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 11})


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="Path to mpi_scaling.csv")
    p.add_argument(
        "--out_dir",
        default="output/ExperienceIST",
        help="Directory for output PNG files",
    )
    p.add_argument(
        "--extra_csv",
        action="append",
        default=[],
        metavar="FILE:LABEL",
        help="Additional CSV:label pairs to overlay (e.g. path/to/ist.csv:IST)",
    )
    return p.parse_args()


def load(csv_path: str, label: str = "") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"np", "real_s", "final_test_accuracy_pct", "speedup_vs_np1"}
    missing = required - set(df.columns)
    if missing:
        print(f"Error: missing columns in {csv_path}: {missing}", file=sys.stderr)
        sys.exit(1)
    for col in ("np", "real_s", "final_test_accuracy_pct", "speedup_vs_np1", "samples_per_s"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["np", "real_s"])
    df["np"] = df["np"].astype(int)
    if label:
        df["_label"] = label
    else:
        df["_label"] = os.path.splitext(os.path.basename(csv_path))[0]
    return df


def plot_speedup(frames: list, out_dir: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = ["steelblue", "darkorange", "forestgreen", "crimson"]

    all_np = sorted(set(np_ for df in frames for np_ in df["np"]))
    ax.plot(all_np, all_np, "k--", linewidth=1, label="Ideal linear", alpha=0.5)

    for i, df in enumerate(frames):
        df_s = df.sort_values("np")
        ax.plot(
            df_s["np"],
            df_s["speedup_vs_np1"],
            "o-",
            color=colors[i % len(colors)],
            label=df_s["_label"].iloc[0],
            linewidth=1.5,
            markersize=6,
        )
        for _, row in df_s.iterrows():
            ax.annotate(
                f"{row['speedup_vs_np1']:.2f}x",
                (row["np"], row["speedup_vs_np1"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )

    ax.set_xlabel("MPI World Size (# processes)")
    ax.set_ylabel("Speedup vs 1 process")
    ax.set_title("MPI Scaling — Speedup")
    ax.set_xticks(all_np)
    ax.legend()
    ax.grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(out_dir, "mpi_speedup.png")
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.close()


def plot_wall_time(frames: list, out_dir: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = ["steelblue", "darkorange", "forestgreen", "crimson"]

    for i, df in enumerate(frames):
        df_s = df.sort_values("np")
        ax.plot(
            df_s["np"],
            df_s["real_s"],
            "o-",
            color=colors[i % len(colors)],
            label=df_s["_label"].iloc[0],
            linewidth=1.5,
            markersize=6,
        )
        for _, row in df_s.iterrows():
            ax.annotate(
                f"{row['real_s']:.0f}s",
                (row["np"], row["real_s"]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
            )

    all_np = sorted(set(np_ for df in frames for np_ in df["np"]))
    ax.set_xlabel("MPI World Size (# processes)")
    ax.set_ylabel("Wall Time (s)")
    ax.set_title("MPI Scaling — Wall Time")
    ax.set_xticks(all_np)
    ax.legend()
    ax.grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(out_dir, "mpi_wall_time.png")
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.close()


def plot_accuracy(frames: list, out_dir: str):
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["steelblue", "darkorange", "forestgreen", "crimson"]

    for i, df in enumerate(frames):
        df_s = df.sort_values("np")
        ax.plot(
            df_s["np"],
            df_s["final_test_accuracy_pct"],
            "o-",
            color=colors[i % len(colors)],
            label=df_s["_label"].iloc[0],
            linewidth=1.5,
            markersize=6,
        )
        for _, row in df_s.iterrows():
            ax.annotate(
                f"{row['final_test_accuracy_pct']:.1f}%",
                (row["np"], row["final_test_accuracy_pct"]),
                textcoords="offset points",
                xytext=(4, -10),
                fontsize=8,
            )

    all_np = sorted(set(np_ for df in frames for np_ in df["np"]))
    ax.set_xlabel("MPI World Size (# processes)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("MPI Scaling — Final Test Accuracy")
    ax.set_xticks(all_np)
    ymin = min(df["final_test_accuracy_pct"].min() for df in frames)
    ymax = max(df["final_test_accuracy_pct"].max() for df in frames)
    ax.set_ylim(max(0, ymin - 3), min(100, ymax + 3))
    ax.legend()
    ax.grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(out_dir, "mpi_accuracy.png")
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.close()


def plot_throughput(frames: list, out_dir: str):
    if not any("samples_per_s" in df.columns for df in frames):
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["steelblue", "darkorange", "forestgreen", "crimson"]

    all_np = sorted(set(np_ for df in frames for np_ in df["np"]))
    # ideal reference from np=1 of first frame
    base_df = frames[0].sort_values("np")
    if "samples_per_s" in base_df.columns and not base_df["samples_per_s"].isna().all():
        base_tp = base_df[base_df["np"] == base_df["np"].min()]["samples_per_s"].iloc[0]
        ideal_x = np.array(all_np)
        ax.plot(ideal_x, base_tp * ideal_x, "k--", linewidth=1, label="Ideal linear", alpha=0.5)

    for i, df in enumerate(frames):
        if "samples_per_s" not in df.columns:
            continue
        df_s = df.sort_values("np")
        ax.plot(
            df_s["np"],
            df_s["samples_per_s"],
            "o-",
            color=colors[i % len(colors)],
            label=df_s["_label"].iloc[0],
            linewidth=1.5,
            markersize=6,
        )

    ax.set_xlabel("MPI World Size (# processes)")
    ax.set_ylabel("Throughput (samples/s)")
    ax.set_title("MPI Scaling — Training Throughput")
    ax.set_xticks(all_np)
    ax.legend()
    ax.grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(out_dir, "mpi_throughput.png")
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.close()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    frames = [load(args.csv)]
    for spec in args.extra_csv:
        if ":" in spec:
            path, label = spec.rsplit(":", 1)
        else:
            path, label = spec, ""
        frames.append(load(path, label))

    for df in frames:
        print(f"Label: {df['_label'].iloc[0]}, rows: {len(df)}, np: {sorted(df['np'].unique())}")

    plot_speedup(frames, args.out_dir)
    plot_wall_time(frames, args.out_dir)
    plot_accuracy(frames, args.out_dir)
    plot_throughput(frames, args.out_dir)


if __name__ == "__main__":
    main()
