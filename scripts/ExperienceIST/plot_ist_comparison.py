"""
Plot IST vs Dense comparison from summary_all.csv produced by run_ist_ablation.sh.

CSV format: tag,lr,seed,train_loss,train_acc,test_loss,test_acc,epoch_s,sync_total_s

Usage:
    python3 scripts/ExperienceIST/plot_ist_comparison.py --csv path/to/summary_all.csv
    python3 scripts/ExperienceIST/plot_ist_comparison.py \
        --csv path/to/summary_all.csv --out_dir output/ExperienceIST/my_run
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
    p.add_argument("--csv", required=True, help="Path to summary_all.csv")
    p.add_argument(
        "--out_dir",
        default="output/ExperienceIST",
        help="Directory for output PNG files",
    )
    p.add_argument(
        "--dense_tag",
        default="dense_k1",
        help="Tag value that identifies the dense baseline (default: dense_k1)",
    )
    p.add_argument(
        "--ist_tag",
        default="",
        help="Tag value for IST runs; if empty, all non-dense tags are used",
    )
    p.add_argument(
        "--epochs_filter",
        type=int,
        default=0,
        help="If > 0, keep only rows where epoch count matches (not in CSV; used as label only)",
    )
    return p.parse_args()


def load(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"tag", "seed", "test_acc", "epoch_s", "sync_total_s"}
    missing = required - set(df.columns)
    if missing:
        print(f"Error: missing columns in CSV: {missing}", file=sys.stderr)
        sys.exit(1)
    for col in ("test_acc", "epoch_s", "sync_total_s"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["test_acc", "epoch_s"])
    df["seed"] = df["seed"].astype(int)
    df["sync_frac"] = df["sync_total_s"] / df["epoch_s"]
    return df


def group_label(tag: str) -> str:
    if "dense" in tag:
        return "Dense"
    parts = tag.split("_")
    for p in parts:
        if p.startswith("k") and p[1:].isdigit():
            return f"IST k={p[1:]}"
    return f"IST ({tag})"


def plot_accuracy(df: pd.DataFrame, dense_tag: str, out_dir: str):
    seeds = sorted(df["seed"].unique())
    tags = [t for t in df["tag"].unique() if t != dense_tag]
    tags = [dense_tag] + sorted(tags)

    n_groups = len(seeds)
    n_bars = len(tags)
    x = np.arange(n_groups)
    width = 0.8 / n_bars
    colors = ["steelblue", "darkorange", "forestgreen", "crimson", "purple"]

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, tag in enumerate(tags):
        vals = []
        for seed in seeds:
            row = df[(df["tag"] == tag) & (df["seed"] == seed)]
            vals.append(row["test_acc"].mean() if not row.empty else float("nan"))
        offset = (i - n_bars / 2 + 0.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=group_label(tag),
            color=colors[i % len(colors)],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([f"seed={s}" for s in seeds])
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("IST vs Dense — Test Accuracy per Seed")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ymin = df["test_acc"].min()
    ax.set_ylim(max(0, ymin - 3), min(100, df["test_acc"].max() + 3))

    dense_mean = df[df["tag"] == dense_tag]["test_acc"].mean()
    ax.axhline(dense_mean, color="steelblue", linestyle="--", linewidth=1, alpha=0.6)

    plt.tight_layout()
    path = os.path.join(out_dir, "ist_accuracy_per_seed.png")
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.close()


def plot_epoch_time(df: pd.DataFrame, dense_tag: str, out_dir: str):
    seeds = sorted(df["seed"].unique())
    tags = [t for t in df["tag"].unique() if t != dense_tag]
    tags = [dense_tag] + sorted(tags)

    n_groups = len(seeds)
    n_bars = len(tags)
    x = np.arange(n_groups)
    width = 0.8 / n_bars
    colors = ["steelblue", "darkorange", "forestgreen", "crimson", "purple"]

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, tag in enumerate(tags):
        vals = []
        for seed in seeds:
            row = df[(df["tag"] == tag) & (df["seed"] == seed)]
            vals.append(row["epoch_s"].mean() if not row.empty else float("nan"))
        offset = (i - n_bars / 2 + 0.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=group_label(tag),
            color=colors[i % len(colors)],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.2,
                    f"{v:.1f}s",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([f"seed={s}" for s in seeds])
    ax.set_ylabel("Epoch Time (s)")
    ax.set_title("IST vs Dense — Epoch Time per Seed")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(out_dir, "ist_epoch_time_per_seed.png")
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.close()


def plot_sync_overhead(df: pd.DataFrame, dense_tag: str, out_dir: str):
    tags = [t for t in df["tag"].unique() if t != dense_tag]
    tags = [dense_tag] + sorted(tags)
    labels = [group_label(t) for t in tags]
    colors = ["steelblue", "darkorange", "forestgreen", "crimson", "purple"]

    means = [df[df["tag"] == t]["sync_frac"].mean() for t in tags]
    stds = [df[df["tag"] == t]["sync_frac"].std() for t in tags]

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(tags))
    bars = ax.bar(
        x,
        [m * 100 for m in means],
        yerr=[s * 100 for s in stds],
        capsize=5,
        color=[colors[i % len(colors)] for i in range(len(tags))],
        alpha=0.85,
        edgecolor="white",
    )
    for bar, m in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"{m*100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Sync Time / Epoch Time (%)")
    ax.set_title("Synchronisation Overhead Fraction")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(out_dir, "ist_sync_overhead.png")
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")
    plt.close()


def plot_summary_table(df: pd.DataFrame, dense_tag: str, out_dir: str):
    tags = [t for t in df["tag"].unique() if t != dense_tag]
    tags = [dense_tag] + sorted(tags)

    rows = []
    for tag in tags:
        sub = df[df["tag"] == tag]
        rows.append(
            {
                "Method": group_label(tag),
                "N seeds": len(sub),
                "Mean Acc (%)": f"{sub['test_acc'].mean():.2f} ± {sub['test_acc'].std():.2f}",
                "Mean Epoch (s)": f"{sub['epoch_s'].mean():.1f} ± {sub['epoch_s'].std():.1f}",
                "Sync Frac (%)": f"{sub['sync_frac'].mean()*100:.1f} ± {sub['sync_frac'].std()*100:.1f}",
            }
        )
    tdf = pd.DataFrame(rows)
    print("\nSummary:")
    print(tdf.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 1.5 + 0.5 * len(rows)))
    ax.axis("off")
    table = ax.table(
        cellText=tdf.values,
        colLabels=tdf.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.6)
    plt.tight_layout()
    path = os.path.join(out_dir, "ist_summary_table.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path}")
    plt.close()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = load(args.csv)

    print(f"Loaded {len(df)} rows from {args.csv}")
    print(f"Tags:  {sorted(df['tag'].unique())}")
    print(f"Seeds: {sorted(df['seed'].unique())}")

    plot_accuracy(df, args.dense_tag, args.out_dir)
    plot_epoch_time(df, args.dense_tag, args.out_dir)
    plot_sync_overhead(df, args.dense_tag, args.out_dir)
    plot_summary_table(df, args.dense_tag, args.out_dir)


if __name__ == "__main__":
    main()
