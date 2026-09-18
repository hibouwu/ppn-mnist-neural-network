"""
Generate all IST experiment figures from cluster data.

Usage:
    python3 scripts/ExperienceIST/plot_ist_all.py \
        --csv_1ep  path/to/1epoch_summary.csv \
        --csv_2ep  path/to/2epoch_summary.csv \
        --csv_mpi  path/to/mpi_scaling.csv \
        --out_dir  output/ExperienceIST
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 11})

COLORS = {
    "dense_k1": "#4878d0",
    "ist_k1":   "#ee854a",
    "ist_k4":   "#6acc65",
}
LABELS = {
    "dense_k1": "Dense (k=1)",
    "ist_k1":   "IST k=1",
    "ist_k4":   "IST k=4",
}


def load_ist(path):
    df = pd.read_csv(path)
    df["test_acc"] = pd.to_numeric(df["test_acc"], errors="coerce")
    df["epoch_s"]  = pd.to_numeric(df["epoch_s"],  errors="coerce")
    df["sync_total_s"] = pd.to_numeric(df["sync_total_s"], errors="coerce")
    df["seed"] = df["seed"].astype(int)
    df["sync_frac"] = df["sync_total_s"] / df["epoch_s"]
    return df


def load_mpi(path):
    df = pd.read_csv(path)
    df["ws"]          = df["ws"].astype(int)
    df["epoch_s"]     = pd.to_numeric(df["epoch_s"],     errors="coerce")
    df["sync_total_s"]= pd.to_numeric(df["sync_total_s"],errors="coerce")
    df["test_acc"]    = pd.to_numeric(df["test_acc"],     errors="coerce")
    base = df.loc[df["ws"] == df["ws"].min(), "epoch_s"].values[0]
    df["speedup"] = base / df["epoch_s"]
    return df


# ── Figure 1: accuracy per seed (dense vs IST k=4), choose epoch set ─────────
def fig_accuracy_per_seed(df, tags, out_dir, suffix="", title_suffix=""):
    seeds = sorted(df[df["tag"].isin(tags)]["seed"].unique())
    n = len(tags)
    x = np.arange(len(seeds))
    w = 0.75 / n

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, tag in enumerate(tags):
        vals = [df[(df["tag"]==tag)&(df["seed"]==s)]["test_acc"].mean()
                if not df[(df["tag"]==tag)&(df["seed"]==s)].empty else float("nan")
                for s in seeds]
        offset = (i - n/2 + 0.5) * w
        bars = ax.bar(x + offset, vals, w,
                      label=LABELS.get(tag, tag),
                      color=COLORS.get(tag, f"C{i}"),
                      alpha=0.88, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.04,
                        f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"seed={s}" for s in seeds])
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title(f"IST vs Dense — Test Accuracy{title_suffix}")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ymin = df[df["tag"].isin(tags)]["test_acc"].min()
    ymax = df[df["tag"].isin(tags)]["test_acc"].max()
    ax.set_ylim(max(0, ymin - 0.8), ymax + 1.0)
    plt.tight_layout()
    path = os.path.join(out_dir, f"ist_accuracy_per_seed{suffix}.png")
    plt.savefig(path, dpi=150); print(f"Saved {path}"); plt.close()


# ── Figure 2: epoch time per seed ────────────────────────────────────────────
def fig_epoch_time_per_seed(df, tags, out_dir, suffix="", title_suffix=""):
    seeds = sorted(df[df["tag"].isin(tags)]["seed"].unique())
    n = len(tags)
    x = np.arange(len(seeds))
    w = 0.75 / n

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, tag in enumerate(tags):
        vals = [df[(df["tag"]==tag)&(df["seed"]==s)]["epoch_s"].mean()
                if not df[(df["tag"]==tag)&(df["seed"]==s)].empty else float("nan")
                for s in seeds]
        offset = (i - n/2 + 0.5) * w
        bars = ax.bar(x + offset, vals, w,
                      label=LABELS.get(tag, tag),
                      color=COLORS.get(tag, f"C{i}"),
                      alpha=0.88, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                        f"{v:.0f}s", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"seed={s}" for s in seeds])
    ax.set_ylabel("Epoch Time (s)")
    ax.set_title(f"IST vs Dense — Epoch Time{title_suffix}")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ymin = df[df["tag"].isin(tags)]["epoch_s"].min()
    ymax = df[df["tag"].isin(tags)]["epoch_s"].max()
    ax.set_ylim(max(0, ymin - 20), ymax + 30)
    plt.tight_layout()
    path = os.path.join(out_dir, f"ist_epoch_time_per_seed{suffix}.png")
    plt.savefig(path, dpi=150); print(f"Saved {path}"); plt.close()


# ── Figure 3: k-value ablation (seed=42 only, 1 epoch) ───────────────────────
def fig_k_ablation(df, out_dir):
    seed = 42
    tags = ["dense_k1", "ist_k1", "ist_k4"]
    sub = df[df["seed"] == seed]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))

    # accuracy
    ax = axes[0]
    vals = [sub[sub["tag"]==t]["test_acc"].mean() for t in tags]
    bars = ax.bar(range(len(tags)), vals,
                  color=[COLORS.get(t, f"C{i}") for i, t in enumerate(tags)],
                  alpha=0.88, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03,
                f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels([LABELS.get(t, t) for t in tags])
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("k-value Ablation — Accuracy\n(seed=42, 1 epoch)")
    ax.set_ylim(max(0, min(vals)-0.5), max(vals)+0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    # epoch time
    ax = axes[1]
    vals = [sub[sub["tag"]==t]["epoch_s"].mean() for t in tags]
    bars = ax.bar(range(len(tags)), vals,
                  color=[COLORS.get(t, f"C{i}") for i, t in enumerate(tags)],
                  alpha=0.88, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                f"{v:.0f}s", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels([LABELS.get(t, t) for t in tags])
    ax.set_ylabel("Epoch Time (s)")
    ax.set_title("k-value Ablation — Epoch Time\n(seed=42, 1 epoch)")
    ax.set_ylim(max(0, min(vals)-10), max(vals)+20)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    path = os.path.join(out_dir, "ist_k_ablation.png")
    plt.savefig(path, dpi=150); print(f"Saved {path}"); plt.close()


# ── Figure 4: accuracy gain (IST k=4 - dense) per seed, 1ep vs 2ep ──────────
def fig_accuracy_gain(df_1ep, df_2ep, out_dir):
    seeds = [42, 43, 44]
    gains_1ep, gains_2ep = [], []
    for s in seeds:
        d1 = df_1ep[(df_1ep["tag"]=="dense_k1")&(df_1ep["seed"]==s)]["test_acc"].mean()
        i1 = df_1ep[(df_1ep["tag"]=="ist_k4")  &(df_1ep["seed"]==s)]["test_acc"].mean()
        d2 = df_2ep[(df_2ep["tag"]=="dense_k1")&(df_2ep["seed"]==s)]["test_acc"].mean()
        i2 = df_2ep[(df_2ep["tag"]=="ist_k4")  &(df_2ep["seed"]==s)]["test_acc"].mean()
        gains_1ep.append(i1 - d1)
        gains_2ep.append(i2 - d2)

    x = np.arange(len(seeds))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars1 = ax.bar(x - w/2, gains_1ep, w, label="1 epoch",
                   color="#4878d0", alpha=0.85, edgecolor="white")
    bars2 = ax.bar(x + w/2, gains_2ep, w, label="2 epochs",
                   color="#6acc65", alpha=0.85, edgecolor="white")
    for bars, gains in [(bars1, gains_1ep), (bars2, gains_2ep)]:
        for bar, v in zip(bars, gains):
            ypos = bar.get_height() + (0.01 if v >= 0 else -0.04)
            va   = "bottom" if v >= 0 else "top"
            ax.text(bar.get_x()+bar.get_width()/2, ypos,
                    f"{v:+.2f}pp", ha="center", va=va, fontsize=8.5)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"seed={s}" for s in seeds])
    ax.set_ylabel("Accuracy Gain: IST k=4 − Dense (pp)")
    ax.set_title("IST k=4 Accuracy Gain over Dense\n(Tiny-ImageNet, world_size=2)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    path = os.path.join(out_dir, "ist_accuracy_gain.png")
    plt.savefig(path, dpi=150); print(f"Saved {path}"); plt.close()


# ── Figure 5: MPI epoch time vs world_size (non-monotone) ────────────────────
def fig_mpi_epoch_time(df_mpi, out_dir):
    df = df_mpi.sort_values("ws")
    ws = df["ws"].values
    t  = df["epoch_s"].values
    t_ws1 = t[0]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(ws, t, "o-", color="#4878d0", linewidth=2, markersize=8, label="IST k=4 (measured)")
    for w, v in zip(ws, t):
        ax.annotate(f"{v:.0f}s", (w, v),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)

    # ideal scaling reference
    ws_ideal = np.array(ws, dtype=float)
    ax.plot(ws_ideal, t_ws1 / ws_ideal, "k--", linewidth=1, alpha=0.5, label="Ideal linear")

    ax.set_xlabel("MPI World Size (# processes)")
    ax.set_ylabel("Epoch Time (s)")
    ax.set_title("MPI Scaling — Epoch Time\n(IST k=4, Tiny-ImageNet, seed=42, 1 epoch)")
    ax.set_xticks(ws)
    ax.legend()
    ax.grid(linestyle="--", alpha=0.45)

    # annotate ws8 degradation
    ax.annotate("ws8: +18.4% vs ws1\n(over-parallelised)",
                xy=(8, t[-1]), xytext=(5.5, t[-1]+15),
                arrowprops=dict(arrowstyle="->", color="crimson"),
                color="crimson", fontsize=9)

    plt.tight_layout()
    path = os.path.join(out_dir, "mpi_epoch_time.png")
    plt.savefig(path, dpi=150); print(f"Saved {path}"); plt.close()


# ── Figure 6: MPI speedup ─────────────────────────────────────────────────────
def fig_mpi_speedup(df_mpi, out_dir):
    df = df_mpi.sort_values("ws")
    ws = df["ws"].values

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(ws, ws.astype(float), "k--", linewidth=1, alpha=0.5, label="Ideal linear")
    ax.plot(ws, df["speedup"].values, "o-", color="#4878d0",
            linewidth=2, markersize=8, label="IST k=4 (measured)")
    for w, v in zip(ws, df["speedup"].values):
        ax.annotate(f"{v:.2f}×", (w, v),
                    textcoords="offset points", xytext=(5, 4), fontsize=9)

    ax.set_xlabel("MPI World Size (# processes)")
    ax.set_ylabel("Speedup vs ws=1")
    ax.set_title("MPI Scaling — Speedup\n(IST k=4, Tiny-ImageNet, seed=42, 1 epoch)")
    ax.set_xticks(ws)
    ax.legend()
    ax.grid(linestyle="--", alpha=0.45)
    plt.tight_layout()
    path = os.path.join(out_dir, "mpi_speedup.png")
    plt.savefig(path, dpi=150); print(f"Saved {path}"); plt.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv_1ep",  default="/tmp/ist_summary_1ep.csv")
    p.add_argument("--csv_2ep",  default="/tmp/ist_summary_2ep.csv")
    p.add_argument("--csv_mpi",  default="/tmp/ist_mpi_scaling.csv")
    p.add_argument("--out_dir",  default="output/ExperienceIST")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df1 = load_ist(args.csv_1ep)
    df2 = load_ist(args.csv_2ep)
    dfm = load_mpi(args.csv_mpi)

    # Fig 1a/b: accuracy per seed (dense vs ist_k4) — 1ep and 2ep
    fig_accuracy_per_seed(df1, ["dense_k1","ist_k4"], args.out_dir,
                          suffix="_1ep", title_suffix="\n(1 epoch, world_size=2)")
    fig_accuracy_per_seed(df2, ["dense_k1","ist_k4"], args.out_dir,
                          suffix="_2ep", title_suffix="\n(2 epochs, world_size=2)")

    # Fig 2: epoch time per seed — 2ep (2ep 数据更稳定)
    fig_epoch_time_per_seed(df2, ["dense_k1","ist_k4"], args.out_dir,
                            suffix="_2ep", title_suffix="\n(2 epochs, world_size=2)")

    # Fig 3: k-value ablation (seed=42, 1ep)
    fig_k_ablation(df1, args.out_dir)

    # Fig 4: accuracy gain (+/-pp) per seed, 1ep vs 2ep
    fig_accuracy_gain(df1, df2, args.out_dir)

    # Fig 5: MPI epoch time (non-monotone curve)
    fig_mpi_epoch_time(dfm, args.out_dir)

    # Fig 6: MPI speedup
    fig_mpi_speedup(dfm, args.out_dir)

    print(f"\nAll figures saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
