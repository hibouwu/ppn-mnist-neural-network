#!/usr/bin/env python3

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CSV_PATH = Path("output/ExperienceGEMM/openblas_vs_gotoblas_real_shapes_threads8.csv")
OUT_PATH = Path("output/ExperienceGEMM/openblas_vs_gotoblas_real_shapes_threads8.png")

FAMILY_ORDER = ["mlp", "cnn", "cnn_backward"]
FAMILY_LABELS = {
    "mlp": "MLP FC",
    "cnn": "CNN FC",
    "cnn_backward": "CNN backward dX",
}
FAMILY_COLORS = {
    "mlp": "#4C78A8",
    "cnn": "#F58518",
    "cnn_backward": "#54A24B",
}
IMPL_ORDER = ["blas", "omp_gotoblas_avx2"]
IMPL_LABELS = {
    "blas": "OpenBLAS",
    "omp_gotoblas_avx2": "omp_gotoblas_avx2",
}
IMPL_COLORS = {
    "blas": "#2F2F2F",
    "omp_gotoblas_avx2": "#C44E52",
}


def scenario_sort_key(row: pd.Series):
    scenario = row["scenario"]
    batch = int(row["batch"])
    return (FAMILY_ORDER.index(row["family"]), scenario, batch)


def load_frame() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise SystemExit(f"Missing input CSV: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    numeric_cols = ["batch", "m", "k", "n", "threads", "pack_k", "mean_s", "gflops"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["impl"].isin(IMPL_ORDER)].copy()
    if df.empty:
        raise SystemExit(f"No usable rows found in {CSV_PATH}")

    return df


def pivot_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows = (
        df.pivot_table(
            index=["scenario", "family", "batch", "m", "k", "n"],
            columns="impl",
            values="gflops",
            aggfunc="first",
        )
        .reset_index()
        .dropna(subset=IMPL_ORDER)
    )
    rows["ratio"] = rows["omp_gotoblas_avx2"] / rows["blas"]
    rows = rows.sort_values(
        by=["family", "scenario", "batch"],
        key=lambda s: s.map({name: idx for idx, name in enumerate(FAMILY_ORDER)}) if s.name == "family" else s,
    ).copy()
    return rows


def build_labels(rows: pd.DataFrame) -> list[str]:
    labels = []
    for _, row in rows.iterrows():
        labels.append(f"{row['scenario']}  [{int(row['m'])}x{int(row['k'])}x{int(row['n'])}]")
    return labels


def family_spans(rows: pd.DataFrame):
    spans = []
    start = 0
    for family in FAMILY_ORDER:
        family_rows = rows[rows["family"] == family]
        if family_rows.empty:
            continue
        end = start + len(family_rows)
        spans.append((family, start, end))
        start = end
    return spans


def add_family_bands(ax, rows: pd.DataFrame):
    for family, start, end in family_spans(rows):
        ax.axvspan(start - 0.5, end - 0.5, color=FAMILY_COLORS[family], alpha=0.06, lw=0)
        ax.text(
            (start + end - 1) / 2.0,
            1.01,
            FAMILY_LABELS[family],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=10,
            color=FAMILY_COLORS[family],
            fontweight="bold",
        )


def main():
    df = load_frame()
    rows = pivot_frame(df)
    labels = build_labels(rows)
    x = np.arange(len(rows))
    width = 0.38

    fig, (ax_abs, ax_ratio) = plt.subplots(
        2,
        1,
        figsize=(24, 12),
        constrained_layout=True,
        height_ratios=[2.4, 1.2],
    )

    ax_abs.bar(
        x - width / 2,
        rows["blas"],
        width=width,
        color=IMPL_COLORS["blas"],
        label=IMPL_LABELS["blas"],
    )
    ax_abs.bar(
        x + width / 2,
        rows["omp_gotoblas_avx2"],
        width=width,
        color=IMPL_COLORS["omp_gotoblas_avx2"],
        label=IMPL_LABELS["omp_gotoblas_avx2"],
    )
    add_family_bands(ax_abs, rows)
    ax_abs.set_ylabel("GFLOPS")
    ax_abs.set_title("OpenBLAS vs omp_gotoblas_avx2 on Real NN GEMM Shapes (8 threads)")
    ax_abs.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_abs.legend(loc="upper right")
    ax_abs.set_xlim(-0.8, len(rows) - 0.2)

    ratio_colors = [FAMILY_COLORS[f] for f in rows["family"]]
    ax_ratio.scatter(x, rows["ratio"], c=ratio_colors, s=42, zorder=3)
    ax_ratio.axhline(1.0, color="#444444", linestyle="--", linewidth=1.2)
    add_family_bands(ax_ratio, rows)
    ax_ratio.set_ylabel("Goto / OpenBLAS")
    ax_ratio.set_xlabel("Scenario")
    ax_ratio.set_ylim(0, max(2.7, rows["ratio"].max() * 1.08))
    ax_ratio.grid(True, axis="y", linestyle="--", alpha=0.35)

    ax_ratio.set_xticks(x)
    ax_ratio.set_xticklabels(labels, rotation=70, ha="right", fontsize=8)
    ax_abs.set_xticks(x)
    ax_abs.set_xticklabels([])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
