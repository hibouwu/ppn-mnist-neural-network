#!/usr/bin/env python3
"""Plot a compact heatmap for round-1 and round-2 uplift summaries."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


UNIT_ORDER = [
    "fc_forward_mainstream_nn",
    "fc_wide_output_nn",
    "conv1_dX",
    "conv2_dX",
    "cnn_smallk32",
]

DISPLAY_NAMES = {
    "fc_forward_mainstream_nn": "fc_forward_mainstream_nn",
    "fc_wide_output_nn": "fc_wide_output_nn",
    "conv1_dX": "conv1_dX",
    "conv2_dX": "conv2_dX",
    "cnn_smallk32": "cnn_smallk32",
}


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_output = (
        script_dir.parent.parent
        / "output"
        / "regression"
        / "gotoblas_nn_round1_round2_summary_heatmap.png"
    )
    parser = argparse.ArgumentParser(description="Plot round-1 and round-2 summary heatmap.")
    parser.add_argument("--round1", type=Path, required=True, help="Round-1 summary CSV path.")
    parser.add_argument("--round2", type=Path, required=True, help="Round-2 summary CSV path.")
    parser.add_argument("--output", type=Path, default=default_output, help="Output PNG path.")
    return parser.parse_args()


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        fail(f"input file does not exist: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            fail(f"input file has no header: {path}")
        rows = list(reader)
    if not rows:
        fail(f"input file has no data rows: {path}")
    return rows


def index_by_unit(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        unit_id = row.get("unit_id", "").strip()
        if not unit_id:
            fail("encountered row with empty unit_id")
        out[unit_id] = row
    return out


def build_matrix(
    round1_by_unit: dict[str, dict[str, str]],
    round2_by_unit: dict[str, dict[str, str]],
) -> tuple[np.ndarray, list[str], list[str], list[str]]:
    matrix = []
    labels = []
    role_labels = []
    missing = []
    for unit_id in UNIT_ORDER:
        r1 = round1_by_unit.get(unit_id)
        r2 = round2_by_unit.get(unit_id)
        if r1 is None or r2 is None:
            missing.append(unit_id)
            continue
        try:
            row = [
                float(r1["min_uplift_pct"]),
                float(r1["max_uplift_pct"]),
                float(r2["min_uplift_pct"]),
                float(r2["max_uplift_pct"]),
            ]
        except (KeyError, ValueError) as exc:
            fail(f"failed to parse uplift values for {unit_id}: {exc}")
        matrix.append(row)
        labels.append(DISPLAY_NAMES.get(unit_id, unit_id))
        role_labels.append(r2.get("validation_roles", ""))
    if missing:
        fail(f"missing units in summary tables: {', '.join(missing)}")
    columns = ["R1 min", "R1 max", "R2 min", "R2 max"]
    return np.array(matrix, dtype=float), labels, columns, role_labels


def draw_heatmap(
    matrix: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    role_labels: list[str],
    output: Path,
) -> None:
    vmin = max(1.0, float(np.min(matrix)))
    vmax = float(np.max(matrix))
    norm = LogNorm(vmin=vmin, vmax=vmax) if vmax > vmin else None

    fig, ax = plt.subplots(figsize=(10.8, 5.6), constrained_layout=True)
    im = ax.imshow(matrix, cmap="YlOrRd", norm=norm, aspect="auto")

    ax.set_xticks(np.arange(len(col_labels)), labels=col_labels)
    ax.set_yticks(np.arange(len(row_labels)), labels=row_labels)
    ax.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True)
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            text_color = "black" if (norm(value) if norm else 0.5) < 0.62 else "white"
            ax.text(j, i, f"{value:.2f}%", ha="center", va="center", color=text_color, fontsize=9)

    ax.set_title("GotoBLAS NN Fast Path: Round-1 / Round-2 Uplift Summary", pad=14, fontsize=13)
    ax.set_xlabel("Measured summary columns")

    for i, role in enumerate(role_labels):
        role_text = role.replace("out_of_regression_set_validation", "out_of_reg_set_val")
        ax.text(
            matrix.shape[1] + 0.12,
            i,
            role_text,
            va="center",
            ha="left",
            fontsize=8.5,
            color="#374151",
            transform=ax.transData,
            clip_on=False,
        )

    ax.text(
        matrix.shape[1] + 0.12,
        -0.85,
        "Round-2 role",
        va="center",
        ha="left",
        fontsize=9,
        color="#111827",
        fontweight="bold",
        transform=ax.transData,
        clip_on=False,
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.92, pad=0.03)
    cbar.set_label("Uplift pct (log color scale)")

    fig.text(
        0.015,
        0.02,
        "Round-2 family rows are out-of-regression-set validation, not clean holdout. "
        "Large subgroup uplift should be interpreted as strong baseline mismatch / subgroup support, "
        "not a direct default-switch gain claim.",
        fontsize=8.5,
        color="#4b5563",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    round1_rows = load_rows(args.round1)
    round2_rows = load_rows(args.round2)
    matrix, row_labels, col_labels, role_labels = build_matrix(
        index_by_unit(round1_rows),
        index_by_unit(round2_rows),
    )
    draw_heatmap(matrix, row_labels, col_labels, role_labels, args.output)
    print(f"Wrote {args.output}")
    print(f"rows={matrix.shape[0]}")
    print(f"cols={matrix.shape[1]}")


if __name__ == "__main__":
    main()
