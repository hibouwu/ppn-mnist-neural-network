#!/usr/bin/env python3

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CSV_PATH = Path("output/ExperienceGEMM/gotoblas_avx2_real_shapes_nn_fastpath.csv")
RATIO_HEATMAP_OUT = Path("output/ExperienceGEMM/gotoblas_avx2_nn_fastpath_real_shapes_ratio_heatmap.png")
PREFERRED_THREADS = [1, 2, 4, 8]
FAMILY_LABELS = {
    "mlp": "mlp",
    "cnn": "cnn_forward_fc",
    "cnn_backward": "cnn_backward_dX",
}
FAMILIES = ["mlp", "cnn", "cnn_backward"]
EXCLUDED_SCENARIO_PREFIXES = (
    "cnn_conv1_fwd_",
    "cnn_conv2_fwd_",
    "cnn_conv1_dW_",
    "cnn_conv2_dW_",
)


def load_rows(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def to_float(value: str):
    if value in ("", "N/A"):
        return None
    return float(value)


def natural_sort_key(text: str):
    parts = []
    current = ""
    is_digit = False
    for ch in text:
        if ch.isdigit():
            if current and not is_digit:
                parts.append(current)
                current = ""
            current += ch
            is_digit = True
        else:
            if current and is_digit:
                parts.append(int(current))
                current = ""
            current += ch
            is_digit = False
    if current:
        parts.append(int(current) if is_digit else current)
    return parts


def scenario_group_order(scenario: str):
    ordered_prefixes = [
        "mlp_fc1_b",
        "mlp_fc1_hidden64_b",
        "mlp_fc1_hidden256_b",
        "mlp_fc2_b",
        "cnn_fc1_b",
        "cnn_fc1_wide_b",
        "cnn_fc2_b",
        "cnn_fc2_smallk_b",
        "cnn_fc3_b",
        "cnn_conv1_dX_b",
        "cnn_conv2_dX_b",
    ]
    for idx, prefix in enumerate(ordered_prefixes):
        if scenario.startswith(prefix):
            return idx
    return len(ordered_prefixes)


def is_excluded_scenario(scenario: str):
    return any(scenario.startswith(prefix) for prefix in EXCLUDED_SCENARIO_PREFIXES)


def filter_rows(rows):
    return [row for row in rows if not is_excluded_scenario(row["Scenario"])]


def ratio_table(rows):
    indexed = {}
    for row in rows:
        key = (
            row["Family"],
            row["Scenario"],
            int(row["Batch"]),
            int(row["Threads"]),
            row["KernelShape"],
        )
        indexed[key] = row

    table = {}
    for row in rows:
        family = row["Family"]
        scenario = row["Scenario"]
        batch = int(row["Batch"])
        thread = int(row["Threads"])
        row_4x16 = indexed.get((family, scenario, batch, thread, "avx2_4x16"))
        row_8x8 = indexed.get((family, scenario, batch, thread, "avx2_8x8"))
        if row_4x16 is None or row_8x8 is None:
            continue
        time_4x16 = to_float(row_4x16["Time_us"])
        time_8x8 = to_float(row_8x8["Time_us"])
        if time_4x16 in (None, 0.0) or time_8x8 is None:
            continue
        table[(family, scenario, batch, thread)] = time_8x8 / time_4x16
    return table


def plot_heatmap(rows, ratios):
    family_rows = {family: [] for family in FAMILIES}
    for row in rows:
        if row["KernelShape"] != "avx2_4x16":
            continue
        family_rows[row["Family"]].append(row)

    fig, axes = plt.subplots(
        len(FAMILIES),
        1,
        figsize=(10.5, 3.0 * len(FAMILIES) + 1.0),
        constrained_layout=True,
        squeeze=False,
    )

    image = None
    for idx, family in enumerate(FAMILIES):
        ax = axes[idx][0]
        base_rows = family_rows.get(family, [])
        scenario_keys = sorted(
            {(row["Scenario"], int(row["Batch"])) for row in base_rows},
            key=lambda item: (scenario_group_order(item[0]), item[1], natural_sort_key(item[0])),
        )
        matrix = np.full((len(scenario_keys), len(PREFERRED_THREADS)), np.nan)
        labels = []
        for r, (scenario, batch) in enumerate(scenario_keys):
            example_row = next(
                row for row in base_rows if row["Scenario"] == scenario and int(row["Batch"]) == batch
            )
            labels.append(f"b{batch}  {scenario}  [{example_row['M']}x{example_row['K']}x{example_row['N']}]")
            for c, thread in enumerate(PREFERRED_THREADS):
                value = ratios.get((family, scenario, batch, thread))
                if value is not None:
                    matrix[r, c] = value

        image = ax.imshow(
            matrix,
            aspect="auto",
            cmap="RdYlGn",
            vmin=0.85,
            vmax=1.25,
        )
        ax.set_title(f"{FAMILY_LABELS[family]}: time(8x8) / time(4x16)")
        ax.set_xticks(range(len(PREFERRED_THREADS)), [str(t) for t in PREFERRED_THREADS])
        ax.set_xlabel("Threads")
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(axis="y", labelsize=7)

    if image is not None:
        cbar = fig.colorbar(image, ax=axes[:, 0], shrink=0.96, pad=0.01)
        cbar.set_label("Runtime Ratio")
    fig.suptitle("NN Fast-Path Real Shapes: Runtime Ratio Heatmap ( > 1 means 4x16 faster )", fontsize=14)
    RATIO_HEATMAP_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(RATIO_HEATMAP_OUT, dpi=180)


def main():
    rows = load_rows(CSV_PATH)
    if not rows:
        raise SystemExit(f"No rows found in {CSV_PATH}")
    rows = filter_rows(rows)
    ratios = ratio_table(rows)
    plot_heatmap(rows, ratios)
    print(f"Saved plot to {RATIO_HEATMAP_OUT}")


if __name__ == "__main__":
    main()
