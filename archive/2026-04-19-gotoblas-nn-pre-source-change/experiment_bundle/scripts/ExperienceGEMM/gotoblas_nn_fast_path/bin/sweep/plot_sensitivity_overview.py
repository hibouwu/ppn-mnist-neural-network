#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a compact overview plot for sensitivity results.")
    parser.add_argument("--input", type=Path, required=True, help="Sensitivity CSV path.")
    parser.add_argument("--output", type=Path, required=True, help="PNG output path.")
    parser.add_argument("--audit-input", type=Path, default=None,
                        help="Optional param-audit CSV (gotoblas_nn_family_param_audit.csv) "
                             "to show absolute delta in uplift cells.")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise SystemExit(f"matplotlib/numpy not available: {exc}")

    rows = load_rows(args.input)
    families = sorted({row["family_id"] for row in rows})
    params = ["kernel", "threads", "kc", "pack_m", "pack_n"]

    # Optional audit data for absolute delta display
    audit_lookup: dict[tuple[str, str], dict[str, str]] = {}
    if args.audit_input is not None and args.audit_input.exists():
        audit_rows = load_rows(args.audit_input)
        audit_lookup = {(r["family_id"], r["parameter"]): r for r in audit_rows}

    uplift = np.zeros((len(families), len(params)))
    klass = np.zeros((len(families), len(params)))
    label_text = [["" for _ in params] for _ in families]

    class_map = {"weak": 0.0, "borderline": 1.0, "strong": 2.0}

    row_lookup = {(row["family_id"], row["parameter"]): row for row in rows}

    for i, family in enumerate(families):
        for j, param in enumerate(params):
            row = row_lookup.get((family, param))
            if row is None:
                uplift[i, j] = 0.0
                klass[i, j] = 0.0
                label_text[i][j] = "-"
                continue
            uplift[i, j] = float(row["uplift_pct"])
            klass[i, j] = class_map.get(row["sensitivity"], 0.0)
            best = row["best_value"]
            base = row["baseline_value"]
            label_text[i][j] = best if best == base else f"{base}->{best}"

    fig, axes = plt.subplots(3, 1, figsize=(11, 10.5), constrained_layout=True)

    im0 = axes[0].imshow(uplift, cmap="YlOrRd", aspect="auto")
    axes[0].set_title("Family x Parameter Uplift (%)")
    axes[0].set_xticks(range(len(params)), params)
    axes[0].set_yticks(range(len(families)), families)
    for i in range(len(families)):
        for j in range(len(params)):
            cell_label = f"{uplift[i, j]:.1f}"
            audit_row = audit_lookup.get((families[i], params[j]))
            if audit_row and "absolute_delta_gflops" in audit_row:
                abs_d = float(audit_row["absolute_delta_gflops"])
                sign = "+" if abs_d >= 0 else ""
                cell_label = f"+{uplift[i, j]:.1f}%\n{sign}{abs_d:.1f} GFLOPS"
            axes[0].text(j, i, cell_label, ha="center", va="center",
                         fontsize=7 if audit_lookup else 9)
    fig.colorbar(im0, ax=axes[0], fraction=0.025, pad=0.02)

    im1 = axes[1].imshow(klass, cmap="RdYlGn", vmin=0.0, vmax=2.0, aspect="auto")
    axes[1].set_title("Sensitivity Class")
    axes[1].set_xticks(range(len(params)), params)
    axes[1].set_yticks(range(len(families)), families)
    class_label = {0.0: "weak", 1.0: "borderline", 2.0: "strong"}
    for i in range(len(families)):
        for j in range(len(params)):
            axes[1].text(j, i, class_label.get(klass[i, j], "-"), ha="center", va="center", fontsize=9)
    cbar = fig.colorbar(im1, ax=axes[1], fraction=0.025, pad=0.02)
    cbar.set_ticks([0.0, 1.0, 2.0], labels=["weak", "borderline", "strong"])

    im2 = axes[2].imshow([[0.0 for _ in params] for _ in families], cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto")
    axes[2].set_title("Baseline -> Best Value")
    axes[2].set_xticks(range(len(params)), params)
    axes[2].set_yticks(range(len(families)), families)
    for i in range(len(families)):
        for j in range(len(params)):
            axes[2].text(j, i, label_text[i][j], ha="center", va="center", fontsize=9)
    fig.colorbar(im2, ax=axes[2], fraction=0.025, pad=0.02)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
