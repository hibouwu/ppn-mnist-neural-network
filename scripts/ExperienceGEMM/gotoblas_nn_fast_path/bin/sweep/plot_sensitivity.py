#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot family-level sensitivity slices from sweep CSV.")
    parser.add_argument("--input", type=Path, required=True, help="Sweep CSV path.")
    parser.add_argument("--output-dir", type=Path, required=True, help="PNG output directory.")
    parser.add_argument("--baseline-kernel", default="avx2_8x8")
    parser.add_argument("--baseline-kc", default="128")
    parser.add_argument("--baseline-threads", default="4")
    parser.add_argument("--baseline-pack-m", default="256")
    parser.add_argument("--baseline-pack-n", default="256")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(f"matplotlib not available: {exc}")

    rows = load_rows(args.input)
    by_family: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_family[row["family_id"]].append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    params = ["kernel", "kc", "threads", "pack_m", "pack_n"]
    baselines = {
        "kernel": args.baseline_kernel,
        "kc": args.baseline_kc,
        "threads": args.baseline_threads,
        "pack_m": args.baseline_pack_m,
        "pack_n": args.baseline_pack_n,
    }

    for family_id, family_rows in sorted(by_family.items()):
        for param in params:
            grouped: dict[str, list[float]] = defaultdict(list)
            for row in family_rows:
                if param != "kernel" and row["kernel"] != args.baseline_kernel:
                    continue
                if param != "kc" and row["kc"] != args.baseline_kc:
                    continue
                if param != "threads" and row["threads"] != args.baseline_threads:
                    continue
                if param != "pack_m" and row["pack_m"] != args.baseline_pack_m:
                    continue
                if param != "pack_n" and row["pack_n"] != args.baseline_pack_n:
                    continue
                grouped[row[param]].append(float(row["gflops"]))

            if not grouped:
                continue

            labels = sorted(grouped.keys(), key=lambda x: (len(x), x) if not x.isdigit() else (0, int(x)))
            values = [sum(grouped[label]) / len(grouped[label]) for label in labels]
            colors = ["#d62728" if label == baselines[param] else "#1f77b4" for label in labels]

            plt.figure(figsize=(8, 4.5))
            plt.bar(labels, values, color=colors)
            plt.title(f"{family_id} - {param} sensitivity")
            plt.xlabel(param)
            plt.ylabel("Mean GFLOPS across representative shapes")
            plt.tight_layout()
            out = args.output_dir / f"{family_id}_{param}_sensitivity.png"
            plt.savefig(out, dpi=160)
            plt.close()
            print(out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
