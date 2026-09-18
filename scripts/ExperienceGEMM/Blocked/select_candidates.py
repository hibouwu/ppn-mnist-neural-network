#!/usr/bin/env python3
"""
Select top-N candidates from screening_small results for use in rescreen_large.

Selection criterion
-------------------
Reads the *aggregates* CSV produced by summarize.py
(output/.../summary/screening_small_aggregates.csv) which already contains
mean_time_us_across_threads per (size, param_tuple).

At the reference size (default: largest size in the data, typically 512),
param_tuples are ranked ascending by mean_time_us_across_threads, and the top
N are kept.

Note: this criterion weights all thread counts equally. If a later report cares
only about a specific thread count (e.g. threads=8 in production), rerun with
the screening_small_summary.csv and filter manually, or adjust --ref-size and
examine the summary CSV directly.

The output CSV is written into the rescreen_large directory so that
rescreen_large.sh can be invoked without any extra argument juggling.

Usage
-----
    python3 select_candidates.py omp_blocked        [--top-n 3] [--ref-size 512]
    python3 select_candidates.py omp_blocked_packb  [--top-n 3] [--ref-size 512]
    python3 select_candidates.py omp_blocked_packab [--top-n 5] [--ref-size 512]
    python3 select_candidates.py all                [--top-n 3]

Reads:
    output/ExperienceGEMM/Blocked/<impl>/summary/screening_small_aggregates.csv

Writes:
    output/ExperienceGEMM/Blocked/<impl>/rescreen_large/candidates.csv

The candidates.csv format matches what rescreen_large.sh expects:
  - omp_blocked / omp_blocked_packb  →  columns: implementation, block_size
  - omp_blocked_packab               →  columns: implementation, pack_m, pack_n, pack_k
"""

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_BASE = REPO_ROOT / "output" / "ExperienceGEMM" / "Blocked"

IMPLS = ["omp_blocked", "omp_blocked_packb", "omp_blocked_packab"]


def _aggregates_path(impl: str) -> Path:
    return OUT_BASE / impl / "summary" / "screening_small_aggregates.csv"


def _candidates_path(impl: str) -> Path:
    return OUT_BASE / impl / "rescreen_large" / "candidates.csv"


def _parse_param(impl: str, param_tuple: str) -> dict:
    """Reconstruct the original parameter dict from a param_tuple string."""
    parts = dict(p.split("=") for p in param_tuple.split("_") if "=" in p)
    if impl in ("omp_blocked", "omp_blocked_packb"):
        return {"block_size": parts["bs"]}
    return {"pack_m": parts["Mc"], "pack_n": parts["Nc"], "pack_k": parts["Kc"]}


def select(impl: str, top_n: int, ref_size: int | None):
    src = _aggregates_path(impl)
    if not src.exists():
        print(f"  [SKIP] {src} not found – run summarize.py first", file=sys.stderr)
        return None

    with open(src, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r.get("mean_time_us_across_threads", "") not in ("", "ERR")]

    if not rows:
        print(f"  [SKIP] {src} is empty", file=sys.stderr)
        return None

    all_sizes = sorted({int(r["size"]) for r in rows})
    chosen_ref = ref_size if ref_size is not None else max(all_sizes)
    if chosen_ref not in all_sizes:
        print(f"  [WARN] ref_size={chosen_ref} not in data {all_sizes}, "
              f"using max={max(all_sizes)}", file=sys.stderr)
        chosen_ref = max(all_sizes)

    ref_rows = [r for r in rows if int(r["size"]) == chosen_ref]
    if not ref_rows:
        print(f"  [SKIP] no rows for size={chosen_ref}", file=sys.stderr)
        return None

    # Already aggregated across threads; sort by mean_time_us_across_threads
    ref_rows.sort(key=lambda r: float(r["mean_time_us_across_threads"]))
    selected = ref_rows[:top_n]

    print(f"  [{impl}] ref_size={chosen_ref}, "
          f"{len(ref_rows)} param_tuples → top {len(selected)}:")
    for r in selected:
        print(f"    {r['param_tuple']:40s}  "
              f"mean_time_us={r['mean_time_us_across_threads']}  "
              f"best={r['best_time_us']}@threads={r['best_threads']}")

    out_path = _candidates_path(impl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if impl in ("omp_blocked", "omp_blocked_packb"):
        fieldnames = ["implementation", "block_size"]
    else:
        fieldnames = ["implementation", "pack_m", "pack_n", "pack_k"]

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for r in selected:
            params = _parse_param(impl, r["param_tuple"])
            writer.writerow({"implementation": impl, **params})

    print(f"  -> {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Select top-N candidates from screening_small for rescreen_large."
    )
    parser.add_argument("impl", choices=IMPLS + ["all"])
    parser.add_argument("--top-n", type=int, default=3,
                        help="Number of top candidates to keep (default: 3)")
    parser.add_argument("--ref-size", type=int, default=None,
                        help="Reference matrix size for ranking (default: largest in data)")
    args = parser.parse_args()

    impls = IMPLS if args.impl == "all" else [args.impl]
    for impl in impls:
        print(f"\n=== {impl} ===")
        select(impl, args.top_n, args.ref_size)


if __name__ == "__main__":
    main()
