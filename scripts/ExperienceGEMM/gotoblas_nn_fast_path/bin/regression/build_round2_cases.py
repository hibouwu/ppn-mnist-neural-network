#!/usr/bin/env python3
"""Build the fixed round-2 validation case table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


OUTPUT_FIELDS = (
    "unit_id",
    "unit_level",
    "parent_family",
    "scenario",
    "m",
    "k",
    "n",
    "validation_role",
    "baseline_kernel",
    "baseline_kc",
    "baseline_threads",
    "baseline_pack_m",
    "baseline_pack_n",
    "comparison_role",
    "selection_reason",
    "enabled",
    "note",
)


ROUND2_ROWS = (
    {
        "unit_id": "fc_forward_mainstream_nn",
        "unit_level": "family",
        "parent_family": "fc_forward_mainstream_nn",
        "scenario": "mlp_fc1_b32",
        "m": "32",
        "k": "784",
        "n": "128",
        "validation_role": "out_of_regression_set_validation",
        "baseline_kernel": "avx2_8x8",
        "baseline_kc": "128",
        "baseline_threads": "4",
        "baseline_pack_m": "256",
        "baseline_pack_n": "256",
        "comparison_role": "round2_validation",
        "selection_reason": "round-1 regression set external family validation case",
        "enabled": "yes",
        "note": "not a clean holdout; likely present in layer-3 family sweep and used only as out-of-regression-set validation",
    },
    {
        "unit_id": "fc_forward_mainstream_nn",
        "unit_level": "family",
        "parent_family": "fc_forward_mainstream_nn",
        "scenario": "cnn_fc1_b32",
        "m": "32",
        "k": "400",
        "n": "120",
        "validation_role": "out_of_regression_set_validation",
        "baseline_kernel": "avx2_8x8",
        "baseline_kc": "128",
        "baseline_threads": "4",
        "baseline_pack_m": "256",
        "baseline_pack_n": "256",
        "comparison_role": "round2_validation",
        "selection_reason": "round-1 regression set external family validation case",
        "enabled": "yes",
        "note": "not a clean holdout; likely present in layer-3 family sweep and used only as out-of-regression-set validation",
    },
    {
        "unit_id": "fc_wide_output_nn",
        "unit_level": "family",
        "parent_family": "fc_wide_output_nn",
        "scenario": "mlp_fc1_hidden256_b32",
        "m": "32",
        "k": "784",
        "n": "256",
        "validation_role": "out_of_regression_set_validation",
        "baseline_kernel": "avx2_8x8",
        "baseline_kc": "128",
        "baseline_threads": "4",
        "baseline_pack_m": "256",
        "baseline_pack_n": "256",
        "comparison_role": "round2_validation",
        "selection_reason": "round-1 regression set external family validation case",
        "enabled": "yes",
        "note": "not a clean holdout; likely present in layer-3 family sweep and used only as out-of-regression-set validation",
    },
    {
        "unit_id": "fc_wide_output_nn",
        "unit_level": "family",
        "parent_family": "fc_wide_output_nn",
        "scenario": "cnn_fc1_wide_b32",
        "m": "32",
        "k": "400",
        "n": "256",
        "validation_role": "out_of_regression_set_validation",
        "baseline_kernel": "avx2_8x8",
        "baseline_kc": "128",
        "baseline_threads": "4",
        "baseline_pack_m": "256",
        "baseline_pack_n": "256",
        "comparison_role": "round2_validation",
        "selection_reason": "round-1 regression set external family validation case",
        "enabled": "yes",
        "note": "not a clean holdout; likely present in layer-3 family sweep and used only as out-of-regression-set validation",
    },
    {
        "unit_id": "conv1_dX",
        "unit_level": "subgroup",
        "parent_family": "conv_dx_extremely_skinny_k_nn",
        "scenario": "cnn_conv1_dX_b32",
        "m": "25088",
        "k": "6",
        "n": "25",
        "validation_role": "measured_holdout",
        "baseline_kernel": "avx2_8x8",
        "baseline_kc": "128",
        "baseline_threads": "4",
        "baseline_pack_m": "256",
        "baseline_pack_n": "256",
        "comparison_role": "round2_validation",
        "selection_reason": "existing subgroup holdout promoted from planned to measured",
        "enabled": "yes",
        "note": "existing leave-one-batch-out subgroup holdout now executed as measured holdout",
    },
    {
        "unit_id": "conv2_dX",
        "unit_level": "subgroup",
        "parent_family": "conv_dx_extremely_skinny_k_nn",
        "scenario": "cnn_conv2_dX_b32",
        "m": "3200",
        "k": "16",
        "n": "150",
        "validation_role": "measured_holdout",
        "baseline_kernel": "avx2_8x8",
        "baseline_kc": "128",
        "baseline_threads": "4",
        "baseline_pack_m": "256",
        "baseline_pack_n": "256",
        "comparison_role": "round2_validation",
        "selection_reason": "existing subgroup holdout promoted from planned to measured",
        "enabled": "yes",
        "note": "existing leave-one-batch-out subgroup holdout now executed as measured holdout",
    },
    {
        "unit_id": "cnn_smallk32",
        "unit_level": "subgroup",
        "parent_family": "fc_head_small_n_nn",
        "scenario": "cnn_fc2_smallk_b32",
        "m": "32",
        "k": "84",
        "n": "32",
        "validation_role": "measured_holdout",
        "baseline_kernel": "avx2_8x8",
        "baseline_kc": "128",
        "baseline_threads": "4",
        "baseline_pack_m": "256",
        "baseline_pack_n": "256",
        "comparison_role": "round2_validation",
        "selection_reason": "existing subgroup holdout promoted from planned to measured",
        "enabled": "yes",
        "note": "existing leave-one-batch-out subgroup holdout now executed as measured holdout",
    },
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_output = (
        script_dir.parent.parent / "output" / "regression" / "gotoblas_nn_cases_round2.csv"
    )
    parser = argparse.ArgumentParser(description="Build the fixed round-2 case table.")
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output,
        help="Output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(ROUND2_ROWS)
    print(f"Wrote {args.output}")
    print(f"rows={len(ROUND2_ROWS)}")


if __name__ == "__main__":
    main()
