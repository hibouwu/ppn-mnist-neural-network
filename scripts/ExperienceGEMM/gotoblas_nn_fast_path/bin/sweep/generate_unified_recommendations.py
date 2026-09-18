#!/usr/bin/env python3
"""Generate the unified recommendation table from existing audit / top-config CSVs.

Reads:
  - gotoblas_nn_family_top_configs_layer3.csv   (family rank-1..3)
  - gotoblas_nn_subgroup_top_configs.csv        (subgroup rank-1..3)
  - gotoblas_nn_family_sweep_layer3_all.csv     (raw data, for baseline geomean)

Writes:
  - gotoblas_nn_unified_recommendations.csv
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import re


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def geometric_mean(values: list[float]) -> float:
    if not values or any(v <= 0.0 for v in values):
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


PACK_BLOCK_RE = re.compile(r"^(?P<pack_m>\d+)x(?P<pack_n>\d+)$")


def parse_pack_block(pack_block: str) -> tuple[str, str]:
    match = PACK_BLOCK_RE.fullmatch(pack_block.strip())
    if match is None:
        raise ValueError(f"invalid pack_block format: {pack_block!r}")
    return match.group("pack_m"), match.group("pack_n")


# ---------------------------------------------------------------------------
# baseline geomean computation (direct config match, not "take kernel row")
# ---------------------------------------------------------------------------

BASELINE_CFG = {
    "kernel": "avx2_8x8",
    "kc": "128",
    "threads": "4",
    "pack_m": "256",
    "pack_n": "256",
}


def _is_baseline(row: dict[str, str]) -> bool:
    return all(row[k] == v for k, v in BASELINE_CFG.items())


def compute_baseline_geomean(rows: list[dict[str, str]]) -> float:
    bl_gflops = [float(r["gflops"]) for r in rows if _is_baseline(r)]
    return geometric_mean(bl_gflops)


# ---------------------------------------------------------------------------
# subgroup -> parent family mapping + scenario prefix
# ---------------------------------------------------------------------------

SUBGROUP_MAP: dict[str, tuple[str, str]] = {
    "conv1_dX":     ("conv_dx_extremely_skinny_k_nn", "cnn_conv1_dX_"),
    "conv2_dX":     ("conv_dx_extremely_skinny_k_nn", "cnn_conv2_dX_"),
    "mlp_logits":   ("fc_head_small_n_nn",            "mlp_fc2_"),
    "cnn_logits":   ("fc_head_small_n_nn",            "cnn_fc3_"),
    "cnn_smallk32": ("fc_head_small_n_nn",            "cnn_fc2_smallk_"),
}


# ---------------------------------------------------------------------------
# decision rules (explicit, reviewable)
# ---------------------------------------------------------------------------

FAMILY_DECISIONS: dict[str, dict[str, str]] = {
    "fc_forward_mainstream_nn": {
        "default_status": "candidate_limited",
        "evidence_blockers": "missing_holdout;missing_e2e",
        "policy_tags": "",
        "decision_note": "subgroup split on kernel;threads but rank-1 kernel consistent across subgroups",
    },
    "fc_wide_output_nn": {
        "default_status": "candidate_limited",
        "evidence_blockers": "missing_holdout;missing_e2e",
        "policy_tags": "",
        "decision_note": "subgroup split only on threads; kernel consistent",
    },
    "fc_head_small_n_nn": {
        "default_status": "not_defaultable",
        "evidence_blockers": "kernel_split;missing_holdout;missing_e2e",
        "policy_tags": "negative_interaction",
        "decision_note": "cnn_smallk32 needs avx2_4x16; pack_m x pack_n interaction -34%",
    },
    "conv_dx_extremely_skinny_k_nn": {
        "default_status": "not_defaultable",
        "evidence_blockers": "kernel_split;missing_holdout;missing_e2e",
        "policy_tags": "",
        "decision_note": "conv2_dX needs avx2_4x16 while conv1_dX needs avx2_8x8",
    },
}

SUBGROUP_DECISIONS: dict[str, dict[str, str]] = {
    "conv1_dX": {
        "dispatch_status": "aligned_with_family",
        "evidence_blockers": "missing_holdout;missing_e2e",
        "policy_tags": "",
        "decision_note": "kernel matches family; only pack_n differs (128 vs 256)",
    },
    "conv2_dX": {
        "dispatch_status": "actionable",
        "evidence_blockers": "missing_holdout;missing_e2e",
        "policy_tags": "",
        "decision_note": "kernel diverges to avx2_4x16; dispatch would change kernel selection",
    },
    "mlp_logits": {
        "dispatch_status": "aligned_with_family",
        "evidence_blockers": "missing_holdout;missing_e2e",
        "policy_tags": "low_absolute_perf",
        "decision_note": "config matches family; no kernel divergence",
    },
    "cnn_logits": {
        "dispatch_status": "aligned_with_family",
        "evidence_blockers": "missing_holdout;missing_e2e",
        "policy_tags": "low_absolute_perf",
        "decision_note": "config matches family; no kernel divergence",
    },
    "cnn_smallk32": {
        "dispatch_status": "actionable",
        "evidence_blockers": "missing_holdout;missing_e2e",
        "policy_tags": "",
        "decision_note": "kernel diverges to avx2_4x16; dispatch would change kernel selection",
    },
}


# ---------------------------------------------------------------------------
# output schema
# ---------------------------------------------------------------------------

FIELDS = [
    "unit_id", "unit_level", "parent_family", "rank",
    "kernel", "kc", "threads", "pack_block", "pack_m", "pack_n",
    "gflops_geomean", "gflops_p20", "baseline_gflops",
    "shape_split_risk", "kernel_agrees_with_family", "config_agrees_with_family",
    "has_subgroup_audit", "has_holdout_validation", "has_e2e_walltime",
    "decision_status", "blockers", "tags", "note",
    "default_status", "dispatch_status",
    "evidence_blockers", "policy_tags", "decision_note",
]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    script_dir = Path(__file__).resolve().parent
    root_dir = script_dir.parent.parent

    parser = argparse.ArgumentParser(
        description="Generate unified recommendation table."
    )
    parser.add_argument(
        "--family-top-configs", type=Path,
        default=root_dir / "output" / "sweep" / "gotoblas_nn_family_top_configs_layer3.csv",
    )
    parser.add_argument(
        "--subgroup-top-configs", type=Path,
        default=root_dir / "output" / "sweep" / "gotoblas_nn_subgroup_top_configs.csv",
    )
    parser.add_argument(
        "--raw-sweep", type=Path,
        default=root_dir / "output" / "sweep" / "gotoblas_nn_family_sweep_layer3_all.csv",
        help="Raw sweep CSV, used only to compute baseline geomean.",
    )
    parser.add_argument(
        "--output", type=Path,
        default=root_dir / "output" / "sweep" / "gotoblas_nn_unified_recommendations.csv",
    )
    args = parser.parse_args()

    # --- load ---
    fam_top = load_rows(args.family_top_configs)
    sub_top = load_rows(args.subgroup_top_configs)
    raw = load_rows(args.raw_sweep)

    # --- baseline geomean per family ---
    by_family: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in raw:
        by_family[r["family_id"]].append(r)
    family_bl = {fid: compute_baseline_geomean(rows) for fid, rows in by_family.items()}

    # --- baseline geomean per subgroup ---
    sub_bl: dict[str, float] = {}
    for sg, (parent_fam, prefix) in SUBGROUP_MAP.items():
        sg_rows = [r for r in by_family.get(parent_fam, []) if r["scenario"].startswith(prefix)]
        sub_bl[sg] = compute_baseline_geomean(sg_rows)

    # --- family rank-1 lookup (for kernel/config agreement checks) ---
    fam_rank1 = {r["family_id"]: r for r in fam_top if r["rank"] == "1"}

    # --- build output ---
    out: list[dict[str, str]] = []

    # family rows
    for r in fam_top:
        fid = r["family_id"]
        d = FAMILY_DECISIONS.get(fid, {})
        pack_m, pack_n = parse_pack_block(r["pack_block"])
        default_status = d.get("default_status", "")
        blockers = d.get("evidence_blockers", "")
        tags = d.get("policy_tags", "")
        note = d.get("decision_note", "")
        out.append({
            "unit_id": fid,
            "unit_level": "family",
            "parent_family": fid,
            "rank": r["rank"],
            "kernel": r["kernel"],
            "kc": r["kc"],
            "threads": r["threads"],
            "pack_block": r["pack_block"],
            "pack_m": pack_m,
            "pack_n": pack_n,
            "gflops_geomean": r["gflops_geomean"],
            "gflops_p20": r["gflops_p20"],
            "baseline_gflops": f"{family_bl.get(fid, 0.0):.4f}",
            "shape_split_risk": r["shape_split_risk"],
            "kernel_agrees_with_family": "n/a",
            "config_agrees_with_family": "n/a",
            "has_subgroup_audit": "yes",
            "has_holdout_validation": "no",
            "has_e2e_walltime": "no",
            "decision_status": default_status,
            "blockers": blockers,
            "tags": tags,
            "note": note,
            "default_status": default_status,
            "dispatch_status": "n/a",
            "evidence_blockers": blockers,
            "policy_tags": tags,
            "decision_note": note,
        })

    # subgroup rows
    for r in sub_top:
        sid = r["family_id"]
        parent_fam = SUBGROUP_MAP.get(sid, ("", ""))[0]
        d = SUBGROUP_DECISIONS.get(sid, {})
        fr1 = fam_rank1.get(parent_fam, {})
        pack_m, pack_n = parse_pack_block(r["pack_block"])

        kernel_match = "yes" if fr1.get("kernel") == r["kernel"] else "no"
        config_match = "yes" if (
            fr1.get("kernel") == r["kernel"]
            and fr1.get("kc") == r["kc"]
            and fr1.get("threads") == r["threads"]
            and fr1.get("pack_block") == r["pack_block"]
        ) else "no"

        out.append({
            "unit_id": sid,
            "unit_level": "subgroup",
            "parent_family": parent_fam,
            "rank": r["rank"],
            "kernel": r["kernel"],
            "kc": r["kc"],
            "threads": r["threads"],
            "pack_block": r["pack_block"],
            "pack_m": pack_m,
            "pack_n": pack_n,
            "gflops_geomean": r["gflops_geomean"],
            "gflops_p20": r["gflops_p20"],
            "baseline_gflops": f"{sub_bl.get(sid, 0.0):.4f}",
            "shape_split_risk": r["shape_split_risk"],
            "kernel_agrees_with_family": kernel_match,
            "config_agrees_with_family": config_match,
            "has_subgroup_audit": "yes",
            "has_holdout_validation": "no",
            "has_e2e_walltime": "no",
            "decision_status": "n/a",
            "blockers": d.get("evidence_blockers", ""),
            "tags": d.get("policy_tags", ""),
            "note": d.get("decision_note", ""),
            "default_status": "n/a",
            "dispatch_status": d.get("dispatch_status", ""),
            "evidence_blockers": d.get("evidence_blockers", ""),
            "policy_tags": d.get("policy_tags", ""),
            "decision_note": d.get("decision_note", ""),
        })

    write_csv(args.output, out, FIELDS)
    print(f"Wrote {args.output} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
