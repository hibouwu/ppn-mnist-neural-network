#!/usr/bin/env python3
"""Audit sensitivity: extends analyze_sensitivity with absolute delta,
subgroup audit, and pairwise interaction audit.

Reuses the *same* baseline definition and single-parameter slice logic
from analyze_sensitivity.py to avoid metric discrepancy.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Shared helpers (identical to analyze_sensitivity.py)
# ---------------------------------------------------------------------------


def geometric_mean(values: list[float]) -> float:
    if not values or any(v <= 0.0 for v in values):
        return 0.0
    return math.exp(sum(math.log(v) for v in values) / len(values))


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def family_baseline_rows(
    rows: list[dict[str, str]],
    kernel: str,
    kc: str,
    threads: str,
    pack_m: str,
    pack_n: str,
) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if row["kernel"] == kernel
        and row["kc"] == kc
        and row["threads"] == threads
        and row["pack_m"] == pack_m
        and row["pack_n"] == pack_n
    ]


def slice_param_rows(
    rows: list[dict[str, str]],
    param: str,
    kernel: str,
    kc: str,
    threads: str,
    pack_m: str,
    pack_n: str,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for row in rows:
        if param != "kernel" and row["kernel"] != kernel:
            continue
        if param != "kc" and row["kc"] != kc:
            continue
        if param != "threads" and row["threads"] != threads:
            continue
        if param != "pack_m" and row["pack_m"] != pack_m:
            continue
        if param != "pack_n" and row["pack_n"] != pack_n:
            continue
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Subgroup definitions
# ---------------------------------------------------------------------------

SUBGROUP_DEFS: dict[str, dict[str, list[str]]] = {
    "fc_head_small_n_nn": {
        "mlp_logits": ["mlp_fc2_"],
        "cnn_logits": ["cnn_fc3_"],
        "cnn_smallk32": ["cnn_fc2_smallk_"],
    },
    "conv_dx_extremely_skinny_k_nn": {
        "conv1_dX": ["cnn_conv1_dX_"],
        "conv2_dX": ["cnn_conv2_dX_"],
    },
    "fc_forward_mainstream_nn": {
        "mlp_fc1": ["mlp_fc1_"],
        "cnn_fc1": ["cnn_fc1_"],
    },
    "fc_wide_output_nn": {
        "mlp_hidden256": ["mlp_fc1_hidden256_"],
        "cnn_wide": ["cnn_fc1_wide_"],
    },
}


def match_subgroup(family_id: str, scenario: str) -> str | None:
    """Return the subgroup name for a scenario, or None if unmapped."""
    family_def = SUBGROUP_DEFS.get(family_id)
    if family_def is None:
        return None
    for subgroup_name, prefixes in family_def.items():
        for prefix in prefixes:
            if scenario.startswith(prefix):
                return subgroup_name
    return None


# ---------------------------------------------------------------------------
# Baseline helpers
# ---------------------------------------------------------------------------


def _baseline_params(args: argparse.Namespace) -> dict[str, str]:
    return {
        "kernel": args.baseline_kernel,
        "kc": args.baseline_kc,
        "threads": args.baseline_threads,
        "pack_m": args.baseline_pack_m,
        "pack_n": args.baseline_pack_n,
    }


PARAMS = ["kernel", "kc", "threads", "pack_m", "pack_n"]


# ---------------------------------------------------------------------------
# 1. Per-param audit  (extends analyze_sensitivity with absolute delta)
# ---------------------------------------------------------------------------


def audit_param(
    rows: list[dict[str, str]],
    family_id: str,
    param: str,
    baseline_value: str,
    baseline_geomean: float,
    strong_threshold_pct: float,
    weak_threshold_pct: float,
) -> dict[str, str] | None:
    by_value: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_value[row[param]].append(row)
    if not by_value:
        return None

    value_scores: list[tuple[str, float]] = []
    scenario_best: dict[str, tuple[str, float]] = {}

    for value, items in sorted(by_value.items()):
        gflops = [float(item["gflops"]) for item in items]
        geomean = geometric_mean(gflops)
        value_scores.append((value, geomean))
        for item in items:
            scenario = item["scenario"]
            score = float(item["gflops"])
            current = scenario_best.get(scenario)
            if current is None or score > current[1]:
                scenario_best[scenario] = (value, score)

    best_value, best_geomean = max(value_scores, key=lambda item: item[1])
    uplift_pct = ((best_geomean / baseline_geomean) - 1.0) * 100.0 if baseline_geomean > 0.0 else 0.0
    absolute_delta_gflops = best_geomean - baseline_geomean
    winning_values = sorted({value for value, _ in scenario_best.values()})
    shape_split_risk = "yes" if len(winning_values) > 1 else "no"

    if uplift_pct >= strong_threshold_pct:
        sensitivity = "strong"
    elif uplift_pct < weak_threshold_pct:
        sensitivity = "weak"
    else:
        sensitivity = "borderline"

    low_baseline_flag = "yes" if (baseline_geomean < 50.0 and uplift_pct >= strong_threshold_pct) else "no"

    return {
        "family_id": family_id,
        "parameter": param,
        "baseline_value": baseline_value,
        "best_value": best_value,
        "baseline_gflops_geomean": f"{baseline_geomean:.4f}",
        "best_gflops_geomean": f"{best_geomean:.4f}",
        "uplift_pct": f"{uplift_pct:.2f}",
        "absolute_delta_gflops": f"{absolute_delta_gflops:.4f}",
        "candidate_values": ";".join(value for value, _ in value_scores),
        "winning_values_by_scenario": ";".join(winning_values),
        "shape_split_risk": shape_split_risk,
        "sensitivity": sensitivity,
        "enter_next_round": "yes" if uplift_pct >= strong_threshold_pct else "no",
        "low_baseline_flag": low_baseline_flag,
    }


# ---------------------------------------------------------------------------
# 2. Subgroup audit
# ---------------------------------------------------------------------------


def audit_subgroup(
    family_rows: list[dict[str, str]],
    family_id: str,
    param: str,
    baseline_cfg: dict[str, str],
    strong_threshold_pct: float,
) -> list[dict[str, str]]:
    """Per-subgroup sensitivity for one (family, param) pair."""
    subgroup_def = SUBGROUP_DEFS.get(family_id)
    if subgroup_def is None:
        return []

    results: list[dict[str, str]] = []
    for subgroup_name in subgroup_def:
        sg_rows = [
            r for r in family_rows
            if match_subgroup(family_id, r["scenario"]) == subgroup_name
        ]
        if not sg_rows:
            continue

        bl_rows = family_baseline_rows(
            sg_rows,
            kernel=baseline_cfg["kernel"],
            kc=baseline_cfg["kc"],
            threads=baseline_cfg["threads"],
            pack_m=baseline_cfg["pack_m"],
            pack_n=baseline_cfg["pack_n"],
        )
        if not bl_rows:
            continue
        bl_geomean = geometric_mean([float(r["gflops"]) for r in bl_rows])

        param_rows = slice_param_rows(
            sg_rows,
            param=param,
            kernel=baseline_cfg["kernel"],
            kc=baseline_cfg["kc"],
            threads=baseline_cfg["threads"],
            pack_m=baseline_cfg["pack_m"],
            pack_n=baseline_cfg["pack_n"],
        )

        by_value: dict[str, list[float]] = defaultdict(list)
        for r in param_rows:
            by_value[r[param]].append(float(r["gflops"]))
        if not by_value:
            continue

        value_scores = [(v, geometric_mean(g)) for v, g in sorted(by_value.items())]
        best_val, best_geo = max(value_scores, key=lambda x: x[1])
        uplift = ((best_geo / bl_geomean) - 1.0) * 100.0 if bl_geomean > 0.0 else 0.0
        abs_delta = best_geo - bl_geomean

        # Check for split relative to the family-level best
        family_param_rows = slice_param_rows(
            family_rows,
            param=param,
            kernel=baseline_cfg["kernel"],
            kc=baseline_cfg["kc"],
            threads=baseline_cfg["threads"],
            pack_m=baseline_cfg["pack_m"],
            pack_n=baseline_cfg["pack_n"],
        )
        fam_by_value: dict[str, list[float]] = defaultdict(list)
        for r in family_param_rows:
            fam_by_value[r[param]].append(float(r["gflops"]))
        fam_best_val = max(
            ((v, geometric_mean(g)) for v, g in fam_by_value.items()),
            key=lambda x: x[1],
        )[0] if fam_by_value else best_val

        split_risk = "yes" if best_val != fam_best_val else "no"

        results.append({
            "family_id": family_id,
            "subgroup": subgroup_name,
            "parameter": param,
            "baseline_gflops_geomean": f"{bl_geomean:.4f}",
            "best_value": best_val,
            "best_gflops_geomean": f"{best_geo:.4f}",
            "uplift_pct": f"{uplift:.2f}",
            "absolute_delta_gflops": f"{abs_delta:.4f}",
            "family_best_value": fam_best_val,
            "subgroup_split_risk": split_risk,
        })

    return results


# ---------------------------------------------------------------------------
# 3. Interaction audit
# ---------------------------------------------------------------------------


def audit_interaction(
    family_rows: list[dict[str, str]],
    family_id: str,
    param_a: str,
    param_b: str,
    baseline_cfg: dict[str, str],
) -> dict[str, str] | None:
    """Pick two params, vary both simultaneously (Cartesian), compare
    best 2D point against best single-param points to estimate interaction."""

    # Best single-param geomean for param_a
    def _best_single(param: str) -> tuple[str, float]:
        pr = slice_param_rows(
            family_rows, param=param,
            kernel=baseline_cfg["kernel"],
            kc=baseline_cfg["kc"],
            threads=baseline_cfg["threads"],
            pack_m=baseline_cfg["pack_m"],
            pack_n=baseline_cfg["pack_n"],
        )
        by_v: dict[str, list[float]] = defaultdict(list)
        for r in pr:
            by_v[r[param]].append(float(r["gflops"]))
        if not by_v:
            return ("", 0.0)
        return max(((v, geometric_mean(g)) for v, g in by_v.items()), key=lambda x: x[1])

    best_a_val, best_a_geo = _best_single(param_a)
    best_b_val, best_b_geo = _best_single(param_b)

    if best_a_geo <= 0.0 or best_b_geo <= 0.0:
        return None

    # 2D grid: fix all other params at baseline, vary param_a and param_b
    other_params = [p for p in PARAMS if p not in (param_a, param_b)]
    grid_rows = [
        r for r in family_rows
        if all(r[p] == baseline_cfg[p] for p in other_params)
    ]
    if not grid_rows:
        return None

    by_pair: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in grid_rows:
        by_pair[(r[param_a], r[param_b])].append(float(r["gflops"]))

    if not by_pair:
        return None

    pair_scores = [((va, vb), geometric_mean(g)) for (va, vb), g in by_pair.items()]
    (best_2d_a, best_2d_b), best_2d_geo = max(pair_scores, key=lambda x: x[1])

    # Baseline geomean
    bl_rows = family_baseline_rows(
        family_rows,
        kernel=baseline_cfg["kernel"],
        kc=baseline_cfg["kc"],
        threads=baseline_cfg["threads"],
        pack_m=baseline_cfg["pack_m"],
        pack_n=baseline_cfg["pack_n"],
    )
    bl_geo = geometric_mean([float(r["gflops"]) for r in bl_rows]) if bl_rows else 0.0

    # Predicted additive uplift (sum of single-param uplifts)
    additive_pred = bl_geo + (best_a_geo - bl_geo) + (best_b_geo - bl_geo)
    interaction_delta = best_2d_geo - additive_pred if additive_pred > 0.0 else 0.0
    interaction_pct = (interaction_delta / additive_pred) * 100.0 if additive_pred > 0.0 else 0.0

    worth_experiment = "yes" if abs(interaction_pct) >= 3.0 else "no"

    return {
        "family_id": family_id,
        "param_a": param_a,
        "param_b": param_b,
        "best_a": f"{best_a_val}",
        "best_b": f"{best_b_val}",
        "best_2d_a": best_2d_a,
        "best_2d_b": best_2d_b,
        "single_a_gflops": f"{best_a_geo:.4f}",
        "single_b_gflops": f"{best_b_geo:.4f}",
        "additive_pred_gflops": f"{additive_pred:.4f}",
        "joint_best_gflops": f"{best_2d_geo:.4f}",
        "interaction_delta_gflops": f"{interaction_delta:.4f}",
        "interaction_pct": f"{interaction_pct:.2f}",
        "worth_experiment": worth_experiment,
    }


# ---------------------------------------------------------------------------
# Subgroup coverage check
# ---------------------------------------------------------------------------


def check_subgroup_coverage(
    by_family: dict[str, list[dict[str, str]]],
) -> dict[str, dict]:
    """Return per-family coverage stats and emit warnings for unmatched scenarios.

    Returns dict: family_id -> {
        'total_scenarios': int,
        'matched_scenarios': int,
        'unmatched': list[str],
        'subgroup_counts': dict[str, int],
    }
    """
    import sys

    coverage: dict[str, dict] = {}
    for family_id, family_rows in sorted(by_family.items()):
        all_scenarios = sorted({r["scenario"] for r in family_rows})
        subgroup_counts: dict[str, int] = defaultdict(int)
        unmatched: list[str] = []
        for sc in all_scenarios:
            sg = match_subgroup(family_id, sc)
            if sg is None:
                unmatched.append(sc)
            else:
                subgroup_counts[sg] += 1
        coverage[family_id] = {
            "total_scenarios": len(all_scenarios),
            "matched_scenarios": len(all_scenarios) - len(unmatched),
            "unmatched": unmatched,
            "subgroup_counts": dict(subgroup_counts),
        }
        if unmatched:
            print(f"WARNING: {family_id}: {len(unmatched)} unmatched scenario(s): "
                  f"{', '.join(unmatched)}", file=sys.stderr)
    return coverage


# ---------------------------------------------------------------------------
# CSV writer helper
# ---------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------


def print_summary(
    param_rows: list[dict[str, str]],
    subgroup_rows: list[dict[str, str]],
    interaction_rows: list[dict[str, str]],
    coverage: dict[str, dict] | None = None,
) -> None:
    print("\n" + "=" * 72)
    print("AUDIT SUMMARY")
    print("=" * 72)

    # 0. Subgroup coverage
    if coverage is not None:
        print("\n--- Subgroup coverage ---")
        for fam, info in sorted(coverage.items()):
            total = info["total_scenarios"]
            matched = info["matched_scenarios"]
            unmatched = info["unmatched"]
            sg_counts = info["subgroup_counts"]
            status = "OK" if not unmatched else "INCOMPLETE"
            print(f"  {fam}: {matched}/{total} matched [{status}]")
            for sg, cnt in sorted(sg_counts.items()):
                print(f"    {sg}: {cnt} scenario(s)")
            if unmatched:
                print(f"    UNMATCHED: {', '.join(unmatched)}")

    # 1. High uplift driven by low baseline
    print("\n--- High uplift mainly from low baseline ---")
    low_bl = [r for r in param_rows if r.get("low_baseline_flag") == "yes"]
    if low_bl:
        for r in low_bl:
            print(f"  {r['family_id']} / {r['parameter']}: "
                  f"baseline={r['baseline_gflops_geomean']} GFLOPS, "
                  f"uplift={r['uplift_pct']}% (abs delta={r['absolute_delta_gflops']} GFLOPS)")
    else:
        print("  (none)")

    # 2. Subgroup split risk
    print("\n--- Subgroup split risk ---")
    splits = [r for r in subgroup_rows if r.get("subgroup_split_risk") == "yes"]
    if splits:
        for r in splits:
            print(f"  {r['family_id']} / {r['subgroup']} / {r['parameter']}: "
                  f"subgroup best={r['best_value']}, family best={r['family_best_value']}")
    else:
        print("  (none)")

    # 3. Interactions worth further experiment
    print("\n--- Interactions worth experiment ---")
    interesting = [r for r in interaction_rows if r.get("worth_experiment") == "yes"]
    if interesting:
        for r in interesting:
            print(f"  {r['family_id']} / {r['param_a']}x{r['param_b']}: "
                  f"interaction={r['interaction_pct']}% "
                  f"(additive pred={r['additive_pred_gflops']}, "
                  f"joint={r['joint_best_gflops']} GFLOPS)")
    else:
        print("  (none)")

    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    root_dir = script_dir.parent.parent

    parser = argparse.ArgumentParser(
        description="Audit sensitivity: absolute delta + subgroup + interaction.")
    parser.add_argument(
        "--input", type=Path,
        default=root_dir / "output" / "sweep" / "gotoblas_nn_family_sweep_all.csv",
        help="Sweep CSV path (default: sweep_all).")
    parser.add_argument(
        "--output-dir", type=Path,
        default=root_dir / "output" / "sweep",
        help="Directory for output CSVs.")
    parser.add_argument("--baseline-kernel", default="avx2_8x8")
    parser.add_argument("--baseline-kc", default="128")
    parser.add_argument("--baseline-threads", default="4")
    parser.add_argument("--baseline-pack-m", default="256")
    parser.add_argument("--baseline-pack-n", default="256")
    parser.add_argument("--strong-threshold-pct", type=float, default=10.0)
    parser.add_argument("--weak-threshold-pct", type=float, default=5.0)
    args = parser.parse_args()

    baseline_cfg = _baseline_params(args)
    rows = load_rows(args.input)
    if not rows:
        raise SystemExit(f"no rows in {args.input}")

    by_family: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_family[row["family_id"]].append(row)

    # ----- 1. param audit -----
    param_out: list[dict[str, str]] = []
    for family_id, family_rows in sorted(by_family.items()):
        bl_rows = family_baseline_rows(
            family_rows,
            kernel=baseline_cfg["kernel"],
            kc=baseline_cfg["kc"],
            threads=baseline_cfg["threads"],
            pack_m=baseline_cfg["pack_m"],
            pack_n=baseline_cfg["pack_n"],
        )
        if not bl_rows:
            continue
        bl_geomean = geometric_mean([float(r["gflops"]) for r in bl_rows])
        for param in PARAMS:
            pr = slice_param_rows(
                family_rows, param=param,
                kernel=baseline_cfg["kernel"],
                kc=baseline_cfg["kc"],
                threads=baseline_cfg["threads"],
                pack_m=baseline_cfg["pack_m"],
                pack_n=baseline_cfg["pack_n"],
            )
            summary = audit_param(
                pr, family_id=family_id, param=param,
                baseline_value=baseline_cfg[param],
                baseline_geomean=bl_geomean,
                strong_threshold_pct=args.strong_threshold_pct,
                weak_threshold_pct=args.weak_threshold_pct,
            )
            if summary is not None:
                param_out.append(summary)

    param_fields = [
        "family_id", "parameter", "baseline_value", "best_value",
        "baseline_gflops_geomean", "best_gflops_geomean",
        "uplift_pct", "absolute_delta_gflops",
        "candidate_values", "winning_values_by_scenario",
        "shape_split_risk", "sensitivity", "enter_next_round",
        "low_baseline_flag",
    ]
    param_csv = args.output_dir / "gotoblas_nn_family_param_audit.csv"
    write_csv(param_csv, param_out, param_fields)
    print(f"Wrote {param_csv}")

    # ----- 2. subgroup audit -----
    subgroup_out: list[dict[str, str]] = []
    for family_id, family_rows in sorted(by_family.items()):
        for param in PARAMS:
            subgroup_out.extend(
                audit_subgroup(family_rows, family_id, param, baseline_cfg,
                               args.strong_threshold_pct)
            )

    subgroup_fields = [
        "family_id", "subgroup", "parameter",
        "baseline_gflops_geomean", "best_value", "best_gflops_geomean",
        "uplift_pct", "absolute_delta_gflops",
        "family_best_value", "subgroup_split_risk",
    ]
    subgroup_csv = args.output_dir / "gotoblas_nn_family_subgroup_audit.csv"
    write_csv(subgroup_csv, subgroup_out, subgroup_fields)
    print(f"Wrote {subgroup_csv}")

    # ----- 3. interaction audit -----
    interaction_out: list[dict[str, str]] = []
    for family_id, family_rows in sorted(by_family.items()):
        for pa, pb in itertools.combinations(PARAMS, 2):
            result = audit_interaction(family_rows, family_id, pa, pb, baseline_cfg)
            if result is not None:
                interaction_out.append(result)

    interaction_fields = [
        "family_id", "param_a", "param_b",
        "best_a", "best_b", "best_2d_a", "best_2d_b",
        "single_a_gflops", "single_b_gflops",
        "additive_pred_gflops", "joint_best_gflops",
        "interaction_delta_gflops", "interaction_pct",
        "worth_experiment",
    ]
    interaction_csv = args.output_dir / "gotoblas_nn_family_interaction_audit.csv"
    write_csv(interaction_csv, interaction_out, interaction_fields)
    print(f"Wrote {interaction_csv}")

    # ----- subgroup coverage check -----
    coverage = check_subgroup_coverage(by_family)

    # ----- 4. coverage audit CSV -----
    coverage_out: list[dict[str, str]] = []
    for family_id, info in sorted(coverage.items()):
        # Collect parameters where any subgroup disagrees with family best
        split_params: list[str] = []
        for r in subgroup_out:
            if r["family_id"] == family_id and r.get("subgroup_split_risk") == "yes":
                p = r["parameter"]
                if p not in split_params:
                    split_params.append(p)
        has_split = "yes" if split_params else "no"
        coverage_out.append({
            "family_id": family_id,
            "total_scenarios": str(info["total_scenarios"]),
            "matched_scenarios": str(info["matched_scenarios"]),
            "unmatched_scenarios": ";".join(info["unmatched"]) if info["unmatched"] else "",
            "coverage_ok": "yes" if not info["unmatched"] else "no",
            "subgroup_split_risk": has_split,
            "split_parameters": ";".join(split_params),
        })

    coverage_fields = [
        "family_id", "total_scenarios", "matched_scenarios",
        "unmatched_scenarios", "coverage_ok",
        "subgroup_split_risk", "split_parameters",
    ]
    coverage_csv = args.output_dir / "gotoblas_nn_family_coverage_audit.csv"
    write_csv(coverage_csv, coverage_out, coverage_fields)
    print(f"Wrote {coverage_csv}")

    # ----- summary -----
    print_summary(param_out, subgroup_out, interaction_out, coverage=coverage)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
