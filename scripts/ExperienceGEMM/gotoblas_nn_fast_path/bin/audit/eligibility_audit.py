#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import yaml


def normalize_eligible(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = str(value).strip().lower()
    if text in {"true", "yes"}:
        return "yes"
    if text in {"false", "no"}:
        return "no"
    return text


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {path}")
    return data


def iter_rows(section_name: str, families: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family in families:
        family_id = family["family_id"]
        title = family["title"]
        operator_family = family["operator_family"]
        transpose_family = family["transpose_family"]
        backend_requirement = family["backend_requirement"]
        eligible = normalize_eligible(family["eligible"])
        reason = family["reason"]
        source_refs = "; ".join(family.get("source_refs", []))
        shapes = family.get("representative_shapes", [])
        if not shapes:
            rows.append(
                {
                    "section": section_name,
                    "family_id": family_id,
                    "title": title,
                    "scenario": "",
                    "M": "",
                    "K": "",
                    "N": "",
                    "operator_family": operator_family,
                    "transpose_family": transpose_family,
                    "backend_requirement": backend_requirement,
                    "eligible": eligible,
                    "reason": reason,
                    "source_refs": source_refs,
                    "source_note": "",
                }
            )
            continue

        for shape_entry in shapes:
            shape = shape_entry["shape"]
            m, k, n = shape
            rows.append(
                {
                    "section": section_name,
                    "family_id": family_id,
                    "title": title,
                    "scenario": shape_entry.get("scenario", ""),
                    "M": m,
                    "K": k,
                    "N": n,
                    "operator_family": operator_family,
                    "transpose_family": transpose_family,
                    "backend_requirement": backend_requirement,
                    "eligible": eligible,
                    "reason": reason,
                    "source_refs": source_refs,
                    "source_note": shape_entry.get("source_note", ""),
                }
            )
    return rows


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "section",
        "family_id",
        "title",
        "scenario",
        "M",
        "K",
        "N",
        "operator_family",
        "transpose_family",
        "backend_requirement",
        "eligible",
        "reason",
        "source_refs",
        "source_note",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, Any]]) -> None:
    yes_rows = [r for r in rows if normalize_eligible(r["eligible"]) == "yes"]
    no_rows = [r for r in rows if normalize_eligible(r["eligible"]) == "no"]
    family_summary: dict[str, dict[str, Any]] = {}
    for row in rows:
        fam = row["family_id"]
        family_summary.setdefault(
            fam,
            {
                "eligible": row["eligible"],
                "count": 0,
                "title": row["title"],
            },
        )
        family_summary[fam]["count"] += 1

    print("GotoBLAS NN Fast Path Eligibility Audit")
    print(f"Rows: {len(rows)} | Eligible rows: {len(yes_rows)} | Non-eligible rows: {len(no_rows)}")
    print("")
    for family_id, info in family_summary.items():
        print(
            f"- {family_id}: eligible={info['eligible']} "
            f"rows={info['count']} title={info['title']}"
        )


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    root_dir = script_dir.parent.parent
    parser = argparse.ArgumentParser(description="Emit GotoBLAS NN fast-path eligibility audit CSV.")
    parser.add_argument(
        "--families",
        type=Path,
        default=root_dir / "config" / "gotoblas_nn_families.yaml",
        help="Path to family definition YAML.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root_dir / "output" / "audit" / "gotoblas_nn_family_eligibility.csv",
        help="Path to audit CSV output.",
    )
    args = parser.parse_args()

    data = load_yaml(args.families)
    rows: list[dict[str, Any]] = []
    rows.extend(iter_rows("eligible_families", data.get("eligible_families", [])))
    rows.extend(iter_rows("tracked_non_eligible_families", data.get("tracked_non_eligible_families", [])))
    write_csv(rows, args.output)
    print_summary(rows)
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
