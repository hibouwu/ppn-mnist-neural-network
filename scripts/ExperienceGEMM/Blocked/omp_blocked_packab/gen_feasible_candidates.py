#!/usr/bin/env python3
"""
Generate the feasible (Mc, Nc, Kc) candidates for omp_blocked_packab.

Protocol constraint (float32, L1=32KiB, alpha=1):
    Mc*Kc + Kc*Nc + Mc*Nc <= 8192

Candidate sets per protocol:
    PackM, PackN in {32, 48, 64, 96, 128}
    PackK        in {16, 32, 48, 64, 96}

Prints CSV to stdout or writes to a file if --out is given.
"""

import sys
import csv
import argparse

PACK_MN_VALS = [32, 48, 64, 96, 128]
PACK_K_VALS  = [16, 32, 48, 64, 96]
FOOTPRINT_LIMIT = 8192  # elements (not bytes; s=4 already divided out)


def gen_candidates():
    rows = []
    for mc in PACK_MN_VALS:
        for nc in PACK_MN_VALS:
            for kc in PACK_K_VALS:
                fp = mc * kc + kc * nc + mc * nc
                if fp <= FOOTPRINT_LIMIT:
                    rows.append((mc, nc, kc, fp))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="-", help="output CSV file (default: stdout)")
    args = parser.parse_args()

    rows = gen_candidates()

    f = open(args.out, "w", newline="") if args.out != "-" else sys.stdout
    writer = csv.writer(f)
    writer.writerow(["pack_m", "pack_n", "pack_k", "footprint_elements"])
    for row in rows:
        writer.writerow(row)
    if args.out != "-":
        f.close()
        print(f"Written {len(rows)} feasible combinations to {args.out}", file=sys.stderr)
    else:
        print(f"# {len(rows)} feasible combinations", file=sys.stderr)


if __name__ == "__main__":
    main()
