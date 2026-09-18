#!/bin/bash
# Second-round re-screening for omp_blocked on large matrices.
# Reads candidate block sizes from a CSV file.
#
# Usage:
#   ./rescreen_large.sh <candidates.csv>
#
# candidates.csv must have a header row containing column "block_size".
# Lines starting with '#' are ignored.
# Example:
#   implementation,block_size
#   omp_blocked,32
#   omp_blocked,48
#
# Sizes: 1024, 2048  |  Threads: 1, 2, 4, 8  |  REPS=1000
# Output: output/ExperienceGEMM/Blocked/omp_blocked/rescreen_large/results.csv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
export REPO_ROOT

source "$SCRIPT_DIR/../common.sh"

DEFAULT_CANDIDATES="$REPO_ROOT/output/ExperienceGEMM/Blocked/omp_blocked/rescreen_large/candidates.csv"
CANDIDATES_CSV="${1:-$DEFAULT_CANDIDATES}"
if [ ! -f "$CANDIDATES_CSV" ]; then
    echo "ERROR: candidates CSV not found: $CANDIDATES_CSV" >&2
    echo "  Run first: python3 scripts/ExperienceGEMM/Blocked/select_candidates.py omp_blocked" >&2
    echo "  Or pass explicitly: $0 <candidates.csv>" >&2
    exit 1
fi

REPS="${REPS:-100}"
SIZES=(1024 2048)
THREADS_LIST=(1 2 4 8)

OUT_DIR="$REPO_ROOT/output/ExperienceGEMM/Blocked/omp_blocked/rescreen_large"
mkdir -p "$OUT_DIR"
OUT_CSV="$OUT_DIR/results.csv"

# Parse block_size column index from header
header=$(grep -v '^#' "$CANDIDATES_CSV" | head -n 1)
bs_col=$(echo "$header" | tr ',' '\n' | grep -n 'block_size' | cut -d: -f1)
if [ -z "$bs_col" ]; then
    echo "ERROR: column 'block_size' not found in $CANDIDATES_CSV" >&2
    exit 1
fi

mapfile -t BLOCK_SIZES < <(
    grep -v '^#' "$CANDIDATES_CSV" | tail -n +2 |
    awk -F, -v col="$bs_col" '{print $col}' |
    tr -d '\r' |
    sed '/^[[:space:]]*$/d' |
    sort -un
)

if [ "${#BLOCK_SIZES[@]}" -eq 0 ]; then
    echo "ERROR: no candidates found in $CANDIDATES_CSV" >&2
    exit 1
fi
echo "Candidates: ${BLOCK_SIZES[*]}"

trap restore_env EXIT
setup_env
build_bench

echo "implementation,block_size,size,threads,time_us,stddev_us,reps" >"$OUT_CSV"
echo "=== omp_blocked  rescreen_large  REPS=$REPS ==="
echo "Candidates -> ${BLOCK_SIZES[*]}"
echo "Results -> $OUT_CSV"

run_point() {
    local bs="$1" sz="$2" thr="$3"

    export MATMUL_IMPL=omp_blocked
    export MATMUL_BLOCK_SIZE="$bs"

    echo "  omp_blocked | bs=$bs | size=$sz | threads=$thr"
    _run_bench_core "$sz" "$sz" "$sz" "$thr" "$REPS"

    echo "omp_blocked,$bs,$sz,$thr,$BENCH_MEAN_US,$BENCH_STD_US,$BENCH_ACTUAL_REPS" >>"$OUT_CSV"
}

for bs in "${BLOCK_SIZES[@]}"; do
    for sz in "${SIZES[@]}"; do
        for thr in "${THREADS_LIST[@]}"; do
            run_point "$bs" "$sz" "$thr"
        done
    done
done

echo "Done. Results -> $OUT_CSV"
