#!/bin/bash
# Second-round re-screening for omp_blocked_packab on large matrices.
#
# Usage:
#   ./rescreen_large.sh <candidates.csv>
#
# candidates.csv must have header columns: pack_m, pack_n, pack_k
# Lines starting with '#' are ignored.
# Example:
#   pack_m,pack_n,pack_k
#   32,64,32
#   48,48,16
#
# Sizes: 1024, 2048  |  Threads: 1, 2, 4, 8  |  REPS=1000
# Output: output/ExperienceGEMM/Blocked/omp_blocked_packab/rescreen_large/results.csv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
export REPO_ROOT

source "$SCRIPT_DIR/../common.sh"

DEFAULT_CANDIDATES="$REPO_ROOT/output/ExperienceGEMM/Blocked/omp_blocked_packab/rescreen_large/candidates.csv"
CANDIDATES_CSV="${1:-$DEFAULT_CANDIDATES}"
if [ ! -f "$CANDIDATES_CSV" ]; then
    echo "ERROR: candidates CSV not found: $CANDIDATES_CSV" >&2
    echo "  Run first: python3 scripts/ExperienceGEMM/Blocked/select_candidates.py omp_blocked_packab" >&2
    echo "  Or pass explicitly: $0 <candidates.csv>" >&2
    exit 1
fi

REPS="${REPS:-100}"
SIZES=(1024 2048)
THREADS_LIST=(1 2 4 8)

OUT_DIR="$REPO_ROOT/output/ExperienceGEMM/Blocked/omp_blocked_packab/rescreen_large"
mkdir -p "$OUT_DIR"
OUT_CSV="$OUT_DIR/results.csv"

header=$(grep -v '^#' "$CANDIDATES_CSV" | head -n 1)
_col() { echo "$header" | tr ',' '\n' | grep -n "$1" | cut -d: -f1; }
pm_col=$(_col 'pack_m')
pn_col=$(_col 'pack_n')
pk_col=$(_col 'pack_k')

if [ -z "$pm_col" ] || [ -z "$pn_col" ] || [ -z "$pk_col" ]; then
    echo "ERROR: candidates CSV must have columns pack_m, pack_n, pack_k" >&2
    exit 1
fi

mapfile -t PACK_M_ARR < <(
    grep -v '^#' "$CANDIDATES_CSV" | tail -n +2 |
    awk -F, -v c="$pm_col" '{print $c}' |
    tr -d '\r' |
    sed '/^[[:space:]]*$/d'
)
mapfile -t PACK_N_ARR < <(
    grep -v '^#' "$CANDIDATES_CSV" | tail -n +2 |
    awk -F, -v c="$pn_col" '{print $c}' |
    tr -d '\r' |
    sed '/^[[:space:]]*$/d'
)
mapfile -t PACK_K_ARR < <(
    grep -v '^#' "$CANDIDATES_CSV" | tail -n +2 |
    awk -F, -v c="$pk_col" '{print $c}' |
    tr -d '\r' |
    sed '/^[[:space:]]*$/d'
)
N_CANDS="${#PACK_M_ARR[@]}"

if [ "$N_CANDS" -eq 0 ]; then
    echo "ERROR: no candidates found in $CANDIDATES_CSV" >&2
    exit 1
fi

trap restore_env EXIT
setup_env
build_bench

echo "implementation,pack_m,pack_n,pack_k,size,threads,time_us,stddev_us,reps" >"$OUT_CSV"
echo "=== omp_blocked_packab  rescreen_large  REPS=$REPS  candidates=$N_CANDS ==="
echo "Results -> $OUT_CSV"

run_point() {
    local pm="$1" pn="$2" pk="$3" sz="$4" thr="$5"

    export MATMUL_IMPL=omp_blocked_packab
    export MATMUL_PACK_M="$pm"
    export MATMUL_PACK_N="$pn"
    export MATMUL_PACK_K="$pk"
    export MATMUL_MC="$pm"
    export MATMUL_NC="$pn"
    export MATMUL_KC="$pk"

    echo "  omp_blocked_packab | Mc=$pm Nc=$pn Kc=$pk | size=$sz | threads=$thr"
    _run_bench_core "$sz" "$sz" "$sz" "$thr" "$REPS"

    echo "omp_blocked_packab,$pm,$pn,$pk,$sz,$thr,$BENCH_MEAN_US,$BENCH_STD_US,$BENCH_ACTUAL_REPS" >>"$OUT_CSV"
}

for (( i=0; i<N_CANDS; i++ )); do
    pm="${PACK_M_ARR[$i]}"
    pn="${PACK_N_ARR[$i]}"
    pk="${PACK_K_ARR[$i]}"
    for sz in "${SIZES[@]}"; do
        for thr in "${THREADS_LIST[@]}"; do
            run_point "$pm" "$pn" "$pk" "$sz" "$thr"
        done
    done
done

echo "Done. Results -> $OUT_CSV"
