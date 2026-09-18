#!/bin/bash
# First-round parameter screening for omp_blocked_packab.
#
# Tests all feasible (Mc, Nc, Kc) combinations satisfying the L1 footprint
# constraint:  Mc*Kc + Kc*Nc + Mc*Nc <= 8192  (float32, L1=32KiB, alpha=1)
#
# PackM, PackN ∈ {32,48,64,96,128}   PackK ∈ {16,32,48,64,96}
# Sizes ∈ {64,128,256,512}  |  Threads ∈ {1,2,4,8}  |  REPS=1000
#
# Output: output/ExperienceGEMM/Blocked/omp_blocked_packab/screening_small/results.csv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
export REPO_ROOT

source "$SCRIPT_DIR/../common.sh"

REPS="${REPS:-1000}"
SIZES=(64 128 256 512)
THREADS_LIST=(1 2 4 8)

OUT_DIR="$REPO_ROOT/output/ExperienceGEMM/Blocked/omp_blocked_packab/screening_small"
mkdir -p "$OUT_DIR"
OUT_CSV="$OUT_DIR/results.csv"

# Generate feasible candidates list
CANDIDATES_CSV="$OUT_DIR/feasible_candidates.csv"
python3 "$SCRIPT_DIR/gen_feasible_candidates.py" --out "$CANDIDATES_CSV"
echo "Feasible candidates -> $CANDIDATES_CSV"

# Parse candidates into arrays
mapfile -t PACK_M_ARR < <(tail -n +2 "$CANDIDATES_CSV" | awk -F, '{print $1}')
mapfile -t PACK_N_ARR < <(tail -n +2 "$CANDIDATES_CSV" | awk -F, '{print $2}')
mapfile -t PACK_K_ARR < <(tail -n +2 "$CANDIDATES_CSV" | awk -F, '{print $3}')
N_CANDS="${#PACK_M_ARR[@]}"
echo "Total candidates: $N_CANDS"

trap restore_env EXIT
setup_env
build_bench

echo "implementation,pack_m,pack_n,pack_k,size,threads,time_us,stddev_us,reps" >"$OUT_CSV"
echo "=== omp_blocked_packab  screening_small  REPS=$REPS ==="
echo "Results -> $OUT_CSV"

run_point() {
    local pm="$1" pn="$2" pk="$3" sz="$4" thr="$5"

    export MATMUL_IMPL=omp_blocked_packab
    export MATMUL_PACK_M="$pm"
    export MATMUL_PACK_N="$pn"
    export MATMUL_PACK_K="$pk"
    # Also export MC/NC/KC aliases for compatibility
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
