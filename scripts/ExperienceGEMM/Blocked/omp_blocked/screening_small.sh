#!/bin/bash
# First-round parameter screening for omp_blocked.
# BlockSize ∈ {16,32,48,64,128,256}  ×  size ∈ {64,128,256,512}  ×  threads ∈ {1,2,4,8}
# Output: output/ExperienceGEMM/Blocked/omp_blocked/screening_small/results.csv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
export REPO_ROOT

# shellcheck source=../common.sh
source "$SCRIPT_DIR/../common.sh"

REPS="${REPS:-1000}"
SIZES=(64 128 256 512)
THREADS_LIST=(1 2 4 8)
BLOCK_SIZES=(16 32 48 64 128 256)

OUT_DIR="$REPO_ROOT/output/ExperienceGEMM/Blocked/omp_blocked/screening_small"
mkdir -p "$OUT_DIR"
OUT_CSV="$OUT_DIR/results.csv"

trap restore_env EXIT
setup_env
build_bench

echo "implementation,block_size,size,threads,time_us,stddev_us,reps" >"$OUT_CSV"
echo "=== omp_blocked  screening_small  REPS=$REPS ==="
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
