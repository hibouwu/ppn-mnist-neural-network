#!/bin/bash
# Common helpers for Blocked-series GEMM parameter screening scripts.
# Source this file; do not execute directly.

FREQ_TARGET="${FREQ_TARGET:-4000MHz}"
BUILD_DIR="${REPO_ROOT:-.}/build"
BENCH_BIN="${BUILD_DIR}/test_benchmark_large"
CORE_RANGE="${CORE_RANGE:-0-7}"
ENABLE_PERF="${ENABLE_PERF:-false}"
# When true, sets MATMUL_EMIT_EFFECTIVE_CONFIG=1 before each benchmark call so
# the binary prints the resolved implementation name and parameters.  Useful for
# a quick sanity check that the right impl/params are actually in use.
EMIT_EFFECTIVE_CONFIG="${EMIT_EFFECTIVE_CONFIG:-false}"

# ---------------------------------------------------------------------------
# Environment setup / teardown
# ---------------------------------------------------------------------------

setup_env() {
    echo "=== [Setup] Configuring execution environment ==="
    if command -v cpupower &>/dev/null; then
        sudo cpupower frequency-set -g performance >/dev/null 2>&1 || true
        sudo cpupower frequency-set -u "$FREQ_TARGET" -d "$FREQ_TARGET" >/dev/null 2>&1 || true
        local cur_freq
        cur_freq=$(cpupower frequency-info 2>/dev/null | grep "current CPU frequency" | head -n 1 || true)
        [ -n "$cur_freq" ] && echo "  -> $cur_freq"
    else
        echo "  [WARNING] 'cpupower' not found – skipping frequency lock."
    fi
    echo "  -> OMP environment: DYNAMIC=false PROC_BIND=true PLACES=cores"
}

restore_env() {
    echo ""
    echo "=== [Teardown] Restoring environment ==="
    if command -v cpupower &>/dev/null; then
        sudo cpupower frequency-set -g powersave >/dev/null 2>&1 || true
    fi
    echo "Done."
}

# ---------------------------------------------------------------------------
# Build benchmark binary
# ---------------------------------------------------------------------------

build_bench() {
    echo "=== Compiling benchmark tool ==="
    local bd="${BUILD_DIR}"
    mkdir -p "$bd"
    (
        cd "$bd"
        cmake .. -DENABLE_PROFILE_MATMUL=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_VERBOSE_MAKEFILE=OFF \
            >/dev/null
        make -j"$(nproc)" test_benchmark_large
    )
    echo "  -> Binary: ${BENCH_BIN}"
}

# ---------------------------------------------------------------------------
# Build taskset-wrapped command string
# ---------------------------------------------------------------------------

_build_cmd() {
    # _build_cmd M K N REPS  → prints ready-to-eval command
    local m="$1" k="$2" n="$3" reps="$4"
    if command -v taskset &>/dev/null; then
        printf 'taskset -c %s %s %s %s %s %s' \
            "$CORE_RANGE" "$BENCH_BIN" "$m" "$k" "$n" "$reps"
    else
        printf '%s %s %s %s %s' "$BENCH_BIN" "$m" "$k" "$n" "$reps"
    fi
}

# ---------------------------------------------------------------------------
# perf metric extractor (used when ENABLE_PERF=true)
# ---------------------------------------------------------------------------

extract_metric() {
    # extract_metric TEXT EVENT_NAME OUT_VAR STD_VAR
    local text="$1" event_name="$2" out_var="$3" std_var="$4"
    local line value variance_pct

    line=$(echo "$text" | grep -F "$event_name" | head -n 1 || true)
    value=$(echo "$line" | awk -F, '{print $1}' | tr -d ' ')
    variance_pct=$(echo "$line" | awk -F, '{print $4}' | sed 's/%//' | tr -d ' ')

    if [ -n "$value" ] && [[ "$value" != "<not"* ]]; then
        printf -v "$out_var" "%s" "$value"
        if [ -n "$variance_pct" ] && [[ "$variance_pct" != "<not"* ]]; then
            printf -v "$std_var" "%s" \
                "$(awk -v mean="$value" -v var="$variance_pct" \
                    'BEGIN {printf "%.2f", mean * var / 100}')"
        fi
    fi
}

# ---------------------------------------------------------------------------
# Run one benchmark sample and emit a CSV row.
#
# Usage:
#   run_one_bench M K N THREADS REPS OUT_CSV \
#       IMPL_NAME [extra_label_cols] [extra_label_vals]
#
# The function sets MATMUL_IMPL, OMP_NUM_THREADS and the caller is expected
# to export any MATMUL_BLOCK_SIZE / MATMUL_PACK_* before calling.
# ---------------------------------------------------------------------------

_run_bench_core() {
    # _run_bench_core M K N THREADS REPS
    # Exports timing scalars: BENCH_MEAN_US  BENCH_STD_US  BENCH_ACTUAL_REPS
    local m="$1" k="$2" n="$3" threads="$4" reps="$5"

    export OMP_NUM_THREADS="$threads"
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OMP_DYNAMIC=false
    export OMP_PROC_BIND=true
    export OMP_PLACES=cores

    # EMIT_EFFECTIVE_CONFIG: when true, ask the binary to print resolved params.
    if [ "${EMIT_EFFECTIVE_CONFIG:-false}" = "true" ]; then
        export MATMUL_EMIT_EFFECTIVE_CONFIG=1
    else
        unset MATMUL_EMIT_EFFECTIVE_CONFIG 2>/dev/null || true
    fi

    local cmd raw mean std actual_reps
    cmd=$(_build_cmd "$m" "$k" "$n" "$reps")

    # Optional warmup runs: executed with the same env but results discarded.
    if [ "${WARMUP_RUNS:-0}" -gt 0 ]; then
        local warmup_cmd
        warmup_cmd=$(_build_cmd "$m" "$k" "$n" "${WARMUP_RUNS}")
        eval "$warmup_cmd" >/dev/null 2>&1 || true
    fi

    raw=$(eval "$cmd")

    mean=$(echo "$raw" | grep "Mean:" | awk '{print $3}')
    std=$(echo "$raw"  | grep "Mean:" | awk '{print $6}')
    actual_reps=$(echo "$raw" | grep "Mean:" | awk '{print $9}')

    if [ -n "$mean" ]; then
        BENCH_MEAN_US=$(awk -v v="$mean" 'BEGIN {printf "%.2f", v * 1000000}')
        BENCH_STD_US=$(awk  -v v="$std"  'BEGIN {printf "%.2f", v * 1000000}')
    else
        BENCH_MEAN_US="ERR"
        BENCH_STD_US="ERR"
    fi
    BENCH_ACTUAL_REPS="${actual_reps:-0}"
}
