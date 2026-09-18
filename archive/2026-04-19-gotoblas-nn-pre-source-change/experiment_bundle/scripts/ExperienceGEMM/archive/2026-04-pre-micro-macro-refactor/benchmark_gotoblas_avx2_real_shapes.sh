#!/bin/bash

set -euo pipefail

OUTPUT_CSV="${OUTPUT_CSV:-output/ExperienceGEMM/gotoblas_avx2_real_shapes_nn_fastpath.csv}"
FREQ_TARGET="${FREQ_TARGET:-4000MHz}"
BUILD_DIR="${BUILD_DIR:-build}"
CORE_RANGE="${CORE_RANGE:-0-7}"
USE_TASKSET="${USE_TASKSET:-true}"

KERNEL_SHAPES_STR="${KERNEL_SHAPES:-avx2_4x16 avx2_8x8}"
KC_VALUES_STR="${KC_VALUES:-128}"
THREADS_LIST_STR="${THREADS_LIST:-1 2 4 8}"
BATCHES_STR="${BATCHES:-32 64 128 256}"
REPS="${REPS:-3000}"
PACK_M="${PACK_M:-256}"
PACK_N="${PACK_N:-256}"

IFS=' ' read -r -a KERNEL_SHAPES <<< "$KERNEL_SHAPES_STR"
IFS=' ' read -r -a KC_VALUES <<< "$KC_VALUES_STR"
IFS=' ' read -r -a THREADS_LIST <<< "$THREADS_LIST_STR"
IFS=' ' read -r -a BATCHES <<< "$BATCHES_STR"

setup_env() {
    echo "=== [Setup] Configuring Execution Environment ==="
    if command -v cpupower &> /dev/null; then
        sudo cpupower frequency-set -g performance > /dev/null
        sudo cpupower frequency-set -u "$FREQ_TARGET" -d "$FREQ_TARGET" > /dev/null
    fi
}

restore_env() {
    echo ""
    echo "=== [Teardown] Restoring Environment ==="
    if command -v cpupower &> /dev/null; then
        sudo cpupower frequency-set -g powersave > /dev/null || true
    fi
}

trap restore_env EXIT
mkdir -p output/ExperienceGEMM
setup_env

echo "=== Compiling Full GEMM Benchmark ==="
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
cmake .. -DENABLE_PROFILE_MATMUL=OFF -DCMAKE_BUILD_TYPE=Release
make -j4 test_benchmark_large
cd ..

build_bench_cmd() {
    local kernel="$1"
    local kc="$2"
    local m="$3"
    local k="$4"
    local n="$5"
    local threads="$6"
    local reps="$7"
    local -a cmd

    cmd=(
        env
        MATMUL_IMPL=omp_gotoblas_avx2
        MATMUL_GOTO_KERNEL="$kernel"
        MATMUL_PACK_M="$PACK_M"
        MATMUL_PACK_N="$PACK_N"
        MATMUL_PACK_K="$kc"
        OMP_NUM_THREADS="$threads"
        OMP_PROC_BIND=true
        OMP_PLACES=cores
    )

    if [ "$USE_TASKSET" = "true" ] && command -v taskset &> /dev/null; then
        cmd+=(taskset -c "$CORE_RANGE")
    fi

    cmd+=("./$BUILD_DIR/test_benchmark_large" "$m" "$k" "$n" "$reps")
    printf '%q ' "${cmd[@]}"
}

emit_case() {
    local scenario="$1"
    local family="$2"
    local batch="$3"
    local m="$4"
    local k="$5"
    local n="$6"

    for kernel in "${KERNEL_SHAPES[@]}"; do
        for kc in "${KC_VALUES[@]}"; do
            for threads in "${THREADS_LIST[@]}"; do
                local bench_cmd output mean std actual_reps mean_us std_us gflops
                bench_cmd=$(build_bench_cmd "$kernel" "$kc" "$m" "$k" "$n" "$threads" "$REPS")

                echo "---------------------------------------------------"
                echo "Running: scenario=$scenario family=$family batch=$batch M=$m K=$k N=$n kernel=$kernel kc=$kc threads=$threads"

                output=$(eval "$bench_cmd" 2>&1)
                mean=$(echo "$output" | grep "Mean:" | awk '{print $3}')
                std=$(echo "$output" | grep "Mean:" | awk '{print $6}')
                actual_reps=$(echo "$output" | grep "Mean:" | sed -E 's/.*Reps: ([0-9]+).*/\1/')
                mean_us=$(awk -v val="$mean" 'BEGIN {printf "%.2f", val * 1000000}')
                std_us=$(awk -v val="$std" 'BEGIN {printf "%.2f", val * 1000000}')
                gflops=$(awk -v m="$m" -v k="$k" -v n="$n" -v t="$mean" 'BEGIN {printf "%.4f", (2.0 * m * k * n) / t / 1e9}')

                echo "  -> Time: ${mean_us} us | GFLOPS: ${gflops}"
                echo "${scenario},${family},${batch},${m},${k},${n},${threads},${kernel},${kc},${mean_us},${std_us},${gflops},${actual_reps}" >> "$OUTPUT_CSV"
            done
        done
    done
}

echo "Scenario,Family,Batch,M,K,N,Threads,KernelShape,KC,Time_us,StdDev_us,GFLOPS,Reps" > "$OUTPUT_CSV"

for batch in "${BATCHES[@]}"; do
    # MLP on MNIST: input_dim=784, hidden=128, classes=10
    emit_case "mlp_fc1_b${batch}" "mlp" "$batch" "$batch" 784 128
    emit_case "mlp_fc2_b${batch}" "mlp" "$batch" "$batch" 128 10
    emit_case "mlp_fc1_hidden64_b${batch}" "mlp" "$batch" "$batch" 784 64
    emit_case "mlp_fc1_hidden256_b${batch}" "mlp" "$batch" "$batch" 784 256

    # CNN path-faithful cases under the current dispatch:
    # keep only NN calls that can currently hit omp_gotoblas_avx2.
    emit_case "cnn_conv1_dX_b${batch}" "cnn_backward" "$batch" "$((batch * 28 * 28))" 6 25
    emit_case "cnn_conv2_dX_b${batch}" "cnn_backward" "$batch" "$((batch * 10 * 10))" 16 150

    # LeNet-5 FC stack after flatten=16*5*5=400, then 120, 84, 10
    emit_case "cnn_fc1_b${batch}" "cnn" "$batch" "$batch" 400 120
    emit_case "cnn_fc2_b${batch}" "cnn" "$batch" "$batch" 120 84
    emit_case "cnn_fc3_b${batch}" "cnn" "$batch" "$batch" 84 10
    emit_case "cnn_fc1_wide_b${batch}" "cnn" "$batch" "$batch" 400 256
    emit_case "cnn_fc2_smallk_b${batch}" "cnn" "$batch" "$batch" 84 32
done

echo "Done. Results saved to $OUTPUT_CSV"
