#!/bin/bash

set -euo pipefail

OUTPUT_CSV="output/ExperienceGEMM/gotoblas_avx2_kc_sweep.csv"
FREQ_TARGET="${FREQ_TARGET:-4000MHz}"
BUILD_DIR="${BUILD_DIR:-build}"
CORE_RANGE="${CORE_RANGE:-0-7}"
USE_TASKSET="${USE_TASKSET:-true}"
ENABLE_PERF="${ENABLE_PERF:-true}"
PERF_REPS="${PERF_REPS:-5}"

KERNEL_SHAPES_STR="${KERNEL_SHAPES:-avx2_4x16 avx2_8x8}"
KC_VALUES_STR="${KC_VALUES:-128 192 256}"
SIZES_STR="${SIZES:-128 512 1024 2048}"
THREADS_LIST_STR="${THREADS_LIST:-1 2 4 8}"
REPS="${REPS:-100}"
PACK_M="${PACK_M:-256}"
PACK_N="${PACK_N:-256}"

IFS=' ' read -r -a KERNEL_SHAPES <<< "$KERNEL_SHAPES_STR"
IFS=' ' read -r -a KC_VALUES <<< "$KC_VALUES_STR"
IFS=' ' read -r -a SIZES <<< "$SIZES_STR"
IFS=' ' read -r -a THREADS_LIST <<< "$THREADS_LIST_STR"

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

HAS_PERF=false
if [ "$ENABLE_PERF" = "true" ] && command -v perf &> /dev/null; then
    HAS_PERF=true
fi

build_bench_cmd() {
    local kernel="$1"
    local kc="$2"
    local size="$3"
    local threads="$4"
    local reps="$5"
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

    cmd+=("./$BUILD_DIR/test_benchmark_large" "$size" "$size" "$size" "$reps")

    printf '%q ' "${cmd[@]}"
}

extract_metric() {
    local text="$1"
    local event_name="$2"
    local out_var="$3"
    local std_var="$4"
    local line value variance_pct

    line=$(echo "$text" | grep -F "$event_name" | head -n 1 || true)
    value=$(echo "$line" | awk -F, '{print $1}' | tr -d ' ')
    variance_pct=$(echo "$line" | awk -F, '{print $4}' | sed 's/%//' | tr -d ' ')

    if [ -n "$value" ] && [[ "$value" != "<not"* ]]; then
        printf -v "$out_var" "%s" "$value"
        if [ -n "$variance_pct" ] && [[ "$variance_pct" != "<not"* ]]; then
            printf -v "$std_var" "%s" "$(awk -v mean="$value" -v var="$variance_pct" 'BEGIN {printf "%.2f", mean * var / 100}')"
        fi
    fi
}

echo "KernelShape,KC,PackM,PackN,Size,Threads,Time_us,StdDev_us,GFLOPS,Instructions,Instr_StdDev,Cycles,Cycles_StdDev,IPC,IPC_StdDev,L1DMisses,L1DMisses_StdDev,L1DMissesPerKInst,L1DMissesPerKInst_StdDev,DTLBMisses,DTLBMisses_StdDev,DTLBMissesPerKInst,DTLBMissesPerKInst_StdDev,ContextSwitches,CpuMigrations,Reps" > "$OUTPUT_CSV"

for kernel in "${KERNEL_SHAPES[@]}"; do
    for kc in "${KC_VALUES[@]}"; do
        for size in "${SIZES[@]}"; do
            for threads in "${THREADS_LIST[@]}"; do
                bench_cmd=$(build_bench_cmd "$kernel" "$kc" "$size" "$threads" "$REPS")
                echo "---------------------------------------------------"
                echo "Running: kernel=$kernel kc=$kc size=$size threads=$threads"

                output=$(eval "$bench_cmd" 2>&1)
                mean=$(echo "$output" | grep "Mean:" | awk '{print $3}')
                std=$(echo "$output" | grep "Mean:" | awk '{print $6}')
                mean_us=$(awk -v val="$mean" 'BEGIN {printf "%.2f", val * 1000000}')
                std_us=$(awk -v val="$std" 'BEGIN {printf "%.2f", val * 1000000}')
                gflops=$(awk -v n="$size" -v t="$mean" 'BEGIN {printf "%.4f", (2.0 * n * n * n) / t / 1e9}')

                instructions="N/A"; instr_std="N/A"
                cycles="N/A"; cycles_std="N/A"
                ipc="N/A"; ipc_std="N/A"
                l1d_misses="N/A"; l1d_misses_std="N/A"
                l1d_misses_per_kinst="N/A"; l1d_misses_per_kinst_std="N/A"
                dtlb_misses="N/A"; dtlb_misses_std="N/A"
                dtlb_misses_per_kinst="N/A"; dtlb_misses_per_kinst_std="N/A"
                ctx="N/A"
                cpu_mig="N/A"

                if [ "$HAS_PERF" = "true" ]; then
                    perf_core_output=$(perf stat -x, -r "$PERF_REPS" -e instructions,cycles,context-switches,cpu-migrations \
                        $bench_cmd 2>&1)
                    extract_metric "$perf_core_output" "instructions" instructions instr_std
                    extract_metric "$perf_core_output" "cycles" cycles cycles_std
                    extract_metric "$perf_core_output" "context-switches" ctx _
                    extract_metric "$perf_core_output" "cpu-migrations" cpu_mig _

                    if [ "$instructions" != "N/A" ] && [ "$cycles" != "N/A" ] && [ "$cycles" != "0" ]; then
                        ipc=$(awk -v instr="$instructions" -v cyc="$cycles" 'BEGIN {printf "%.4f", instr / cyc}')
                        if [ "$instr_std" != "N/A" ] && [ "$cycles_std" != "N/A" ]; then
                            ipc_std=$(awk -v ipc_val="$ipc" -v instr="$instructions" -v instr_s="$instr_std" \
                                          -v cyc="$cycles" -v cyc_s="$cycles_std" \
                                          'BEGIN {
                                              rel_i = instr_s / instr
                                              rel_c = cyc_s / cyc
                                              rel_ipc = sqrt(rel_i*rel_i + rel_c*rel_c)
                                              printf "%.4f", ipc_val * rel_ipc
                                          }')
                        fi
                    fi

                    perf_mem_output=$(perf stat -x, -r "$PERF_REPS" -e l1-dcache-load-misses,dtlb-load-misses \
                        $bench_cmd 2>&1)
                    extract_metric "$perf_mem_output" "l1-dcache-load-misses" l1d_misses l1d_misses_std
                    extract_metric "$perf_mem_output" "dtlb-load-misses" dtlb_misses dtlb_misses_std

                    if [ "$instructions" != "N/A" ] && [ "$instructions" != "0" ]; then
                        if [ "$l1d_misses" != "N/A" ]; then
                            l1d_misses_per_kinst=$(awk -v miss="$l1d_misses" -v instr="$instructions" 'BEGIN {printf "%.6f", miss * 1000.0 / instr}')
                            if [ "$l1d_misses_std" != "N/A" ] && [ "$instr_std" != "N/A" ] && [ "$l1d_misses" != "0" ]; then
                                l1d_misses_per_kinst_std=$(awk -v val="$l1d_misses_per_kinst" -v miss="$l1d_misses" -v miss_sd="$l1d_misses_std" -v instr="$instructions" -v instr_sd="$instr_std" \
                                    'BEGIN {
                                        rel_m = miss_sd / miss
                                        rel_i = instr_sd / instr
                                        rel = sqrt(rel_m*rel_m + rel_i*rel_i)
                                        printf "%.6f", val * rel
                                    }')
                            fi
                        fi
                        if [ "$dtlb_misses" != "N/A" ]; then
                            dtlb_misses_per_kinst=$(awk -v miss="$dtlb_misses" -v instr="$instructions" 'BEGIN {printf "%.6f", miss * 1000.0 / instr}')
                            if [ "$dtlb_misses_std" != "N/A" ] && [ "$instr_std" != "N/A" ] && [ "$dtlb_misses" != "0" ]; then
                                dtlb_misses_per_kinst_std=$(awk -v val="$dtlb_misses_per_kinst" -v miss="$dtlb_misses" -v miss_sd="$dtlb_misses_std" -v instr="$instructions" -v instr_sd="$instr_std" \
                                    'BEGIN {
                                        rel_m = miss_sd / miss
                                        rel_i = instr_sd / instr
                                        rel = sqrt(rel_m*rel_m + rel_i*rel_i)
                                        printf "%.6f", val * rel
                                    }')
                            fi
                        fi
                    fi
                fi

                echo "  -> Time: ${mean_us} us | GFLOPS: ${gflops} | IPC: ${ipc} | L1D miss/1k inst: ${l1d_misses_per_kinst}"
                echo "${kernel},${kc},${PACK_M},${PACK_N},${size},${threads},${mean_us},${std_us},${gflops},${instructions},${instr_std},${cycles},${cycles_std},${ipc},${ipc_std},${l1d_misses},${l1d_misses_std},${l1d_misses_per_kinst},${l1d_misses_per_kinst_std},${dtlb_misses},${dtlb_misses_std},${dtlb_misses_per_kinst},${dtlb_misses_per_kinst_std},${ctx},${cpu_mig},${REPS}" >> "$OUTPUT_CSV"
            done
        done
    done
done

echo "Done. Results saved to $OUTPUT_CSV"
