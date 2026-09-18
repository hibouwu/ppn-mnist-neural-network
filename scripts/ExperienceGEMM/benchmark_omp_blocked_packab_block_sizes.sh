#!/bin/bash

# Benchmark omp_blocked_packab while sweeping the three packing tile sizes.
# The experiment is intentionally staged instead of fully factorial:
# 1. thread_scaling_baseline: establish a baseline with one representative pack triplet
# 2. sweep_pack_m: vary only MATMUL_PACK_M
# 3. sweep_pack_n: vary only MATMUL_PACK_N
# 4. sweep_pack_k: vary only MATMUL_PACK_K
#
# This keeps the run count manageable while making attribution easier:
# if performance moves in one phase, it is clear which packing axis caused it.

set -euo pipefail

OUTPUT_CSV="output/ExperienceGEMM/omp_blocked_packab_block_sizes.csv"
FREQ_TARGET="${FREQ_TARGET:-4000MHz}"
BUILD_DIR="${BUILD_DIR:-build}"
CORE_RANGE="${CORE_RANGE:-0-15}"
USE_TASKSET="${USE_TASKSET:-true}"

BASE_PACK_M="${BASE_PACK_M:-64}"
BASE_PACK_N="${BASE_PACK_N:-64}"
BASE_PACK_K="${BASE_PACK_K:-64}"

SIZES_STR="${SIZES:-256 512 1024 1536}"
THREADS_LIST_STR="${THREADS_LIST:-1 2 4 8 16}"
PACK_M_VALUES_STR="${PACK_M_VALUES:-32 48 64 96 128}"
PACK_N_VALUES_STR="${PACK_N_VALUES:-32 48 64 96 128}"
PACK_K_VALUES_STR="${PACK_K_VALUES:-16 24 32 48 64 96}"

IFS=' ' read -r -a SIZES <<< "$SIZES_STR"
IFS=' ' read -r -a THREADS_LIST <<< "$THREADS_LIST_STR"
IFS=' ' read -r -a PACK_M_VALUES <<< "$PACK_M_VALUES_STR"
IFS=' ' read -r -a PACK_N_VALUES <<< "$PACK_N_VALUES_STR"
IFS=' ' read -r -a PACK_K_VALUES <<< "$PACK_K_VALUES_STR"

REPS="${REPS:-2000}"
ENABLE_PERF="${ENABLE_PERF:-false}"

setup_env() {
    echo "=== [Setup] Configuring Execution Environment ==="
    if command -v cpupower &> /dev/null; then
        echo "  -> Setting CPU Governor to 'performance'..."
        sudo cpupower frequency-set -g performance > /dev/null
        echo "  -> Locking CPU Frequency to $FREQ_TARGET..."
        sudo cpupower frequency-set -u "$FREQ_TARGET" -d "$FREQ_TARGET" > /dev/null
        local current_freq
        current_freq=$(cpupower frequency-info | grep "current CPU frequency" | head -n 1 || true)
        if [ -n "$current_freq" ]; then
            echo "  -> $current_freq"
        fi
    else
        echo "  [WARNING] 'cpupower' not found."
    fi
}

restore_env() {
    echo ""
    echo "=== [Teardown] Restoring Environment ==="
    if command -v cpupower &> /dev/null; then
        sudo cpupower frequency-set -g powersave > /dev/null || true
    fi
    echo "Done."
}

trap restore_env EXIT
mkdir -p output/ExperienceGEMM
setup_env

echo "=== Compiling Benchmark Tool ==="
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
cmake .. -DENABLE_PROFILE_MATMUL=OFF -DCMAKE_BUILD_TYPE=Release
make -j4 test_benchmark_large
cd ..

HAS_PERF=false
if [ "$ENABLE_PERF" = "true" ] && command -v perf &> /dev/null; then
    HAS_PERF=true
fi

echo "Phase,Implementation,PackM,PackN,PackK,M,N,K,Threads,Time_us,StdDev_us,Instructions,Instr_StdDev,Cycles,Cycles_StdDev,IPC,IPC_StdDev,CS,CS_StdDev,CacheMisses,Cache_StdDev,CacheReferences,CacheRef_StdDev,CpuMigrations,Mig_StdDev,L1DLoads,L1DLoads_StdDev,L1DMisses,L1DMisses_StdDev,DTLBLoads,DTLBLoads_StdDev,DTLBMisses,DTLBMisses_StdDev,ITLBLoads,ITLBLoads_StdDev,ITLBMisses,ITLBMisses_StdDev,L2DataAccesses,L2DataAccesses_StdDev,L2DataHits,L2DataHits_StdDev,L2DataMisses,L2DataMisses_StdDev,Reps" > "$OUTPUT_CSV"

echo "=== Benchmarking omp_blocked_packab ==="
echo "Results will be saved to: $OUTPUT_CSV"
echo "Baseline pack triplet: M=$BASE_PACK_M N=$BASE_PACK_N K=$BASE_PACK_K"
echo "Core pinning: USE_TASKSET=$USE_TASKSET CORE_RANGE=$CORE_RANGE"

build_bench_cmd() {
    local m="$1"
    local k="$2"
    local n="$3"
    local reps="$4"

    local -a cmd
    if [ "$USE_TASKSET" = "true" ] && command -v taskset &> /dev/null; then
        cmd=(taskset -c "$CORE_RANGE" "./$BUILD_DIR/test_benchmark_large" "$m" "$k" "$n" "$reps")
    else
        cmd=("./$BUILD_DIR/test_benchmark_large" "$m" "$k" "$n" "$reps")
    fi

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

run_test() {
    local phase="$1"
    local pack_m="$2"
    local pack_n="$3"
    local pack_k="$4"
    local m="$5"
    local n="$6"
    local k="$7"
    local threads="$8"

    export MATMUL_IMPL=omp_blocked_packab
    export MATMUL_PACK_M="$pack_m"
    export MATMUL_PACK_N="$pack_n"
    export MATMUL_PACK_K="$pack_k"
    export OMP_NUM_THREADS="$threads"
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OMP_DYNAMIC=false
    export OMP_PROC_BIND=true
    export OMP_PLACES=cores

    echo "---------------------------------------------------"
    echo "Running: $phase | M=$m N=$n K=$k | Threads=$threads | PackM=$pack_m PackN=$pack_n PackK=$pack_k"

    local output mean std actual_reps mean_us std_us
    local bench_cmd
    bench_cmd=$(build_bench_cmd "$m" "$k" "$n" "$REPS")
    output=$(eval "$bench_cmd")

    mean=$(echo "$output" | grep "Mean:" | awk '{print $3}')
    std=$(echo "$output" | grep "Mean:" | awk '{print $6}')
    actual_reps=$(echo "$output" | grep "Mean:" | awk '{print $9}')

    mean_us=$(awk -v val="$mean" 'BEGIN {printf "%.2f", val * 1000000}')
    std_us=$(awk -v val="$std" 'BEGIN {printf "%.2f", val * 1000000}')

    if [ -z "$mean" ]; then mean_us="ERR"; std_us="ERR"; fi
    if [ -z "$actual_reps" ]; then actual_reps="0"; fi

    local instructions="N/A"
    local instr_std="N/A"
    local cycles="N/A"
    local cycles_std="N/A"
    local ipc="N/A"
    local ipc_std="N/A"
    local ctx="N/A"
    local ctx_std="N/A"
    local cache_miss="N/A"
    local cache_std="N/A"
    local cache_ref="N/A"
    local cache_ref_std="N/A"
    local cpu_mig="N/A"
    local mig_std="N/A"
    local l1d_loads="N/A"
    local l1d_loads_std="N/A"
    local l1d_misses="N/A"
    local l1d_misses_std="N/A"
    local dtlb_loads="N/A"
    local dtlb_loads_std="N/A"
    local dtlb_misses="N/A"
    local dtlb_misses_std="N/A"
    local itlb_loads="N/A"
    local itlb_loads_std="N/A"
    local itlb_misses="N/A"
    local itlb_misses_std="N/A"
    local l2_accesses="N/A"
    local l2_accesses_std="N/A"
    local l2_hits="N/A"
    local l2_hits_std="N/A"
    local l2_misses="N/A"
    local l2_misses_std="N/A"

    if [ "$HAS_PERF" = true ]; then
        local perf_core_output perf_l1_tlb_output perf_l2_output perf_llc_output
        local perf_cmd
        perf_cmd=$(build_bench_cmd "$m" "$k" "$n" "$REPS")
        perf_core_output=$(perf stat -x, -r 3 -e instructions,cycles,context-switches,cpu-migrations \
            $perf_cmd 2>&1)

        extract_metric "$perf_core_output" "instructions" instructions instr_std
        extract_metric "$perf_core_output" "cycles" cycles cycles_std

        if [ -n "$instructions" ] && [ -n "$cycles" ] && [ "$cycles" != "0" ]; then
            ipc=$(awk -v instr="$instructions" -v cyc="$cycles" 'BEGIN {printf "%.4f", instr / cyc}')
            if [ -n "$instr_std" ] && [ -n "$cycles_std" ]; then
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

        extract_metric "$perf_core_output" "context-switches" ctx ctx_std
        extract_metric "$perf_core_output" "cpu-migrations" cpu_mig mig_std

        perf_llc_output=$(perf stat -x, -r 3 -e cache-misses,cache-references \
            $perf_cmd 2>&1)
        extract_metric "$perf_llc_output" "cache-misses" cache_miss cache_std
        extract_metric "$perf_llc_output" "cache-references" cache_ref cache_ref_std

        perf_l1_tlb_output=$(perf stat -x, -r 3 -e l1-dcache-loads,l1-dcache-load-misses,dtlb-loads,dtlb-load-misses,itlb-loads,itlb-load-misses \
            $perf_cmd 2>&1)
        extract_metric "$perf_l1_tlb_output" "l1-dcache-loads" l1d_loads l1d_loads_std
        extract_metric "$perf_l1_tlb_output" "l1-dcache-load-misses" l1d_misses l1d_misses_std
        extract_metric "$perf_l1_tlb_output" "dtlb-loads" dtlb_loads dtlb_loads_std
        extract_metric "$perf_l1_tlb_output" "dtlb-load-misses" dtlb_misses dtlb_misses_std
        extract_metric "$perf_l1_tlb_output" "itlb-loads" itlb_loads itlb_loads_std
        extract_metric "$perf_l1_tlb_output" "itlb-load-misses" itlb_misses itlb_misses_std

        perf_l2_output=$(perf stat -x, -r 3 -e l2_request_g1.all_dc,l2_cache_req_stat.dc_hit_in_l2,l2_cache_req_stat.ls_rd_blk_c \
            $perf_cmd 2>&1)
        extract_metric "$perf_l2_output" "l2_request_g1.all_dc" l2_accesses l2_accesses_std
        extract_metric "$perf_l2_output" "l2_cache_req_stat.dc_hit_in_l2" l2_hits l2_hits_std
        extract_metric "$perf_l2_output" "l2_cache_req_stat.ls_rd_blk_c" l2_misses l2_misses_std
    fi

    echo "  -> Time: ${mean_us} us | Threads: ${threads} | PackM=${pack_m} PackN=${pack_n} PackK=${pack_k} | Reps: ${actual_reps}"
    echo "${phase},omp_blocked_packab,${pack_m},${pack_n},${pack_k},${m},${n},${k},${threads},${mean_us},${std_us},${instructions},${instr_std},${cycles},${cycles_std},${ipc},${ipc_std},${ctx},${ctx_std},${cache_miss},${cache_std},${cache_ref},${cache_ref_std},${cpu_mig},${mig_std},${l1d_loads},${l1d_loads_std},${l1d_misses},${l1d_misses_std},${dtlb_loads},${dtlb_loads_std},${dtlb_misses},${dtlb_misses_std},${itlb_loads},${itlb_loads_std},${itlb_misses},${itlb_misses_std},${l2_accesses},${l2_accesses_std},${l2_hits},${l2_hits_std},${l2_misses},${l2_misses_std},${actual_reps}" >> "$OUTPUT_CSV"
}

echo "=== Phase 1: thread_scaling_baseline ==="
for size in "${SIZES[@]}"; do
    for threads in "${THREADS_LIST[@]}"; do
        run_test "thread_scaling_baseline" "$BASE_PACK_M" "$BASE_PACK_N" "$BASE_PACK_K" "$size" "$size" "$size" "$threads"
    done
done

echo "=== Phase 2: sweep_pack_m ==="
for pack_m in "${PACK_M_VALUES[@]}"; do
    for size in "${SIZES[@]}"; do
        for threads in "${THREADS_LIST[@]}"; do
            run_test "sweep_pack_m" "$pack_m" "$BASE_PACK_N" "$BASE_PACK_K" "$size" "$size" "$size" "$threads"
        done
    done
done

echo "=== Phase 3: sweep_pack_n ==="
for pack_n in "${PACK_N_VALUES[@]}"; do
    for size in "${SIZES[@]}"; do
        for threads in "${THREADS_LIST[@]}"; do
            run_test "sweep_pack_n" "$BASE_PACK_M" "$pack_n" "$BASE_PACK_K" "$size" "$size" "$size" "$threads"
        done
    done
done

echo "=== Phase 4: sweep_pack_k ==="
for pack_k in "${PACK_K_VALUES[@]}"; do
    for size in "${SIZES[@]}"; do
        for threads in "${THREADS_LIST[@]}"; do
            run_test "sweep_pack_k" "$BASE_PACK_M" "$BASE_PACK_N" "$pack_k" "$size" "$size" "$size" "$threads"
        done
    done
done

echo "Done. Results saved to $OUTPUT_CSV"
