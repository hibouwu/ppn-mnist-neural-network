#!/bin/bash

set -euo pipefail

OUTPUT_CSV="output/ExperienceGEMM/pure_microkernel_shapes.csv"
FREQ_TARGET="${FREQ_TARGET:-4000MHz}"
BUILD_DIR="${BUILD_DIR:-build}"
CORE_RANGE="${CORE_RANGE:-0-7}"
USE_TASKSET="${USE_TASKSET:-true}"
ENABLE_PERF="${ENABLE_PERF:-true}"
PERF_REPS="${PERF_REPS:-3}"
PERF_CALL_SCALE="${PERF_CALL_SCALE:-10}"

KERNEL_SHAPES_STR="${KERNEL_SHAPES:-avx2_6x8 avx2_8x8 avx2_4x16 avx512_8x16}"
KC_VALUES_STR="${KC_VALUES:-64 128 256 512}"
REPS="${REPS:-200}"
INNER_ITERS="${INNER_ITERS:-10000}"

IFS=' ' read -r -a KERNEL_SHAPES <<< "$KERNEL_SHAPES_STR"
IFS=' ' read -r -a KC_VALUES <<< "$KC_VALUES_STR"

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

echo "=== Compiling Pure Microkernel Benchmark ==="
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
cmake .. -DENABLE_PROFILE_MATMUL=OFF -DCMAKE_BUILD_TYPE=Release
make -j4 test_gemm_microkernel_benchmark
cd ..

HAS_PERF=false
if [ "$ENABLE_PERF" = "true" ] && command -v perf &> /dev/null; then
    HAS_PERF=true
fi

build_bench_cmd() {
    local kernel="$1"
    local kc="$2"
    local reps="$3"
    local inner_iters="$4"
    local mode="${5:-timing}"
    local -a cmd

    if [ "$USE_TASKSET" = "true" ] && command -v taskset &> /dev/null; then
        cmd=(taskset -c "$CORE_RANGE" "./$BUILD_DIR/test_gemm_microkernel_benchmark" "$kernel" "$kc" "$reps" "$inner_iters" "$mode" "$PERF_CALL_SCALE")
    else
        cmd=("./$BUILD_DIR/test_gemm_microkernel_benchmark" "$kernel" "$kc" "$reps" "$inner_iters" "$mode" "$PERF_CALL_SCALE")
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

echo "KernelShape,MR,NR,KC,FLOPsPerCall,TimedCalls,TimedFLOPs,PerfCalls,PerfFLOPs,Time_ns,StdDev_ns,GFLOPS,GFLOPS_StdDev,Instructions,Instr_StdDev,InstrPerFlop,InstrPerFlop_StdDev,Cycles,Cycles_StdDev,CyclesPerFlop,CyclesPerFlop_StdDev,IPC,IPC_StdDev,L1DLoads,L1DLoads_StdDev,L1DMisses,L1DMisses_StdDev,L1DMissesPerPerfCall,L1DMissesPerPerfCall_StdDev,L1DMissesPerKInst,L1DMissesPerKInst_StdDev,DTLBLoads,DTLBLoads_StdDev,DTLBMisses,DTLBMisses_StdDev,DTLBMissesPerPerfCall,DTLBMissesPerPerfCall_StdDev,DTLBMissesPerKInst,DTLBMissesPerKInst_StdDev,ContextSwitches,ContextSwitches_StdDev,CpuMigrations,CpuMigrations_StdDev,Reps,InnerIters" > "$OUTPUT_CSV"

for kernel in "${KERNEL_SHAPES[@]}"; do
    for kc in "${KC_VALUES[@]}"; do
        timing_cmd=$(build_bench_cmd "$kernel" "$kc" "$REPS" "$INNER_ITERS" "timing")
        perf_cmd=$(build_bench_cmd "$kernel" "$kc" "$REPS" "$INNER_ITERS" "perf")
        echo "---------------------------------------------------"
        echo "Running pure microkernel benchmark: kernel=$kernel kc=$kc"

        output=$(eval "$timing_cmd" 2>&1)
        if echo "$output" | grep -q "Kernel unavailable"; then
            echo "Skipping $kernel: unavailable on this CPU"
            continue
        fi

        mean=$(echo "$output" | grep "Mean:" | awk '{print $3}')
        std=$(echo "$output" | grep "Mean:" | awk '{print $6}')
        mr=$(echo "$output" | grep "^Kernel:" | awk -F'[,: ]+' '{print $4}')
        nr=$(echo "$output" | grep "^Kernel:" | awk -F'[,: ]+' '{print $6}')
        mean_ns=$(awk -v val="$mean" 'BEGIN {printf "%.2f", val * 1000000000}')
        std_ns=$(awk -v val="$std" 'BEGIN {printf "%.2f", val * 1000000000}')
        flops_per_call=$(awk -v mr="$mr" -v nr="$nr" -v kc="$kc" 'BEGIN {printf "%.0f", 2.0 * mr * nr * kc}')
        timed_calls=$(echo "$output" | grep "^TimedCalls:" | awk -F'[,: ]+' '{print $2}')
        timed_flops=$(awk -v fpc="$flops_per_call" -v calls="$timed_calls" 'BEGIN {printf "%.0f", fpc * calls}')
        perf_calls="N/A"
        perf_flops="N/A"
        gflops=$(awk -v fpc="$flops_per_call" -v t="$mean" 'BEGIN {printf "%.4f", (fpc / t) / 1e9}')
        gflops_std=$(awk -v g="$gflops" -v s="$std" -v t="$mean" 'BEGIN {if (t == 0) print "N/A"; else printf "%.4f", g * s / t}')

        instructions="N/A"; instr_std="N/A"
        instr_per_flop="N/A"; instr_per_flop_std="N/A"
        cycles="N/A"; cycles_std="N/A"
        cycles_per_flop="N/A"; cycles_per_flop_std="N/A"
        ipc="N/A"; ipc_std="N/A"
        l1d_loads="N/A"; l1d_loads_std="N/A"
        l1d_misses="N/A"; l1d_misses_std="N/A"
        l1d_misses_per_call="N/A"; l1d_misses_per_call_std="N/A"
        l1d_misses_per_kinst="N/A"; l1d_misses_per_kinst_std="N/A"
        dtlb_loads="N/A"; dtlb_loads_std="N/A"
        dtlb_misses="N/A"; dtlb_misses_std="N/A"
        dtlb_misses_per_call="N/A"; dtlb_misses_per_call_std="N/A"
        dtlb_misses_per_kinst="N/A"; dtlb_misses_per_kinst_std="N/A"
        ctx="N/A"; ctx_std="N/A"
        cpu_mig="N/A"; cpu_mig_std="N/A"

        if [ "$HAS_PERF" = "true" ]; then
            perf_meta_output=$(eval "$perf_cmd" 2>&1)
            if echo "$perf_meta_output" | grep -q "Kernel unavailable"; then
                echo "Skipping $kernel perf mode: unavailable on this CPU"
                continue
            fi
            perf_calls=$(echo "$perf_meta_output" | grep "^PerfCalls:" | awk -F'[,: ]+' '{print $2}')
            perf_flops=$(echo "$perf_meta_output" | grep "^PerfCalls:" | awk -F'[,: ]+' '{print $6}')

            perf_core_output=$(perf stat -x, -r "$PERF_REPS" -e instructions,cycles,context-switches,cpu-migrations \
                $perf_cmd 2>&1)
            extract_metric "$perf_core_output" "instructions" instructions instr_std
            extract_metric "$perf_core_output" "cycles" cycles cycles_std
            extract_metric "$perf_core_output" "context-switches" ctx ctx_std
            extract_metric "$perf_core_output" "cpu-migrations" cpu_mig cpu_mig_std

            if [ "$instructions" != "N/A" ] && [ "$perf_flops" != "N/A" ]; then
                instr_per_flop=$(awk -v instr="$instructions" -v pf="$perf_flops" 'BEGIN {printf "%.6f", instr / pf}')
                if [ "$instr_std" != "N/A" ]; then
                    instr_per_flop_std=$(awk -v sd="$instr_std" -v pf="$perf_flops" 'BEGIN {printf "%.6f", sd / pf}')
                fi
            fi

            if [ "$cycles" != "N/A" ] && [ "$perf_flops" != "N/A" ]; then
                cycles_per_flop=$(awk -v cyc="$cycles" -v pf="$perf_flops" 'BEGIN {printf "%.6f", cyc / pf}')
                if [ "$cycles_std" != "N/A" ]; then
                    cycles_per_flop_std=$(awk -v sd="$cycles_std" -v pf="$perf_flops" 'BEGIN {printf "%.6f", sd / pf}')
                fi
            fi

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

            perf_mem_output=$(perf stat -x, -r "$PERF_REPS" -e l1-dcache-loads,l1-dcache-load-misses,dtlb-loads,dtlb-load-misses \
                $perf_cmd 2>&1)
            extract_metric "$perf_mem_output" "l1-dcache-loads" l1d_loads l1d_loads_std
            extract_metric "$perf_mem_output" "l1-dcache-load-misses" l1d_misses l1d_misses_std
            extract_metric "$perf_mem_output" "dtlb-loads" dtlb_loads dtlb_loads_std
            extract_metric "$perf_mem_output" "dtlb-load-misses" dtlb_misses dtlb_misses_std

            if [ "$l1d_misses" != "N/A" ] && [ "$perf_calls" != "N/A" ]; then
                l1d_misses_per_call=$(awk -v miss="$l1d_misses" -v calls="$perf_calls" 'BEGIN {printf "%.6f", miss / calls}')
                if [ "$l1d_misses_std" != "N/A" ]; then
                    l1d_misses_per_call_std=$(awk -v sd="$l1d_misses_std" -v calls="$perf_calls" 'BEGIN {printf "%.6f", sd / calls}')
                fi
                if [ "$instructions" != "N/A" ] && [ "$instructions" != "0" ]; then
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
            fi

            if [ "$dtlb_misses" != "N/A" ] && [ "$perf_calls" != "N/A" ]; then
                dtlb_misses_per_call=$(awk -v miss="$dtlb_misses" -v calls="$perf_calls" 'BEGIN {printf "%.6f", miss / calls}')
                if [ "$dtlb_misses_std" != "N/A" ]; then
                    dtlb_misses_per_call_std=$(awk -v sd="$dtlb_misses_std" -v calls="$perf_calls" 'BEGIN {printf "%.6f", sd / calls}')
                fi
                if [ "$instructions" != "N/A" ] && [ "$instructions" != "0" ]; then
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

        echo "  -> Time: ${mean_ns} ns | GFLOPS: ${gflops} | Cycles/FLOP: ${cycles_per_flop} | L1D miss/1k inst: ${l1d_misses_per_kinst}"
        echo "${kernel},${mr},${nr},${kc},${flops_per_call},${timed_calls},${timed_flops},${perf_calls},${perf_flops},${mean_ns},${std_ns},${gflops},${gflops_std},${instructions},${instr_std},${instr_per_flop},${instr_per_flop_std},${cycles},${cycles_std},${cycles_per_flop},${cycles_per_flop_std},${ipc},${ipc_std},${l1d_loads},${l1d_loads_std},${l1d_misses},${l1d_misses_std},${l1d_misses_per_call},${l1d_misses_per_call_std},${l1d_misses_per_kinst},${l1d_misses_per_kinst_std},${dtlb_loads},${dtlb_loads_std},${dtlb_misses},${dtlb_misses_std},${dtlb_misses_per_call},${dtlb_misses_per_call_std},${dtlb_misses_per_kinst},${dtlb_misses_per_kinst_std},${ctx},${ctx_std},${cpu_mig},${cpu_mig_std},${REPS},${INNER_ITERS}" >> "$OUTPUT_CSV"
    done
done

echo "Done. Results saved to $OUTPUT_CSV"
