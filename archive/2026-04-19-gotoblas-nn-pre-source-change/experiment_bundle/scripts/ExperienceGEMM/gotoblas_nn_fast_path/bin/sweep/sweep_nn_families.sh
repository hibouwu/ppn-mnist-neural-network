#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$ROOT_DIR/../../.." && pwd)"
FAMILIES_YAML="${FAMILIES_YAML:-$ROOT_DIR/config/gotoblas_nn_families.yaml}"
SEARCH_SPACE_YAML="${SEARCH_SPACE_YAML:-$ROOT_DIR/config/gotoblas_nn_search_space.yaml}"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
BENCH_BIN="${BENCH_BIN:-$BUILD_DIR/test_benchmark_large}"
OUTPUT_CSV="${OUTPUT_CSV:-$ROOT_DIR/output/sweep/gotoblas_nn_family_sweep.csv}"
USE_TASKSET="${USE_TASKSET:-false}"
CORE_RANGE="${CORE_RANGE:-0-7}"
FAMILY_FILTER="${FAMILY_FILTER:-}"
SCENARIO_FILTER="${SCENARIO_FILTER:-}"
SEARCH_PHASE="${SEARCH_PHASE:-layer_a_coarse}"

mkdir -p "$(dirname "$OUTPUT_CSV")"

if [[ ! -x "$BENCH_BIN" ]]; then
    echo "Benchmark binary not found: $BENCH_BIN" >&2
    echo "Build it first, e.g. cmake --build $BUILD_DIR --target test_benchmark_large" >&2
    exit 1
fi

readarray -t CONFIG_LINES < <(python3 - "$FAMILIES_YAML" "$SEARCH_SPACE_YAML" <<'PY'
import sys
import yaml

families_path, search_path = sys.argv[1], sys.argv[2]
with open(families_path, "r", encoding="utf-8") as f:
    families = yaml.safe_load(f)
with open(search_path, "r", encoding="utf-8") as f:
    search = yaml.safe_load(f)

phase = None
for item in search["phases"]:
    if item["phase"] == __import__("os").environ.get("SEARCH_PHASE", "layer_a_coarse"):
        phase = item
        break
if phase is None:
    raise SystemExit("missing search phase in search space")

search_params = phase["search_params"]
record_only = phase["record_only_params"]

kernels = search_params.get("MATMUL_GOTO_KERNEL", [record_only.get("MATMUL_GOTO_KERNEL", "")])
kc_values = search_params.get("MATMUL_PACK_K", [record_only.get("MATMUL_PACK_K", 128)])
threads_list = search_params.get("OMP_NUM_THREADS", [record_only.get("OMP_NUM_THREADS", 1)])
pack_m_values = search_params.get("MATMUL_PACK_M", [record_only.get("MATMUL_PACK_M", 256)])
pack_n_values = search_params.get("MATMUL_PACK_N", [record_only.get("MATMUL_PACK_N", 256)])
matmul_impl = record_only.get("MATMUL_IMPL", "omp_gotoblas_avx2")
omp_proc_bind = str(record_only.get("OMP_PROC_BIND", "true")).lower()
omp_places = str(record_only.get("OMP_PLACES", "cores"))
repeats = phase["budget"]["repeats"]
probe_repeats = phase["budget"].get("probe_repeats", min(repeats, 3))
target_runtime_ms = phase["budget"].get("target_runtime_ms")
min_repeats = phase["budget"].get("min_repeats", repeats)
max_repeats = phase["budget"].get("max_repeats", repeats)

family_filter = __import__("os").environ.get("FAMILY_FILTER", "").strip()
scenario_filter = __import__("os").environ.get("SCENARIO_FILTER", "").strip()

for family in families["eligible_families"]:
    family_id = family["family_id"]
    if family_filter and family_filter != family_id:
        continue
    for rep in family["representative_shapes"]:
        m, k, n = rep["shape"]
        scenario = rep["scenario"]
        if scenario_filter and scenario_filter != scenario:
            continue
        for kernel in kernels:
            for kc in kc_values:
                for threads in threads_list:
                    for pack_m in pack_m_values:
                        for pack_n in pack_n_values:
                            print(
                                "\t".join(
                                    [
                                        family_id,
                                        scenario,
                                        str(m),
                                        str(k),
                                        str(n),
                                        kernel,
                                        str(kc),
                                        str(threads),
                                        str(pack_m),
                                        str(pack_n),
                                        str(repeats),
                                        str(probe_repeats),
                                        "" if target_runtime_ms is None else str(target_runtime_ms),
                                        str(min_repeats),
                                        str(max_repeats),
                                        str(matmul_impl),
                                        str(omp_proc_bind),
                                        str(omp_places),
                                    ]
                                )
                            )
PY
)

echo "phase,family_id,scenario,M,K,N,kernel,kc,threads,pack_m,pack_n,repeats,probe_repeats,target_runtime_ms,min_repeats,max_repeats,matmul_impl,omp_proc_bind,omp_places,time_s,stddev_s,reps,gflops" > "$OUTPUT_CSV"

for line in "${CONFIG_LINES[@]}"; do
    IFS=$'\t' read -r family_id scenario m k n kernel kc threads pack_m pack_n repeats probe_repeats target_runtime_ms min_repeats max_repeats matmul_impl omp_proc_bind omp_places <<<"$line"

    cmd_base=(
        env
        MATMUL_IMPL="$matmul_impl"
        MATMUL_GOTO_KERNEL="$kernel"
        MATMUL_PACK_M="$pack_m"
        MATMUL_PACK_N="$pack_n"
        MATMUL_PACK_K="$kc"
        OMP_NUM_THREADS="$threads"
        OMP_PROC_BIND="$omp_proc_bind"
        OMP_PLACES="$omp_places"
    )

    if [[ "$USE_TASKSET" == "true" ]] && command -v taskset >/dev/null 2>&1; then
        cmd_base+=(taskset -c "$CORE_RANGE")
    fi

    final_repeats="$repeats"

    if [[ -n "$target_runtime_ms" ]]; then
        probe_cmd=("${cmd_base[@]}" "$BENCH_BIN" "$m" "$k" "$n" "$probe_repeats")
        echo "Probing family=$family_id scenario=$scenario M=$m K=$k N=$n kernel=$kernel kc=$kc threads=$threads probe_repeats=$probe_repeats"
        probe_output="$("${probe_cmd[@]}" 2>&1)"
        probe_mean="$(echo "$probe_output" | sed -n 's/.*Mean: \([0-9.]*\) s, StdDev: \([0-9.]*\) s, Reps: \([0-9]*\).*/\1/p')"

        if [[ -z "$probe_mean" ]]; then
            echo "Failed to parse probe benchmark output for $scenario" >&2
            echo "$probe_output" >&2
            exit 1
        fi

        final_repeats="$(python3 - "$probe_mean" "$target_runtime_ms" "$min_repeats" "$max_repeats" <<'PY'
import math
import sys

probe_mean = float(sys.argv[1])
target_runtime_ms = float(sys.argv[2])
min_repeats = int(sys.argv[3])
max_repeats = int(sys.argv[4])

target_s = target_runtime_ms / 1000.0
if probe_mean <= 0.0:
    repeats = min_repeats
else:
    repeats = math.ceil(target_s / probe_mean)
repeats = max(min_repeats, repeats)
repeats = min(max_repeats, repeats)
print(repeats)
PY
)"
    fi

    cmd=("${cmd_base[@]}" "$BENCH_BIN" "$m" "$k" "$n" "$final_repeats")

    echo "Running family=$family_id scenario=$scenario M=$m K=$k N=$n kernel=$kernel kc=$kc threads=$threads repeats=$final_repeats"
    output="$("${cmd[@]}" 2>&1)"
    mean="$(echo "$output" | sed -n 's/.*Mean: \([0-9.]*\) s, StdDev: \([0-9.]*\) s, Reps: \([0-9]*\).*/\1/p')"
    stddev="$(echo "$output" | sed -n 's/.*Mean: \([0-9.]*\) s, StdDev: \([0-9.]*\) s, Reps: \([0-9]*\).*/\2/p')"
    reps_done="$(echo "$output" | sed -n 's/.*Mean: \([0-9.]*\) s, StdDev: \([0-9.]*\) s, Reps: \([0-9]*\).*/\3/p')"

    if [[ -z "$mean" || -z "$stddev" || -z "$reps_done" ]]; then
        echo "Failed to parse benchmark output for $scenario" >&2
        echo "$output" >&2
        exit 1
    fi

    gflops="$(awk -v m="$m" -v k="$k" -v n="$n" -v t="$mean" 'BEGIN {printf "%.4f", (2.0 * m * k * n) / t / 1e9}')"
    echo "$SEARCH_PHASE,$family_id,$scenario,$m,$k,$n,$kernel,$kc,$threads,$pack_m,$pack_n,$final_repeats,$probe_repeats,$target_runtime_ms,$min_repeats,$max_repeats,$matmul_impl,$omp_proc_bind,$omp_places,$mean,$stddev,$reps_done,$gflops" >> "$OUTPUT_CSV"
done

echo "Wrote $OUTPUT_CSV"
