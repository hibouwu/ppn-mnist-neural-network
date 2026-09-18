#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_PATH="${BIN_PATH:-${ROOT_DIR}/build/ppn_train}"
DATA_DIR="${DATA_DIR:-mnist}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/output/gprof_compare}"
SEED="${SEED:-42}"
BATCH_SIZE="${BATCH_SIZE:-256}"

if [[ ! -x "${BIN_PATH}" ]]; then
    echo "Error: executable not found or not executable: ${BIN_PATH}" >&2
    echo "Build first: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j\$(nproc)" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
SUMMARY_CSV="${OUT_DIR}/compare_cnn_mlp.csv"
echo "tag,model,epochs,batch_size,seed,final_test_accuracy_pct,real_s,user_s,sys_s,log_file" > "${SUMMARY_CSV}"

run_case() {
    local tag="$1"
    local model="$2"
    local epochs="$3"
    local log_file="${OUT_DIR}/${tag}.log"

    echo "[RUN] ${tag} (model=${model}, epochs=${epochs}, batch=${BATCH_SIZE}, seed=${SEED})"
    (
        cd "${ROOT_DIR}"
        /usr/bin/time -p "${BIN_PATH}" \
            --model "${model}" \
            --epochs "${epochs}" \
            --batch_size "${BATCH_SIZE}" \
            --seed "${SEED}" \
            --data_dir "${DATA_DIR}"
    ) > "${log_file}" 2>&1

    local acc real_t user_t sys_t
    acc="$(awk -F': ' '/Final Test Accuracy:/ {gsub(/%/, "", $2); print $2}' "${log_file}" | tail -n 1)"
    real_t="$(awk '/^real / {print $2}' "${log_file}" | tail -n 1)"
    user_t="$(awk '/^user / {print $2}' "${log_file}" | tail -n 1)"
    sys_t="$(awk '/^sys / {print $2}' "${log_file}" | tail -n 1)"

    if [[ -z "${acc}" || -z "${real_t}" || -z "${user_t}" || -z "${sys_t}" ]]; then
        echo "Error: failed to parse metrics from ${log_file}" >&2
        exit 1
    fi

    echo "${tag},${model},${epochs},${BATCH_SIZE},${SEED},${acc},${real_t},${user_t},${sys_t},${log_file}" >> "${SUMMARY_CSV}"
}

run_case "mlp_1ep_b${BATCH_SIZE}_s${SEED}" "mlp" "1"
run_case "mlp_3ep_b${BATCH_SIZE}_s${SEED}" "mlp" "3"
run_case "mlp_5ep_b${BATCH_SIZE}_s${SEED}" "mlp" "5"
run_case "cnn_1ep_b${BATCH_SIZE}_s${SEED}" "cnn" "1"

echo "[DONE] Summary written to ${SUMMARY_CSV}"
