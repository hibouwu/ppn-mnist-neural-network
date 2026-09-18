#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_OUT_DIR="${OUT_DIR:-${ROOT_DIR}/output/mpi_scaling}"

NP_LIST="${NP_LIST:-1 2 4}"
GLOBAL_BATCH="${GLOBAL_BATCH:-256}"
MODEL="${MODEL:-cnn}"
OPTIMIZER="${OPTIMIZER:-sgd}"
EPOCHS="${EPOCHS:-1}"
SEED="${SEED:-42}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/mnist}"

mkdir -p "${BASE_OUT_DIR}"
SUMMARY_CSV="${BASE_OUT_DIR}/mpi_scaling.csv"
echo "np,global_batch,local_batch,epochs,final_test_accuracy_pct,real_s,samples_per_s,speedup_vs_np1,log_file" > "${SUMMARY_CSV}"

base_real=""

for np in ${NP_LIST}; do
    if (( GLOBAL_BATCH % np != 0 )); then
        echo "Error: GLOBAL_BATCH=${GLOBAL_BATCH} must be divisible by np=${np}." >&2
        exit 1
    fi

    local_batch=$((GLOBAL_BATCH / np))
    tag="${MODEL}_${OPTIMIZER}_${EPOCHS}ep_np${np}_gb${GLOBAL_BATCH}_lb${local_batch}_s${SEED}"
    run_out_dir="${BASE_OUT_DIR}/runs"

    echo "[RUN] np=${np}, global_batch=${GLOBAL_BATCH}, local_batch=${local_batch}"
    BUILD_DIR="${ROOT_DIR}/build-mpi" \
    OUT_DIR="${run_out_dir}" \
    DATA_DIR="${DATA_DIR}" \
    NPROC="${np}" \
    MODEL="${MODEL}" \
    OPTIMIZER="${OPTIMIZER}" \
    EPOCHS="${EPOCHS}" \
    BATCH_SIZE="${local_batch}" \
    SEED="${SEED}" \
    TAG="${tag}" \
    "${ROOT_DIR}/scripts/Performance/run_mpi_local.sh"

    log_file="${run_out_dir}/${tag}.log"
    if [[ ! -f "${log_file}" ]]; then
        echo "Error: expected log file not found: ${log_file}" >&2
        exit 1
    fi

    acc="$(awk -F': ' '/Final Test Accuracy:/ {gsub(/%/, "", $2); print $2}' "${log_file}" | tail -n 1)"
    real_t="$(awk '/^real / {print $2}' "${log_file}" | tail -n 1)"
    train_samples="$(awk '/Loaded [0-9]+ training samples and [0-9]+ test samples\./ {print $2}' "${log_file}" | tail -n 1)"

    if [[ -z "${acc}" || -z "${real_t}" || -z "${train_samples}" ]]; then
        echo "Error: failed to parse accuracy, runtime, or sample count from ${log_file}" >&2
        exit 1
    fi

    if [[ -z "${base_real}" ]]; then
        base_real="${real_t}"
    fi

    samples_per_s="$(awk -v n="${train_samples}" -v e="${EPOCHS}" -v t="${real_t}" 'BEGIN { printf "%.4f", (n * e) / t }')"
    speedup="$(awk -v base="${base_real}" -v t="${real_t}" 'BEGIN { printf "%.4f", base / t }')"

    echo "${np},${GLOBAL_BATCH},${local_batch},${EPOCHS},${acc},${real_t},${samples_per_s},${speedup},${log_file}" >> "${SUMMARY_CSV}"
done

echo "[DONE] Summary written to ${SUMMARY_CSV}"
