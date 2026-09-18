#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build-gprof}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/output/gprof}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/mnist}"
SEED="${SEED:-42}"
BATCH_SIZE="${BATCH_SIZE:-256}"
EPOCHS="${EPOCHS:-1}"

mkdir -p "${OUT_DIR}"

echo "[1/4] Configure profiling build (ENABLE_GPROF=ON)..."
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DENABLE_GPROF=ON

echo "[2/4] Build profiling binary..."
cmake --build "${BUILD_DIR}" -j"$(nproc)"

BIN_PATH="${BUILD_DIR}/ppn_train"
if [[ ! -x "${BIN_PATH}" ]]; then
    echo "Error: profiling binary missing: ${BIN_PATH}" >&2
    exit 1
fi

echo "[3/4] Run CNN training to generate gmon profile..."
rm -f "${OUT_DIR}"/gmon.out "${OUT_DIR}"/gmon.*
(
    cd "${OUT_DIR}"
    /usr/bin/time -p "${BIN_PATH}" \
        --model cnn \
        --epochs "${EPOCHS}" \
        --batch_size "${BATCH_SIZE}" \
        --seed "${SEED}" \
        --data_dir "${DATA_DIR}"
) > "${OUT_DIR}/run_cnn_${EPOCHS}ep_b${BATCH_SIZE}_s${SEED}.log" 2>&1

GMON_FILE="$(ls -t "${OUT_DIR}"/gmon.out "${OUT_DIR}"/gmon.* 2>/dev/null | head -n 1 || true)"
if [[ -z "${GMON_FILE}" ]]; then
    echo "Error: no gmon profile generated in ${OUT_DIR}" >&2
    exit 1
fi

echo "[4/4] Export gprof reports..."
gprof -p "${BIN_PATH}" "${GMON_FILE}" > "${OUT_DIR}/gprof_flat.txt"
gprof -q "${BIN_PATH}" "${GMON_FILE}" > "${OUT_DIR}/gprof_callgraph.txt"
gprof "${BIN_PATH}" "${GMON_FILE}" > "${OUT_DIR}/gprof_full.txt"

echo "[DONE] Generated:"
echo "  ${GMON_FILE}"
echo "  ${OUT_DIR}/gprof_flat.txt"
echo "  ${OUT_DIR}/gprof_callgraph.txt"
echo "  ${OUT_DIR}/gprof_full.txt"
