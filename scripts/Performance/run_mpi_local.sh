#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build-mpi}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/output/mpi_local}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/mnist}"

NPROC="${NPROC:-2}"
MODEL="${MODEL:-cnn}"
OPTIMIZER="${OPTIMIZER:-sgd}"
EPOCHS="${EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SEED="${SEED:-42}"
OMP_THREADS="${OMP_NUM_THREADS:-1}"

TAG="${TAG:-${MODEL}_${OPTIMIZER}_${EPOCHS}ep_np${NPROC}_b${BATCH_SIZE}_s${SEED}}"
RUN_DIR="${OUT_DIR}/${TAG}"
LOG_FILE="${OUT_DIR}/${TAG}.log"

if ! command -v mpirun >/dev/null 2>&1; then
    echo "Error: mpirun not found. Install OpenMPI first." >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

echo "[1/3] Configure MPI build..."
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DENABLE_MPI=ON

echo "[2/3] Build MPI binary..."
cmake --build "${BUILD_DIR}" -j"$(nproc)"

BIN_PATH="${BUILD_DIR}/ppn_train"
if [[ ! -x "${BIN_PATH}" ]]; then
    echo "Error: executable not found: ${BIN_PATH}" >&2
    exit 1
fi

mkdir -p "${RUN_DIR}"

echo "[3/3] Run local MPI training..."
(
    cd "${ROOT_DIR}"
    OMP_NUM_THREADS="${OMP_THREADS}" /usr/bin/time -p \
        mpirun -np "${NPROC}" "${BIN_PATH}" \
            --model "${MODEL}" \
            --optimizer "${OPTIMIZER}" \
            --epochs "${EPOCHS}" \
            --batch_size "${BATCH_SIZE}" \
            --seed "${SEED}" \
            --data_dir "${DATA_DIR}" \
            --out_dir "${RUN_DIR}"
) > "${LOG_FILE}" 2>&1

echo "[DONE] Log: ${LOG_FILE}"
echo "[DONE] Metrics dir: ${RUN_DIR}"
