#!/usr/bin/env bash
#SBATCH --job-name=ovlp-timg-smoke
#SBATCH --partition=compute
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=ovlp-timg-smoke-%j.out
#SBATCH --error=ovlp-timg-smoke-%j.err

set -Eeuo pipefail

PROJECT_ROOT="${PPN_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
BUILD_DIR="${PPN_BUILD_DIR:-${PROJECT_ROOT}/build-mpi}"
OUT_ROOT="${PPN_OUT_ROOT:-${PROJECT_ROOT}/output/cluster_runs}"
RUN_TAG="${PPN_RUN_TAG:-ovlp_timg_n8_c8_smoke}"
RUN_OUT_DIR="${OUT_ROOT}/${RUN_TAG}"
MPI_ENV_SCRIPT="${PPN_MPI_ENV_SCRIPT:-}"
MODULES_TO_LOAD="${PPN_MODULES:-}"

MODEL="${PPN_MODEL:-cnn}"
DATASET="${PPN_DATASET:-tiny-imagenet}"
GRAD_SYNC_MODE="${PPN_GRAD_SYNC_MODE:-overlap_bucketed}"
CONV_BACKEND="${PPN_CONV_BACKEND:-reference}"
BUCKET_SIZE_BYTES="${PPN_BUCKET_SIZE_BYTES:-1048576}"
BATCH_SIZE="${PPN_BATCH_SIZE:-64}"
EPOCHS="${PPN_EPOCHS:-1}"
SEED="${PPN_SEED:-42}"

resolve_data_dir() {
    if [[ -n "${PPN_DATA_DIR:-}" ]]; then
        printf '%s\n' "${PPN_DATA_DIR}"
        return 0
    fi

    local candidates=(
        "${PROJECT_ROOT}/tiny-imagenet/tiny-imagenet-200"
        "${PROJECT_ROOT}/tiny-imagenet-200"
        "${HOME}/ppn-mnist-neural-network/tiny-imagenet/tiny-imagenet-200"
        "${HOME}/ppn-mnist-neural-network/tiny-imagenet-200"
    )
    local candidate
    for candidate in "${candidates[@]}"; do
        if [[ -d "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done
    return 1
}

DATA_DIR="$(resolve_data_dir || true)"

mkdir -p "${RUN_OUT_DIR}"
exec > >(tee "${RUN_OUT_DIR}/run.log") 2>&1

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"

log() {
    printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"
}

run() {
    log "$*"
    "$@"
}

if [[ -n "${MODULES_TO_LOAD}" ]]; then
    # shellcheck disable=SC2206
    modules_array=(${MODULES_TO_LOAD})
    for module_name in "${modules_array[@]}"; do
        run module load "${module_name}"
    done
fi

if [[ -n "${MPI_ENV_SCRIPT}" ]]; then
    log "Sourcing MPI environment: ${MPI_ENV_SCRIPT}"
    export MANPATH="${MANPATH:-}"
    # shellcheck disable=SC1090
    source "${MPI_ENV_SCRIPT}"
fi

if [[ ! -x "${BUILD_DIR}/ppn_train" ]]; then
    echo "Missing executable: ${BUILD_DIR}/ppn_train" >&2
    exit 1
fi

if [[ ! -d "${DATA_DIR}" ]]; then
    echo "Tiny-ImageNet directory not found." >&2
    echo "Tried PPN_DATA_DIR='${PPN_DATA_DIR:-}' and common candidates under:" >&2
    echo "  ${PROJECT_ROOT}/tiny-imagenet/tiny-imagenet-200" >&2
    echo "  ${PROJECT_ROOT}/tiny-imagenet-200" >&2
    echo "  ${HOME}/ppn-mnist-neural-network/tiny-imagenet/tiny-imagenet-200" >&2
    echo "  ${HOME}/ppn-mnist-neural-network/tiny-imagenet-200" >&2
    exit 1
fi

log "Overlap-bucketed Tiny-ImageNet smoke test"
echo "Project root:        ${PROJECT_ROOT}"
echo "Build dir:           ${BUILD_DIR}"
echo "Data dir:            ${DATA_DIR}"
echo "Run output dir:      ${RUN_OUT_DIR}"
echo "Host:                $(hostname)"
echo "User:                ${USER:-unknown}"
echo "Slurm job id:        ${SLURM_JOB_ID:-none}"
echo "Slurm nodes:         ${SLURM_JOB_NUM_NODES:-unknown}"
echo "Slurm ntasks:        ${SLURM_NTASKS:-unknown}"
echo "Slurm tasks/node:    ${SLURM_NTASKS_PER_NODE:-unknown}"
echo "Slurm cpus/task:     ${SLURM_CPUS_PER_TASK:-unknown}"
echo "OMP_NUM_THREADS:     ${OMP_NUM_THREADS}"
echo "Model:               ${MODEL}"
echo "Dataset:             ${DATASET}"
echo "Grad sync mode:      ${GRAD_SYNC_MODE}"
echo "Conv backend:        ${CONV_BACKEND}"
echo "Bucket size bytes:   ${BUCKET_SIZE_BYTES}"
echo "Batch size:          ${BATCH_SIZE}"
echo "Epochs:              ${EPOCHS}"
echo "Seed:                ${SEED}"

if command -v srun >/dev/null 2>&1; then
    run srun --ntasks="${SLURM_NTASKS:-64}" --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" hostname
fi

TRAIN_CMD=(
    "${BUILD_DIR}/ppn_train"
    --model "${MODEL}"
    --dataset "${DATASET}"
    --data_dir "${DATA_DIR}"
    --epochs "${EPOCHS}"
    --batch_size "${BATCH_SIZE}"
    --seed "${SEED}"
    --conv_backend "${CONV_BACKEND}"
    --grad_sync_mode "${GRAD_SYNC_MODE}"
    --bucket_size_bytes "${BUCKET_SIZE_BYTES}"
    --out_dir "${RUN_OUT_DIR}"
)

log "Launching training smoke test"
run srun "${TRAIN_CMD[@]}"

if [[ ! -s "${RUN_OUT_DIR}/metrics.csv" ]]; then
    echo "Expected metrics file was not produced: ${RUN_OUT_DIR}/metrics.csv" >&2
    exit 1
fi

if [[ ! -s "${RUN_OUT_DIR}/profile_run_summary.csv" ]]; then
    echo "Expected profile summary file was not produced: ${RUN_OUT_DIR}/profile_run_summary.csv" >&2
    exit 1
fi

log "Smoke test completed successfully"
