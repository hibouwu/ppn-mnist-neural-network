#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SBATCH_SCRIPT="${SCRIPT_DIR}/ovlp_timg_smoke.sbatch"
LOG_DIR="${PPN_SBATCH_LOG_DIR:-${PROJECT_ROOT}/output/slurm_logs}"

mkdir -p "${LOG_DIR}"

if [[ ! -f "${SBATCH_SCRIPT}" ]]; then
    echo "Missing sbatch script: ${SBATCH_SCRIPT}" >&2
    exit 1
fi

exec sbatch \
    --chdir "${PROJECT_ROOT}" \
    --output "${LOG_DIR}/ovlp-timg-smoke-%j.out" \
    --error "${LOG_DIR}/ovlp-timg-smoke-%j.err" \
    --export "ALL,PPN_PROJECT_ROOT=${PROJECT_ROOT}" \
    "${SBATCH_SCRIPT}"
