#!/usr/bin/env bash

set -euo pipefail

ACTION="${1:-print}"

export CORE_RANGE="${CORE_RANGE:-0-7}"
export FREQ_TARGET="${FREQ_TARGET:-4000MHz}"
export USE_TASKSET="${USE_TASKSET:-true}"
export OMP_PROC_BIND_DEFAULT="${OMP_PROC_BIND_DEFAULT:-true}"
export OMP_PLACES_DEFAULT="${OMP_PLACES_DEFAULT:-cores}"
export SEARCH_PHASE_DEFAULT="${SEARCH_PHASE_DEFAULT:-layer_a_coarse}"

print_env() {
    cat <<EOF
CORE_RANGE=$CORE_RANGE
FREQ_TARGET=$FREQ_TARGET
USE_TASKSET=$USE_TASKSET
OMP_PROC_BIND_DEFAULT=$OMP_PROC_BIND_DEFAULT
OMP_PLACES_DEFAULT=$OMP_PLACES_DEFAULT
SEARCH_PHASE_DEFAULT=$SEARCH_PHASE_DEFAULT
EOF
}

apply_env() {
    print_env
    if command -v cpupower >/dev/null 2>&1; then
        sudo cpupower frequency-set -g performance
        sudo cpupower frequency-set -u "$FREQ_TARGET" -d "$FREQ_TARGET"
    else
        echo "cpupower not found; skip frequency lock" >&2
    fi
}

restore_env() {
    if command -v cpupower >/dev/null 2>&1; then
        sudo cpupower frequency-set -g powersave
    else
        echo "cpupower not found; skip governor restore" >&2
    fi
}

case "$ACTION" in
    print)
        print_env
        ;;
    apply)
        apply_env
        ;;
    restore)
        restore_env
        ;;
    *)
        echo "usage: $0 [print|apply|restore]" >&2
        exit 1
        ;;
esac
