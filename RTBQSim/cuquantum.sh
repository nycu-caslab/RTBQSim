#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUQ_DIR="${ROOT_DIR}/build/cuquantum_test"
VENV_DIR="${ROOT_DIR}/.venv"
CUQUANTUM_VENV_LIB="${VENV_DIR}/lib/python3.12/site-packages/cuquantum/lib"
CUTENSOR_VENV_LIB="${VENV_DIR}/lib/python3.12/site-packages/cutensor/lib"

if [[ -f "${VENV_DIR}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
fi

append_ld_library_path() {
  local dir="$1"
  if [[ -d "${dir}" ]]; then
    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
      export LD_LIBRARY_PATH="${dir}:${LD_LIBRARY_PATH}"
    else
      export LD_LIBRARY_PATH="${dir}"
    fi
  fi
}

: "${CUQ_BATCH_SIZE:=32}"
: "${CUQ_NUM_BATCH:=50}"
: "${CUQ_OUTPUT_STATE:=0}"
: "${CUQ_BINARY:=${CUQ_DIR}/cuquantum}"
# Fidelity comparison is disabled for this cuQuantum-only benchmark.
# : "${CUQ_FIDELITY_TEST:=1}"

append_ld_library_path "${CUQUANTUM_VENV_LIB}"
append_ld_library_path "${CUTENSOR_VENV_LIB}"

mkdir -p "${ROOT_DIR}/log/results/state"

if [[ ! -x "${CUQ_BINARY}" ]]; then
  echo "[cuquantum.sh] No usable cuQuantum binary found: ${CUQ_BINARY}" >&2
  echo "[cuquantum.sh] Build it with bash cuquantum_compile.sh or set CUQ_BINARY." >&2
  exit 1
fi

run_case() {
  local circuit="$1"
  local qubits="$2"
  local cuquantum_output

  cuquantum_output="$(
    cd "${CUQ_DIR}"
    "${CUQ_BINARY}" "${circuit}" "${qubits}" "${CUQ_BATCH_SIZE}" "${CUQ_NUM_BATCH}" 0 "${CUQ_OUTPUT_STATE}"
  )"
  printf '%s\n' "${cuquantum_output}"
  echo
}

run_suite() {
  if (( $# > 0 )); then
    if (( $# % 2 != 0 )); then
      echo "[cuquantum.sh] Usage: bash cuquantum.sh [circuit qubits]..." >&2
      return 1
    fi
    while (( $# > 0 )); do
      run_case "$1" "$2"
      shift 2
    done
    return 0
  fi

  run_case tsp 16
  run_case vqe 12
  run_case vqe 14
  run_case vqe 16
  run_case qv 12
  run_case qv 14
  run_case qaoa 13
  run_case qaoa 15
  run_case qft 14
  run_case qft 16
  run_case qft 18
  run_case portfolio_vqe 16
  run_case portfolio_vqe 17
  run_case portfolio_vqe 18
  run_case graph_state 16
  run_case graph_state 18
  run_case graph_state 20
  run_case qnn 17
  run_case qnn 19
  run_case qnn 21
}

run_suite "$@"
