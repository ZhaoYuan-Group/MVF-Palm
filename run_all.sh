#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRIPT_DIR}}"
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export PYTHONUNBUFFERED=1
PYTHON_BIN="${PYTHON_BIN:-python}"
RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/results}"
CACHE_DIR="${CACHE_DIR:-${SCRIPT_DIR}/cache}"
USE_AMP="${USE_AMP:-0}"
if [[ "${USE_AMP}" != 0 && "${USE_AMP}" != 1 ]]; then
  echo "[ERROR] USE_AMP must be 0 (baseline default) or 1." >&2
  exit 1
fi
cd "${PROJECT_ROOT}"
ARGS=(--project-root "${PROJECT_ROOT}" --results-dir "${RESULTS_DIR}" --cache-dir "${CACHE_DIR}")
if [[ "${USE_AMP}" == 1 ]]; then
  ARGS+=(--use-amp)
fi
if [[ -n "${ESM_CACHE_DIR:-}" ]]; then
  ARGS+=(--esm-cache-dir "${ESM_CACHE_DIR}")
fi

echo "[REVISED] Project: ${PROJECT_ROOT}"
echo "[REVISED] GPU: ${CUDA_VISIBLE_DEVICES}"
echo "[REVISED] Python: $(command -v "${PYTHON_BIN}")"
echo "[REVISED] Positives: ${PROJECT_ROOT}/data/posi_frg.csv"
echo "[REVISED] Negatives: ${PROJECT_ROOT}/data/nega_frg.csv"
echo "[REVISED] Results: ${RESULTS_DIR}"
echo "[REVISED] Batch=32; AMP=${USE_AMP}; original models, augmentations and trainers"

"${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/smoke_models.py"
for mode in prepare sequence structure multiview summarize; do
  echo "[REVISED] Stage: ${mode}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/main.py" --mode "${mode}" "${ARGS[@]}"
done
echo "[DONE] Comparison: ${RESULTS_DIR}/comparison.csv"
