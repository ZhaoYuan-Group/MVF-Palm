#!/usr/bin/env bash
set -euo pipefail

MODULE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PU_DIR="$(cd -- "${MODULE_DIR}/.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${PU_DIR}/.." && pwd)}"
POSITIVE_PIPELINE_DIR="${PU_DIR}/_vendor/positive_only_pipeline"
POSITIVE_SITES="${POSITIVE_SITES:-${PROJECT_ROOT}/data/posi_site.csv}"
PDB_DIR="${PDB_DIR:-${PROJECT_ROOT}/pdbs}"
DSSP_DIR="${DSSP_DIR:-${PROJECT_ROOT}/dssp}"
RESULT_DIR="${RESULT_DIR:-${PU_DIR}/results/conservative_selector_rsa_v1}"
CACHE_DIR="${CACHE_DIR:-${RESULT_DIR}/cache}"
STRUCTURE_ROOT="${STRUCTURE_ROOT:-${RESULT_DIR}/artifacts/shallow_structure_rsa}"
TEMP_DIR="${TEMP_DIR:-${RESULT_DIR}/artifacts/cctbx_temp}"
CLUSTER_TABLE="${CLUSTER_TABLE:-}"
CCTBX_PYTHON="${CCTBX_PYTHON:-python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_PORT="${MASTER_PORT:-29631}"
if [[ -z "${FEATURE_DIR:-}" ]]; then
  FEATURE_DIR="${STRUCTURE_ROOT}/hbond_data"
  DEFAULT_RUN_STRUCTURE_PREPARE="true"
fi
RUN_STRUCTURE_PREPARE="${RUN_STRUCTURE_PREPARE:-${DEFAULT_RUN_STRUCTURE_PREPARE:-false}}"
REFRESH_CACHE="${REFRESH_CACHE:-false}"
PREPARE_WORKERS="${PREPARE_WORKERS:-8}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
SELECTION_BAGS="${SELECTION_BAGS:-10}"
FINAL_BAGS="${FINAL_BAGS:-20}"
SELECTION_SEEDS="${SELECTION_SEEDS:-1201,1202,1203,1204,1205}"
AUDIT_SEEDS="${AUDIT_SEEDS:-4101,4102,4103,4104,4105}"
AUDIT_MASK_RATES="${AUDIT_MASK_RATES:-0.10,0.20,0.30,0.50}"
QUOTA_COUNTS="${QUOTA_COUNTS:-2000,2500,3000}"
SELECTION_PRIMARY_QUOTA="${SELECTION_PRIMARY_QUOTA:-2000}"
MAX_QUOTA_CONTAMINATION="${MAX_QUOTA_CONTAMINATION:-0.03}"
MAX_QUOTA_WILSON_UPPER="${MAX_QUOTA_WILSON_UPPER:-0.04}"

export PYTHONPATH="${PU_DIR}/_vendor:${MODULE_DIR}"
export OMP_NUM_THREADS
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${OMP_NUM_THREADS}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

for required in "${MODULE_DIR}" "${POSITIVE_PIPELINE_DIR}" "${POSITIVE_SITES}" "${PDB_DIR}" "${DSSP_DIR}"; do
  if [[ ! -e "${required}" ]]; then
    echo "[ERROR] Required input/dependency missing: ${required}" >&2
    exit 2
  fi
done

mkdir -p "${CACHE_DIR}/dataset" "${STRUCTURE_ROOT}/density_data" \
  "${STRUCTURE_ROOT}/rsa_data" "${FEATURE_DIR}" "${TEMP_DIR}" "${RESULT_DIR}"
cd "${MODULE_DIR}"

echo "[INFO] conservative selector: no Full-ESM, no GNN, no KNN"
echo "[INFO] four torchrun ranks distribute five protein-exclusive OOF folds"
echo "[INFO] classical S1/S2 fitting is CPU-bound; GPUs remain available for the later final model"
echo "[INFO] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[INFO] RESULT_DIR=${RESULT_DIR}"
echo "[INFO] S1 primary model-selection quota=${SELECTION_PRIMARY_QUOTA}"
echo "[INFO] FEATURE_DIR=${FEATURE_DIR}"
echo "[INFO] RUN_STRUCTURE_PREPARE=${RUN_STRUCTURE_PREPARE}"

python -m positive_only_pipeline.prepare_data \
  --positive-sites "${POSITIVE_SITES}" \
  --pdb-dir "${PDB_DIR}" \
  --output-dir "${CACHE_DIR}/dataset" \
  --chain-scope all \
  --window-size 31

python -c "import sklearn; from sklearn.model_selection import StratifiedGroupKFold; assert tuple(map(int, sklearn.__version__.split('.')[:2])) >= (1, 1), 'scikit-learn >=1.1 is required'; print('[INFO] scikit-learn', sklearn.__version__)"

if [[ "${RUN_STRUCTURE_PREPARE}" == "true" ]]; then
  if ! command -v "${CCTBX_PYTHON}" >/dev/null 2>&1; then
    echo "[ERROR] CCTBX_PYTHON is not executable: ${CCTBX_PYTHON}" >&2
    exit 2
  fi
  "${CCTBX_PYTHON}" -m positive_only_pipeline.feature_steps ecd \
    --site-csv "${CACHE_DIR}/dataset/all_cys_sites.csv" \
    --pdb-dir "${PDB_DIR}" \
    --output-dir "${STRUCTURE_ROOT}/density_data" \
    --temp-dir "${TEMP_DIR}"
  python -m positive_only_pipeline.feature_steps rsa \
    --site-csv "${CACHE_DIR}/dataset/all_cys_sites.csv" \
    --density-dir "${STRUCTURE_ROOT}/density_data" \
    --dssp-dir "${DSSP_DIR}" \
    --output-dir "${STRUCTURE_ROOT}/rsa_data"
  python -m positive_only_pipeline.feature_steps hbond \
    --site-csv "${CACHE_DIR}/dataset/all_cys_sites.csv" \
    --rsa-dir "${STRUCTURE_ROOT}/rsa_data" \
    --pdb-dir "${PDB_DIR}" \
    --output-dir "${FEATURE_DIR}"
fi

cluster_args=()
if [[ -n "${CLUSTER_TABLE}" ]]; then
  if [[ ! -f "${CLUSTER_TABLE}" ]]; then
    echo "[ERROR] CLUSTER_TABLE does not exist: ${CLUSTER_TABLE}" >&2
    exit 2
  fi
  cluster_args=(--cluster-table "${CLUSTER_TABLE}")
else
  echo "[WARN] CLUSTER_TABLE is unset: split isolation falls back to base accession."
  echo "[WARN] For publication-grade estimates, provide a <=30% identity cluster mapping."
fi

refresh_args=()
if [[ "${REFRESH_CACHE}" == "true" ]]; then
  refresh_args=(--force)
fi
python prepare.py \
  --positive-sites "${POSITIVE_SITES}" \
  --pdb-dir "${PDB_DIR}" \
  --dssp-dir "${DSSP_DIR}" \
  --feature-dir "${FEATURE_DIR}" \
  --output-dir "${CACHE_DIR}" \
  --workers "${PREPARE_WORKERS}" \
  "${cluster_args[@]}" \
  "${refresh_args[@]}"

common_args=(
  --cache-dir "${CACHE_DIR}"
  --output-dir "${RESULT_DIR}"
  --n-splits 5
  --selection-mask-rate 0.30
  --selection-seeds "${SELECTION_SEEDS}"
  --audit-mask-rates "${AUDIT_MASK_RATES}"
  --audit-seeds "${AUDIT_SEEDS}"
  --selection-bags "${SELECTION_BAGS}"
  --final-bags "${FINAL_BAGS}"
  --unlabeled-ratio 1.0
  --alpha 0.05
  --core-alpha 0.025
  --min-frequency 0.80
  --quota-counts "${QUOTA_COUNTS}"
  --selection-primary-quota "${SELECTION_PRIMARY_QUOTA}"
  --max-quota-contamination "${MAX_QUOTA_CONTAMINATION}"
  --max-quota-wilson-upper "${MAX_QUOTA_WILSON_UPPER}"
)

run_stage() {
  local stage="$1"
  local port="$2"
  echo "[STAGE] ${stage}"
  torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}" \
    --master_port="${port}" main.py --stage "${stage}" "${common_args[@]}"
}

run_stage select "${MASTER_PORT}"
run_stage audit "$((MASTER_PORT + 1))"
run_stage real "$((MASTER_PORT + 2))"

echo "[DONE] ${RESULT_DIR}"
echo "[RN-CORE] ${RESULT_DIR}/selected_data/nega_core.csv"
echo "[RN-EXTENDED] ${RESULT_DIR}/selected_data/nega_extended_including_core.csv"
echo "[RANKED-2000] ${RESULT_DIR}/selected_data/nega_ranked_2000.csv"
echo "[RANKED-2500] ${RESULT_DIR}/selected_data/nega_ranked_2500.csv"
echo "[RANKED-3000] ${RESULT_DIR}/selected_data/nega_ranked_3000.csv"
