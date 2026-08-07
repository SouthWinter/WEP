#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${RUN_DIR:-runs/wep_multimodal_selector_v1}"
CONDA_ENV="${CONDA_ENV:-llama}"
GPU_ID="${GPU_ID:-0}"
QWEN_LLAVA_LIMIT="${QWEN_LLAVA_LIMIT:-2000}"
INTERNVL_LIMIT="${INTERNVL_LIMIT:-300}"

collect() {
  local models="$1"
  local limit="$2"
  RUN_DIR="${RUN_DIR}" CONDA_ENV="${CONDA_ENV}" GPU_ID="${GPU_ID}" \
    MODELS="${models}" LIMIT="${limit}" HIDDEN_ALL_LAYERS=1 \
    HIDDEN_DIM_PER_LAYER=8 RUN_ANALYSIS=0 \
    bash scripts/run_wep_matched_budget_hidden.sh
}

# The subsets, projection seed, folds, architecture, and primary width are fixed.
collect "qwen,llava" "${QWEN_LLAVA_LIMIT}"
collect "internvl" "${INTERNVL_LIMIT}"

PYTHONPATH=. conda run --no-capture-output -n "${CONDA_ENV}" \
  python -u scripts/build_wep_multimodal_selector.py \
    --feature-root "${RUN_DIR}" \
    --dims-per-stream 4,6,8 \
    --primary-dim 6 \
    --seeds 0,1,2,3,4
