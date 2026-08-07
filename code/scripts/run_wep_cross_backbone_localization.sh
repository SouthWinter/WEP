#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${RUN_DIR:-runs/wep_cross_backbone_localization}"
HIDDEN_ROOT="${HIDDEN_ROOT:-runs/wep_matched_budget/hidden_features}"
CONDA_ENV="${CONDA_ENV:-llama}"
GPU_ID="${GPU_ID:-0}"
MODELS="${MODELS:-llava,internvl}"
LIMIT="${LIMIT:-}"
LAYER_START_FRACTION="${LAYER_START_FRACTION:-0.6666666667}"
STORE_HIDDEN="${STORE_HIDDEN:-1}"
COMPACT_OUTPUT="${COMPACT_OUTPUT:-1}"
PROBES="${PROBES:-data/grounded_vsr_random_test.jsonl}"
ANNOTATIONS="${ANNOTATIONS:-data/grounded_vsr_random_test_boxes.jsonl}"

LLAVA_PATH="${LLAVA_PATH:-llava-hf/llava-1.5-7b-hf}"
INTERNVL_PATH="${INTERNVL_PATH:-/path/to/InternVL3_5-8B-HF}"

mkdir -p "${RUN_DIR}" "${HIDDEN_ROOT}"

score_model() {
  local model="$1"
  local scores="${RUN_DIR}/${model}_vsr_witness_maps.jsonl"
  local features="${HIDDEN_ROOT}/${model}_vsr_hidden_features.jsonl"
  local common=(
    --probes "${PROBES}"
    --output "${scores}.tmp"
    --candidates yes,no
    --probe-name orig
    --layer-start-fraction "${LAYER_START_FRACTION}"
    --store-token-maps
    --omit-per-layer-token-maps
    --top-k-tokens 0
  )
  if [[ "${STORE_HIDDEN}" == "1" ]]; then
    common+=(
      --store-hidden-probe
      --hidden-probe-dim-per-layer 16
      --hidden-probe-seed 1729
      --feature-output "${features}.tmp"
    )
  fi
  if [[ -n "${LIMIT}" ]]; then
    common+=(--limit "${LIMIT}")
  fi
  case "${model}" in
    llava)
      CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONPATH=code \
        conda run --no-capture-output -n "${CONDA_ENV}" python -u -m recap.cli score-llava-qwdc \
          "${common[@]}" --pretrained "${LLAVA_PATH}" --dtype float16 \
          --attn-implementation eager --target-delimiter ""
      ;;
    internvl)
      CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONPATH=code \
        conda run --no-capture-output -n "${CONDA_ENV}" python -u -m recap.cli score-internvl-qwdc \
          "${common[@]}" --pretrained "${INTERNVL_PATH}" --dtype bfloat16 \
          --min-patches 1 --max-patches 12 --token-map-bins 32 \
          --target-delimiter ""
      ;;
    *) printf 'Unknown localization model: %s\n' "${model}" >&2; exit 2 ;;
  esac
  mv "${scores}.tmp" "${scores}"
  if [[ "${STORE_HIDDEN}" == "1" ]]; then
    mv "${features}.tmp" "${features}"
    printf '%s\n' "$(wc -l < "${features}")" > "${features}.done"
  fi

  PYTHONPATH=code conda run --no-capture-output -n "${CONDA_ENV}" \
    python -m recap.qwdc_faithfulness_cli localize \
      --scores "${scores}" --annotations "${ANNOTATIONS}" \
      --output "${RUN_DIR}/${model}_localization_metrics.json" \
      --samples-output "${RUN_DIR}/${model}_localization_samples.jsonl"
  PYTHONPATH=code conda run --no-capture-output -n "${CONDA_ENV}" \
    python -m recap.qwdc_localization_audit_cli \
      --scores "${scores}" --annotations "${ANNOTATIONS}" \
      --output "${RUN_DIR}/${model}_localization_audit.json" \
      --samples-output "${RUN_DIR}/${model}_localization_audit_samples.jsonl"
  if [[ "${COMPACT_OUTPUT}" == "1" ]]; then
    PYTHONPATH=code conda run --no-capture-output -n "${CONDA_ENV}" \
      python code/scripts/compact_qwdc_localization.py \
        --input "${scores}" --output "${scores}.compact"
    mv "${scores}.compact" "${scores}"
  fi
}

IFS=',' read -r -a model_list <<< "${MODELS}"
for model in "${model_list[@]}"; do
  score_model "${model}"
done
