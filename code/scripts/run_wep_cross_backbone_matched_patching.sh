#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${RUN_DIR:-runs/wep_cross_backbone_matched_patching}"
CONDA_ENV="${CONDA_ENV:-llama}"
GPU_ID="${GPU_ID:-0}"
BACKENDS="${BACKENDS:-qwen,llava,internvl}"
DATASETS="${DATASETS:-amber,causal}"
LIMIT="${LIMIT:-100}"
K_VALUES="${K_VALUES:-3}"
RANDOM_REPEATS="${RANDOM_REPEATS:-3}"

LLAVA_PATH="${LLAVA_PATH:-llava-hf/llava-1.5-7b-hf}"
INTERNVL_PATH="${INTERNVL_PATH:-/path/to/InternVL3_5-8B-HF}"
QWEN_PATH="${QWEN_PATH:-/path/to/Qwen3-VL-8B-Instruct}"

mkdir -p "${RUN_DIR}"

score_path() {
  case "$1:$2" in
    qwen:amber) printf '%s' runs/qwdc_faithfulness_amber_qwen_100/qwdc_scores_token_maps.jsonl ;;
    qwen:causal) printf '%s' runs/qwdc_faithfulness_causal_qwen_100/qwdc_scores_token_maps.jsonl ;;
    llava:amber) printf '%s' runs/llava_fullmap_patch/amber_llava_fullmap_100.jsonl ;;
    llava:causal) printf '%s' runs/llava_fullmap_patch/causal_llava_fullmap_100.jsonl ;;
    internvl:amber) printf '%s' runs/internvl_fullmap_patch/amber_internvl_fullmap_100.jsonl ;;
    internvl:causal) printf '%s' runs/internvl_fullmap_patch/causal_internvl_fullmap_100.jsonl ;;
    *) return 2 ;;
  esac
}

layers_for() {
  case "$1" in
    qwen) printf '%s' 24,30,35 ;;
    llava) printf '%s' 21,26,31 ;;
    internvl) printf '%s' 24,30,35 ;;
    *) return 2 ;;
  esac
}

for backend in ${BACKENDS//,/ }; do
  for dataset in ${DATASETS//,/ }; do
    scores="$(score_path "${backend}" "${dataset}")"
    output="${RUN_DIR}/${backend}_${dataset}_matched_value.jsonl"
    audit="${RUN_DIR}/${backend}_${dataset}_matched_value_audit.json"
    model="${LLAVA_PATH}"
    extra=(--dtype float16 --attn-implementation eager)
    if [[ "${backend}" == "qwen" ]]; then
      model="${QWEN_PATH}"
      CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONPATH=code \
        conda run --no-capture-output -n "${CONDA_ENV}" python -u -m recap.qwdc_matched_layer_patching_cli run \
          --scores "${scores}" --output "${output}" --pretrained "${model}" \
          --layers "$(layers_for "${backend}")" --k-values "${K_VALUES}" \
          --random-repeats "${RANDOM_REPEATS}" --limit "${LIMIT}" \
          --rank-mode positive --intervention-mode value --dtype auto --attn-implementation sdpa
      PYTHONPATH=code conda run --no-capture-output -n "${CONDA_ENV}" \
        python -m recap.qwdc_matched_layer_patching_cli audit \
          --records "${output}" --output "${audit}"
      continue
    fi
    if [[ "${backend}" == "internvl" ]]; then
      model="${INTERNVL_PATH}"
      # Existing full-resolution per-layer maps were scored with the original
      # InternVL max-patches=4 protocol; patching must reconstruct that grid.
      extra=(--dtype bfloat16 --min-patches 1 --max-patches 4)
    fi
    CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONPATH=code \
      conda run --no-capture-output -n "${CONDA_ENV}" python -u -m recap.qwdc_cross_backbone_matched_patching_cli run \
        --backend "${backend}" --scores "${scores}" --output "${output}" \
        --pretrained "${model}" --layers "$(layers_for "${backend}")" \
        --k-values "${K_VALUES}" --random-repeats "${RANDOM_REPEATS}" \
        --limit "${LIMIT}" --target-delimiter "" "${extra[@]}"
    PYTHONPATH=code conda run --no-capture-output -n "${CONDA_ENV}" \
      python -m recap.qwdc_cross_backbone_matched_patching_cli audit \
        --records "${output}" --output "${audit}"
  done
done
