#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${RUN_DIR:-runs/wep_matched_budget/hidden_features}"
CONDA_ENV="${CONDA_ENV:-llama}"
GPU_ID="${GPU_ID:-0}"
MODELS="${MODELS:-qwen,llava,internvl}"
DATASETS="${DATASETS:-amber,causal,vsr,hallusion}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
LIMIT="${LIMIT:-}"
SAMPLE_SEED="${SAMPLE_SEED:-1729}"
HIDDEN_LAYER_START_FRACTION="${HIDDEN_LAYER_START_FRACTION:-0.999}"
HIDDEN_DIM_PER_LAYER="${HIDDEN_DIM_PER_LAYER:-16}"
HIDDEN_ALL_LAYERS="${HIDDEN_ALL_LAYERS:-0}"
RUN_ANALYSIS="${RUN_ANALYSIS:-1}"

QWEN_PATH="${QWEN_PATH:-/path/to/Qwen3-VL-8B-Instruct}"
LLAVA_PATH="${LLAVA_PATH:-llava-hf/llava-1.5-7b-hf}"
INTERNVL_PATH="${INTERNVL_PATH:-/path/to/InternVL3_5-8B-HF}"

mkdir -p "${RUN_DIR}"

probe_path() {
  case "$1" in
    amber) printf '%s\n' "runs/qwdc_amber_d_qwen/amber_d_probes.jsonl" ;;
    causal) printf '%s\n' "data/causal_halbench/causal_halbench_probes.jsonl" ;;
    vsr) printf '%s\n' "runs/published_baselines_matrix/vsr_probes.jsonl" ;;
    hallusion) printf '%s\n' "data/hallusion_bench/hallusion_probes.jsonl" ;;
    *) printf 'Unknown dataset: %s\n' "$1" >&2; exit 2 ;;
  esac
}

run_one() {
  local model="$1"
  local dataset="$2"
  local probes
  probes="$(probe_path "${dataset}")"
  if [[ -n "${LIMIT}" ]]; then
    local sampled="${RUN_DIR}/probe_subsets/${dataset}_n${LIMIT}_seed${SAMPLE_SEED}.jsonl"
    if [[ ! -s "${sampled}" ]]; then
      PYTHONPATH=. conda run --no-capture-output -n "${CONDA_ENV}" \
        python scripts/sample_probe_jsonl.py --input "${probes}" --output "${sampled}" \
        --limit "${LIMIT}" --seed "${SAMPLE_SEED}" --probe-name orig
    fi
    probes="${sampled}"
  fi
  local output="${RUN_DIR}/${model}_${dataset}_hidden_features.jsonl"
  local done_file="${output}.done"
  local tmp="${output}.tmp"
  if [[ "${SKIP_EXISTING}" == "1" && -s "${output}" && -f "${done_file}" ]]; then
    printf '[matched-hidden] Reusing %s\n' "${output}"
    return
  fi
  if [[ ! -s "${probes}" ]]; then
    printf 'Missing probes: %s\n' "${probes}" >&2
    exit 2
  fi
  local common=(
    --probes "${probes}"
    --output "${tmp}"
    --candidates yes,no
    --probe-name orig
    --layer-start-fraction "${HIDDEN_LAYER_START_FRACTION}"
    --store-hidden-probe
    --hidden-probe-dim-per-layer "${HIDDEN_DIM_PER_LAYER}"
    --hidden-probe-seed 1729
    --feature-only
    --top-k-tokens 0
  )
  if [[ "${HIDDEN_ALL_LAYERS}" == "1" ]]; then
    common+=(--hidden-probe-all-layers)
  fi
  printf '[matched-hidden] %s/%s -> %s\n' "${model}" "${dataset}" "${output}"
  case "${model}" in
    qwen)
      CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONPATH=. \
        conda run --no-capture-output -n "${CONDA_ENV}" python -u -m recap.qwdc_entity_cli score-qwen \
          "${common[@]}" --pretrained "${QWEN_PATH}" --dtype auto --attn-implementation sdpa
      ;;
    llava)
      CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONPATH=. \
        conda run --no-capture-output -n "${CONDA_ENV}" python -u -m recap.cli score-llava-qwdc \
          "${common[@]}" --pretrained "${LLAVA_PATH}" --dtype float16 --attn-implementation eager --target-delimiter ""
      ;;
    internvl)
      CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONPATH=. \
        conda run --no-capture-output -n "${CONDA_ENV}" python -u -m recap.cli score-internvl-qwdc \
          "${common[@]}" --pretrained "${INTERNVL_PATH}" --dtype bfloat16 --min-patches 1 --max-patches 12 \
          --target-delimiter ""
      ;;
    *) printf 'Unknown model: %s\n' "${model}" >&2; exit 2 ;;
  esac
  mv "${tmp}" "${output}"
  wc -l "${output}" > "${done_file}"
}

for model in ${MODELS//,/ }; do
  for dataset in ${DATASETS//,/ }; do
    run_one "${model}" "${dataset}"
  done
done

if [[ "${RUN_ANALYSIS}" == "1" ]]; then
  PYTHONPATH=. conda run --no-capture-output -n "${CONDA_ENV}" \
    python -u scripts/build_wep_matched_budget_baselines.py --hidden-root "${RUN_DIR}"
fi
