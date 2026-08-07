#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-llama}"
GPU_ID="${GPU_ID:-0}"
RUN_DIR="${RUN_DIR:-runs/wep_vocab_baselines}"
QWEN_PATH="${QWEN_PATH:-/path/to/Qwen3-VL-8B-Instruct}"
LLAVA_PATH="${LLAVA_PATH:-llava-hf/llava-1.5-7b-hf}"
INTERNVL_PATH="${INTERNVL_PATH:-/path/to/InternVL3_5-8B-HF}"
LIMIT="${LIMIT:-}"

mkdir -p "${RUN_DIR}"

declare -A PROBES=(
  [amber]="runs/qwdc_amber_d_qwen/amber_d_probes.jsonl"
  [causal]="data/causal_halbench/causal_halbench_probes.jsonl"
  [vsr]="runs/published_baselines_matrix/vsr_probes.jsonl"
  [hallusion]="data/hallusion_bench/hallusion_probes.jsonl"
)

run_one() {
  local backend="$1"
  local dataset="$2"
  local pretrained="$3"
  shift 3
  local probes="${PROBES[$dataset]}"
  local output="${RUN_DIR}/${backend}_${dataset}.jsonl"
  local expected
  expected="$(awk '$0 ~ /\"probe\": \"orig\"/ {n++} END {print n+0}' "${probes}")"
  if [[ -z "${LIMIT}" && -s "${output}" && "$(wc -l < "${output}")" -eq "${expected}" ]]; then
    printf '[vocab-baseline] Reusing %s\n' "${output}"
    return
  fi
  local cmd=(
    python -u -m recap.qwdc_vocab_baselines_cli
      --backend "${backend}"
      --probes "${probes}"
      --output "${output}"
      --pretrained "${pretrained}"
      --probe-name orig
      --resume
      "$@"
  )
  if [[ -n "${LIMIT}" ]]; then
    cmd+=(--limit "${LIMIT}")
  fi
  CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false USE_TF=0 \
    TRANSFORMERS_NO_TF=1 PYTHONPATH=. \
    conda run --no-capture-output -n "${CONDA_ENV}" "${cmd[@]}"
}

for dataset in amber causal vsr hallusion; do
  run_one qwen "${dataset}" "${QWEN_PATH}" --dtype auto --attn-implementation sdpa \
    --batch-size "${QWEN_BATCH_SIZE:-8}"
done
for dataset in amber causal vsr hallusion; do
  run_one llava "${dataset}" "${LLAVA_PATH}" --dtype float16 --attn-implementation eager \
    --target-delimiter "" --batch-size "${LLAVA_BATCH_SIZE:-8}"
done
for dataset in amber causal vsr hallusion; do
  run_one internvl "${dataset}" "${INTERNVL_PATH}" --dtype bfloat16 \
    --min-patches 1 --max-patches 12 --batch-size "${INTERNVL_BATCH_SIZE:-2}"
done

if [[ -z "${LIMIT}" && "${BUILD_PAPER_ASSETS:-0}" == "1" ]]; then
  conda run --no-capture-output -n "${CONDA_ENV}" \
    python -u scripts/build_wep_vocab_baseline_assets.py
fi
