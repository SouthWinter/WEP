#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-llama}"
GPU_ID="${GPU_ID:-0}"
RUN_DIR="${RUN_DIR:-runs/wep_latency_memory_v1}"
PROBES="${PROBES:-runs/backbone_smoke/amber64_probes.jsonl}"
QWEN_PATH="${QWEN_PATH:-/path/to/Qwen3-VL-8B-Instruct}"
LLAVA_PATH="${LLAVA_PATH:-llava-hf/llava-1.5-7b-hf}"
INTERNVL_PATH="${INTERNVL_PATH:-/path/to/InternVL3_5-8B-HF}"

mkdir -p "${RUN_DIR}"

run_latency() {
  CUDA_VISIBLE_DEVICES="${GPU_ID}" TOKENIZERS_PARALLELISM=false USE_TF=0 \
    TRANSFORMERS_NO_TF=1 PYTHONPATH=. \
    conda run --no-capture-output -n "${CONDA_ENV}" \
    python -u -m recap.qwdc_latency_cli run "$@"
}

run_report() {
  local output="$1"
  shift
  if [[ "${FORCE:-0}" != "1" && -s "${output}" ]]; then
    printf '[latency] Reusing %s\n' "${output}"
    return
  fi
  run_latency --output "${output}" "$@"
}

run_report "${RUN_DIR}/qwen_amber64.json" \
  --model qwen \
  --probes "${PROBES}" \
  --pretrained "${QWEN_PATH}" \
  --dtype auto \
  --attn-implementation sdpa \
  --warmup 4

run_report "${RUN_DIR}/llava_amber64.json" \
  --model llava \
  --probes "${PROBES}" \
  --pretrained "${LLAVA_PATH}" \
  --dtype float16 \
  --attn-implementation eager \
  --warmup 4

run_report "${RUN_DIR}/internvl_amber64_mp4.json" \
  --model internvl \
  --probes "${PROBES}" \
  --pretrained "${INTERNVL_PATH}" \
  --dtype bfloat16 \
  --min-patches 1 \
  --max-patches 4 \
  --warmup 4

run_report "${RUN_DIR}/internvl_amber64_mp12.json" \
  --model internvl \
  --probes "${PROBES}" \
  --pretrained "${INTERNVL_PATH}" \
  --dtype bfloat16 \
  --min-patches 1 \
  --max-patches 12 \
  --warmup 4

conda run --no-capture-output -n "${CONDA_ENV}" \
  python -u -m recap.qwdc_latency_cli summary \
  --report "Qwen-AMBER64=${RUN_DIR}/qwen_amber64.json" \
  --report "LLaVA-AMBER64=${RUN_DIR}/llava_amber64.json" \
  --report "InternVL-AMBER64-mp4=${RUN_DIR}/internvl_amber64_mp4.json" \
  --report "InternVL-AMBER64-mp12=${RUN_DIR}/internvl_amber64_mp12.json" \
  --output "${RUN_DIR}/LATENCY_MEMORY_AMBER64.md"
