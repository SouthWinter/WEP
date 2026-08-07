#!/usr/bin/env bash
set -euo pipefail

: "${QWEN_PATH:?Set QWEN_PATH to the Qwen3-VL checkpoint}"

RUN_DIR="${RUN_DIR:-runs/qwdc_causal_halbench_qwen}"
mkdir -p "${RUN_DIR}"

PROBES="${CAUSAL_HALBENCH_PROBES:-${RUN_DIR}/causal_halbench_probes.jsonl}"
if [[ "${FORCE_CONVERT:-0}" == "1" || ! -s "${PROBES}" ]]; then
  CONVERT_ARGS=(--output "${PROBES}" --probe-name "${PROBE_NAME:-orig}")
  if [[ -n "${CONVERT_LIMIT:-}" ]]; then
    CONVERT_ARGS+=(--limit "${CONVERT_LIMIT}")
  fi
  if [[ -n "${CAUSAL_TAGS:-}" ]]; then
    CONVERT_ARGS+=(--tags "${CAUSAL_TAGS}")
  fi
  if [[ -n "${CAUSAL_TYPES:-}" ]]; then
    CONVERT_ARGS+=(--types "${CAUSAL_TYPES}")
  fi
  if [[ -n "${CAUSAL_HALBENCH_INPUT:-}" ]]; then
    CONVERT_ARGS=(--input "${CAUSAL_HALBENCH_INPUT}" "${CONVERT_ARGS[@]}")
    if [[ -n "${CAUSAL_HALBENCH_IMAGE_ROOT:-}" ]]; then
      CONVERT_ARGS+=(--image-root "${CAUSAL_HALBENCH_IMAGE_ROOT}")
    fi
  else
    CONVERT_ARGS=(--from-hf "${CONVERT_ARGS[@]}")
    CONVERT_ARGS+=(--dataset-path "${CAUSAL_HALBENCH_DATASET_PATH:-MM-Hallu/Causal-HalBench}")
    CONVERT_ARGS+=(--split "${CAUSAL_HALBENCH_SPLIT:-train}")
    CONVERT_ARGS+=(--image-output-dir "${CAUSAL_HALBENCH_IMAGE_OUTPUT_DIR:-${RUN_DIR}/images}")
    if [[ -n "${HF_CACHE_DIR:-}" ]]; then
      CONVERT_ARGS+=(--cache-dir "${HF_CACHE_DIR}")
    fi
    if [[ "${HF_STREAMING:-0}" == "1" ]]; then
      CONVERT_ARGS+=(--streaming)
    fi
    if [[ "${HF_LOCAL_FILES_ONLY:-0}" == "1" ]]; then
      CONVERT_ARGS+=(--local-files-only)
    fi
  fi
  HF_HUB_DISABLE_XET=1 conda run --no-capture-output -n llama python -m recap.causal_halbench_cli "${CONVERT_ARGS[@]}"
fi

if [[ ! -s "${PROBES}" ]]; then
  printf 'Causal-HalBench probes not found at %s.\n' "${PROBES}" >&2
  exit 1
fi

if [[ "${SKIP_IMAGE_CHECK:-0}" != "1" ]]; then
  conda run --no-capture-output -n llama python - "${PROBES}" <<'PY'
import json
import sys
from pathlib import Path

probe_path = Path(sys.argv[1])
missing = []
missing_count = 0
total = 0
with probe_path.open("r", encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        total += 1
        image = json.loads(line).get("image")
        if image and not Path(image).exists():
            missing_count += 1
            if len(missing) < 5:
                missing.append(image)
if missing_count:
    print(f"Causal-HalBench image preflight failed: {missing_count}/{total} probe images are missing.", file=sys.stderr)
    for image in missing:
        print(f"  {image}", file=sys.stderr)
    raise SystemExit(2)
print(f"Causal-HalBench image preflight passed for {total} probes.")
PY
fi

LIMIT_ARGS=()
if [[ -n "${SCORE_LIMIT:-}" ]]; then
  LIMIT_ARGS=(--limit "${SCORE_LIMIT}")
fi

ALL_SCORES="${RUN_DIR}/qwdc_all_layer_scores.jsonl"
FEATURES="${RUN_DIR}/witness_route_features.jsonl"
ROUTER_REPORT="${RUN_DIR}/witness_router_selection.json"
ROUTER_REPORT_DIR="${RUN_DIR}/witness_router_selection"
RESIDUAL_REPORT="${RUN_DIR}/witness_residual.json"
TYPED_REPORT="${RUN_DIR}/typed_slice_router.json"
RISK_PLANE="${RUN_DIR}/risk_plane.json"
RISK_PLANE_DIR="${RUN_DIR}/risk_plane"

TOKEN_MAP_ARGS=()
if [[ "${STORE_TOKEN_MAPS:-0}" == "1" ]]; then
  TOKEN_MAP_ARGS=(--store-token-maps)
fi

if [[ "${SKIP_SCORE:-0}" != "1" || ! -s "${ALL_SCORES}" ]]; then
  CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" TOKENIZERS_PARALLELISM=false USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONPATH=. conda run --no-capture-output -n llama python -u -m recap.qwdc_entity_cli score-qwen \
    --probes "${PROBES}" \
    --output "${ALL_SCORES}" \
    --pretrained "${QWEN_PATH}" \
    --candidates "${CANDIDATES:-yes,no}" \
    --probe-name "${PROBE_NAME:-orig}" \
    --layer-start-fraction 0 \
    --sink-strength "${SINK_STRENGTH:-1.0}" \
    --contradiction-weight "${CONTRADICTION_WEIGHT:-1.0}" \
    --dtype "${DTYPE:-auto}" \
    --attn-implementation "${ATTN_IMPLEMENTATION:-sdpa}" \
    --store-layer-risks \
    ${STORE_CANDIDATE_LAYER_RISKS:+--store-candidate-layer-risks} \
    ${TOKEN_MAP_ARGS[@]+"${TOKEN_MAP_ARGS[@]}"} \
    ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
fi

conda run --no-capture-output -n llama python -m recap.qwdc_witness_route_cli extract \
  --scores "${ALL_SCORES}" \
  --output "${FEATURES}" \
  --contradiction-weight "${CONTRADICTION_WEIGHT:-1.0}"

RUN_DIR="${RUN_DIR}" \
FEATURES="${FEATURES}" \
REPORT="${ROUTER_REPORT}" \
REPORT_DIR="${ROUTER_REPORT_DIR}" \
MIN_ROUTER_GAIN="${MIN_ROUTER_GAIN:-0.02}" \
MIN_BUCKET_TRAIN="${MIN_BUCKET_TRAIN:-80}" \
MIN_BUCKET_GAIN="${MIN_BUCKET_GAIN:-0.0}" \
ROUTER_SPECS="${ROUTER_SPECS:-confidence:5,pred_answer,confidence:5+pred_answer,peak_layer_band:6+peak_sign,confidence:3+peak_layer_band:6+peak_sign}" \
bash scripts/run_qwdc_witness_router_selection.sh

conda run --no-capture-output -n llama python -m recap.qwdc_witness_residual_cli \
  --features "${FEATURES}" \
  --route-report "${ROUTER_REPORT}" \
  --output "${RESIDUAL_REPORT}" \
  --slice-field "${SLICE_FIELD:-group}" \
  --selection-metric "${RESIDUAL_SELECTION_METRIC:-error_average_precision}" \
  --min-beta-gain "${MIN_BETA_GAIN:-0.02}"

conda run --no-capture-output -n llama python -m recap.qwdc_typed_slice_router_cli \
  --features "${FEATURES}" \
  --route-report "${ROUTER_REPORT}" \
  --output "${TYPED_REPORT}" \
  --slice-field "${SLICE_FIELD:-group}" \
  --selection-metric "${TYPED_SELECTION_METRIC:-top_10_precision}" \
  --fallback-method "${TYPED_FALLBACK:-confidence}" \
  --score-calibration "${TYPED_SCORE_CALIBRATION:-slice_z}" \
  --min-witness-gain "${MIN_WITNESS_GAIN:-0.02}"

conda run --no-capture-output -n llama python -m recap.qwdc_risk_plane_cli \
  --features "${FEATURES}" \
  --route-report "${ROUTER_REPORT}" \
  --output "${RISK_PLANE}" \
  --output-dir "${RISK_PLANE_DIR}"

printf 'Causal-HalBench probes: %s\n' "${PROBES}"
printf 'Causal-HalBench all-layer scores: %s\n' "${ALL_SCORES}"
printf 'Causal-HalBench witness features: %s\n' "${FEATURES}"
printf 'Causal-HalBench router report: %s\n' "${ROUTER_REPORT}"
printf 'Causal-HalBench residual report: %s\n' "${RESIDUAL_REPORT}"
printf 'Causal-HalBench typed report: %s\n' "${TYPED_REPORT}"
printf 'Causal-HalBench risk plane: %s\n' "${RISK_PLANE}"
