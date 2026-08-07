#!/usr/bin/env bash
set -euo pipefail

: "${QWEN_PATH:?Set QWEN_PATH to the Qwen3-VL checkpoint}"
: "${PROBES:?Set PROBES to a RECAP probes.jsonl file}"

OUTPUT="${OUTPUT:-runs/qwdc_entity_qwen/qwdc_scores.jsonl}"
FEATURES="${FEATURES:-runs/qwdc_entity_qwen/witness_route_features.jsonl}"
METRICS="${METRICS:-runs/qwdc_entity_qwen/qwdc_metrics.json}"
mkdir -p "$(dirname "${OUTPUT}")" "$(dirname "${FEATURES}")" "$(dirname "${METRICS}")"

args=(
  python -u -m recap.qwdc_entity_cli score-qwen
  --probes "${PROBES}"
  --output "${OUTPUT}"
  --pretrained "${QWEN_PATH}"
  --candidates "${CANDIDATES:-yes,no}"
  --probe-name "${PROBE_NAME:-orig}"
  --layer-start-fraction "${LAYER_START_FRACTION:-0.6666667}"
  --sink-strength "${SINK_STRENGTH:-1.0}"
  --contradiction-weight "${CONTRADICTION_WEIGHT:-1.0}"
  --dtype "${DTYPE:-auto}"
  --attn-implementation "${ATTN_IMPLEMENTATION:-sdpa}"
  --store-layer-risks
  --feature-output "${FEATURES}"
)
if [[ -n "${LIMIT:-}" ]]; then args+=(--limit "${LIMIT}"); fi
if [[ "${FEATURE_ONLY:-0}" == "1" ]]; then args+=(--feature-only); fi
if [[ "${STORE_TOKEN_MAPS:-0}" == "1" ]]; then args+=(--store-token-maps); fi

CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" TOKENIZERS_PARALLELISM=false "${args[@]}"
if [[ "${FEATURE_ONLY:-0}" != "1" ]]; then
  python -m recap.qwdc_entity_cli summarize --scores "${OUTPUT}" --output "${METRICS}" --alphas "${ALPHAS:-0}"
fi
