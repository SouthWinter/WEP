#!/usr/bin/env bash
set -euo pipefail

: "${QWEN_PATH:?Set QWEN_PATH to the Qwen3-VL checkpoint}"

RUN_DIR="${RUN_DIR:-runs/qwdc_amber_d_qwen}"
mkdir -p "${RUN_DIR}"

PROBES="${AMBER_D_PROBES:-${RUN_DIR}/amber_d_probes.jsonl}"
if [[ -n "${AMBER_D_RAW:-}" ]]; then
  CONVERT_LIMIT_ARGS=()
  if [[ -n "${CONVERT_LIMIT:-}" ]]; then
    CONVERT_LIMIT_ARGS=(--limit "${CONVERT_LIMIT}")
  fi
  ANNOTATION_ARGS=()
  if [[ -n "${AMBER_D_ANNOTATIONS:-}" ]]; then
    ANNOTATION_ARGS=(--annotations "${AMBER_D_ANNOTATIONS}")
  fi
  python -m recap.amber_d_cli \
    --input "${AMBER_D_RAW}" \
    --output "${PROBES}" \
    --image-root "${AMBER_D_IMAGE_ROOT:-}" \
    ${ANNOTATION_ARGS[@]+"${ANNOTATION_ARGS[@]}"} \
    ${CONVERT_LIMIT_ARGS[@]+"${CONVERT_LIMIT_ARGS[@]}"}

fi
if [[ ! -s "${PROBES}" ]]; then
  printf 'AMBER-D probes not found at %s. Set AMBER_D_RAW or AMBER_D_PROBES.\n' "${PROBES}" >&2
  exit 1
fi

if [[ "${SKIP_IMAGE_CHECK:-0}" != "1" ]]; then
  PYTHONPATH=. python - "${PROBES}" <<'PY'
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
    print(f"AMBER-D image preflight failed: {missing_count}/{total} probe images are missing.", file=sys.stderr)
    print("Examples:", file=sys.stderr)
    for image in missing:
        print(f"  {image}", file=sys.stderr)
    print("Set AMBER_D_IMAGE_ROOT to the directory containing AMBER_*.jpg, or place images under data/amber/images.", file=sys.stderr)
    raise SystemExit(2)
print(f"AMBER-D image preflight passed for {total} probes.")
PY
fi

LIMIT_ARGS=()
if [[ -n "${SCORE_LIMIT:-}" ]]; then
  LIMIT_ARGS=(--limit "${SCORE_LIMIT}")
fi

ALL_SCORES="${RUN_DIR}/qwdc_all_layer_scores.jsonl"
LAYER_SWEEP="${RUN_DIR}/layer_sweep.json"
SPLIT_SELECT="${RUN_DIR}/layer_split_select.json"
PROJECTED_SCORES="${RUN_DIR}/qwdc_projected_layer_scores.jsonl"
TRANSFER_SCORES="${RUN_DIR}/qwdc_transfer_layer_scores.jsonl"
TRANSFER_METRICS="${RUN_DIR}/qwdc_transfer_layer_metrics.json"
FUSION_REPORT="${RUN_DIR}/fusion_report.json"
SELECTIVE_REPORT="${RUN_DIR}/selective_report.json"
REPORT_DIR="${RUN_DIR}/report"
PROJECT_LAYERS="${PROJECT_LAYERS:-24}"
TRANSFER_SIGNS_VALUE="${TRANSFER_SIGNS:-24:-1}"

CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" TOKENIZERS_PARALLELISM=false USE_TF=0 TRANSFORMERS_NO_TF=1 PYTHONPATH=. python -u -m recap.qwdc_entity_cli score-qwen \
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
  --store-token-maps \
  ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}

PYTHONPATH=. python -m recap.qwdc_layer_sign_cli sweep \
  --scores "${ALL_SCORES}" \
  --output "${LAYER_SWEEP}" \
  --alphas "${ALPHAS:-0,0.25,0.5,1,2}"

if [[ "${RUN_SPLIT_SELECT:-0}" == "1" ]]; then
  PYTHONPATH=. python -m recap.qwdc_layer_sign_cli split-select \
    --scores "${ALL_SCORES}" \
    --output "${SPLIT_SELECT}" \
    --alphas "${ALPHAS:-0,0.25,0.5,1,2}" \
    --folds "${FOLDS:-5}" \
    --seed "${SEED:-0}"
fi

PYTHONPATH=. python -m recap.qwdc_layer_sign_cli project \
  --scores "${ALL_SCORES}" \
  --output "${PROJECTED_SCORES}" \
  --layers "${PROJECT_LAYERS}"

PYTHONPATH=. python -m recap.qwdc_layer_sign_cli apply \
  --scores "${PROJECTED_SCORES}" \
  --signs "${TRANSFER_SIGNS_VALUE}" \
  --default-sign 0 \
  --output "${TRANSFER_SCORES}" \
  --summary-output "${TRANSFER_METRICS}" \
  --alphas "${ALPHAS:-0,0.25,0.5,1,2}"

PYTHONPATH=. python -m recap.qwdc_fusion_cli \
  --scores "${TRANSFER_SCORES}" \
  --output "${FUSION_REPORT}" \
  --folds "${FOLDS:-5}" \
  --seed "${SEED:-0}" \
  --bootstrap-repeats "${BOOTSTRAP_REPEATS:-1000}"

PYTHONPATH=. python -m recap.qwdc_selective_cli \
  --scores "${TRANSFER_SCORES}" \
  --output "${SELECTIVE_REPORT}" \
printf 'AMBER-D all-layer scores: %s\n' "${ALL_SCORES}"
printf 'AMBER-D layer sweep: %s\n' "${LAYER_SWEEP}"
printf 'AMBER-D projected layer scores: %s\n' "${PROJECTED_SCORES}"
printf 'AMBER-D transfer-layer scores: %s\n' "${TRANSFER_SCORES}"
printf 'AMBER-D transfer-layer report: %s\n' "${REPORT_DIR}"
PYTHONPATH=. python -m recap.qwdc_report_cli \
  --layer-sweep "${LAYER_SWEEP}" \
  --selective-report "${SELECTIVE_REPORT}" \
  --fusion-report "${FUSION_REPORT}" \
  --output-dir "${REPORT_DIR}"

printf 'AMBER-D all-layer scores: %s\n' "${ALL_SCORES}"
printf 'AMBER-D layer sweep: %s\n' "${LAYER_SWEEP}"
printf 'AMBER-D split select: %s\n' "${SPLIT_SELECT}"
printf 'AMBER-D transfer-layer report: %s\n' "${REPORT_DIR}"
