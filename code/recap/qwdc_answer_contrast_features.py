"""Answer-contrastive witness features derived from compact QWDC risks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from recap.qwdc_witness_route import _config_sort_key


def extract_answer_contrast_rows(
    input_path: str | Path,
    output_path: str | Path,
    *,
    include_original_risks: bool = False,
) -> dict[str, Any]:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    count = 0
    configs: set[str] = set()
    with Path(input_path).open("r", encoding="utf-8") as source, tmp.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            row = answer_contrast_row(json.loads(line), include_original_risks=include_original_risks)
            configs.update(row.get("layer_risks", {}))
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    tmp.replace(output)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "num_samples": count,
        "num_configs": len(configs),
        "configs": sorted(configs, key=_answer_contrast_sort_key),
        "include_original_risks": bool(include_original_risks),
    }


def answer_contrast_row(row: dict[str, Any], *, include_original_risks: bool = False) -> dict[str, Any]:
    pred = str(row.get("pred_answer", "")).lower()
    risks = {str(key): float(value) for key, value in row.get("layer_risks", {}).items()}
    contrast_risks: dict[str, float] = {}
    yes_support_values = []
    for name, pred_risk in risks.items():
        yes_support = _yes_support_from_pred_risk(pred, pred_risk)
        yes_support_values.append(yes_support)
        if include_original_risks:
            contrast_risks[f"orig::{name}"] = float(pred_risk)
        contrast_risks[f"dual::{name}"] = _dual_error_risk(pred, yes_support)
        contrast_risks[f"omission::{name}"] = yes_support if pred == "no" else 0.0
        contrast_risks[f"fabrication::{name}"] = -yes_support if pred == "yes" else 0.0
    original_yes_support = _yes_support_from_pred_risk(pred, risks.get("original", 0.0))
    max_yes_support = max(yes_support_values) if yes_support_values else 0.0
    min_yes_support = min(yes_support_values) if yes_support_values else 0.0
    out = {
        "sample_id": str(row.get("sample_id", "")),
        "group": str(row.get("group", "")),
        "correct": bool(row.get("correct", False)),
        "error": float(row.get("error", 0.0)),
        "confidence_risk": float(row.get("confidence_risk", 0.0)),
        "confidence_margin": float(row.get("confidence_margin", -float(row.get("confidence_risk", 0.0)))),
        "pred_answer": pred,
        "target_answer": str(row.get("target_answer", "")).lower(),
        "answer_contrast_original_yes_support": float(original_yes_support),
        "answer_contrast_max_yes_support": float(max_yes_support),
        "answer_contrast_min_yes_support": float(min_yes_support),
        "answer_contrast_pred_alignment": float(original_yes_support if pred == "yes" else -original_yes_support),
        "layer_risks": contrast_risks,
    }
    return out


def _yes_support_from_pred_risk(pred_answer: str, pred_risk: float) -> float:
    if pred_answer == "yes":
        return -float(pred_risk)
    if pred_answer == "no":
        return float(pred_risk)
    return 0.0


def _dual_error_risk(pred_answer: str, yes_support: float) -> float:
    if pred_answer == "yes":
        return -float(yes_support)
    if pred_answer == "no":
        return float(yes_support)
    return 0.0


def _answer_contrast_sort_key(name: str) -> tuple[str, tuple[int, int, str]]:
    if "::" not in name:
        return ("", _config_sort_key(name))
    prefix, rest = name.split("::", 1)
    return (prefix, _config_sort_key(rest))
