"""Offline layer-sign calibration for stored QWDC-Entity maps."""

from __future__ import annotations

from typing import Any

from recap.qwdc import calibrated_logits, normalized_nonnegative


PROJECT_DROP_FIELDS = {
    "qwdc_visual_token_indices",
    "qwdc_sink_prior",
    "qwdc_spatial_reliability",
    "qwdc_normalized_visual_evidence",
    "qwdc_original_normalized_visual_evidence",
    "qwdc_top_visual_tokens",
}

APPLY_INPUT_FIELDS = {
    "qwdc_subject_witness",
    "qwdc_object_witness",
    "qwdc_per_layer_normalized_visual_evidence",
    "qwdc_layer_gates",
}


def drop_redundant_qwdc_maps(record: dict[str, Any], *, keep_apply_inputs: bool = False) -> dict[str, Any]:
    """Remove large token-level diagnostics that are not needed by risk metrics."""

    fields = set(PROJECT_DROP_FIELDS)
    if not keep_apply_inputs:
        fields.update(APPLY_INPUT_FIELDS)
    for key in fields:
        record.pop(key, None)
    return record


def project_record_layers(record: dict[str, Any], layers: list[int]) -> dict[str, Any]:
    """Keep only selected per-layer evidence maps for later layer-sign apply."""

    if not layers:
        raise ValueError("At least one layer must be selected")
    layer_indices = [int(layer) for layer in record.get("qwdc_layer_indices", [])]
    per_layer = record.get("qwdc_per_layer_normalized_visual_evidence")
    gates = record.get("qwdc_layer_gates")
    if per_layer is None or gates is None or not layer_indices:
        raise ValueError("Record must include qwdc_layer_indices, qwdc_layer_gates, and qwdc_per_layer_normalized_visual_evidence")
    positions = []
    for layer in layers:
        if int(layer) not in layer_indices:
            raise ValueError(f"Layer {layer} is not present in record {record.get('sample_id', '<unknown>')}")
        positions.append(layer_indices.index(int(layer)))

    projected = dict(record)
    projected["qwdc_layer_indices"] = [layer_indices[position] for position in positions]
    projected["qwdc_per_layer_normalized_visual_evidence"] = [per_layer[position] for position in positions]
    projected["qwdc_layer_gates"] = [
        [candidate_gates[position] for position in positions]
        for candidate_gates in gates
    ]
    return drop_redundant_qwdc_maps(projected, keep_apply_inputs=True)

def parse_layer_signs(text: str) -> dict[int, float]:
    """Parse ``"12:-1,18:-1,24:+1"`` into a layer-sign mapping."""

    signs: dict[int, float] = {}
    text = str(text or "").strip()
    if not text:
        return signs
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Layer sign item must look like LAYER:SIGN, got {item!r}")
        layer_text, sign_text = item.split(":", 1)
        layer = int(layer_text.strip())
        sign = float(sign_text.strip().replace("+", ""))
        if sign not in (-1.0, 0.0, 1.0):
            raise ValueError(f"Layer sign for layer {layer} must be -1, 0, or +1")
        signs[layer] = sign
    return signs


def derive_layer_signs_from_audit(
    audit: dict[str, Any],
    *,
    metric: str = "signed_support_minus_contradiction_gap",
    ci_key: str = "signed_support_minus_contradiction_gap_ci95",
    significant_only: bool = True,
    default_sign: float = 1.0,
    k_values: set[int] | None = None,
) -> dict[str, Any]:
    """Infer per-layer evidence signs from matched-layer patching audit rows.

    Positive patching gaps mean that the stored positive evidence behaves like
    supporting evidence at that layer. Negative gaps mean the evidence direction
    is reversed, so downstream aggregation should flip that layer.
    """

    if default_sign not in (-1.0, 0.0, 1.0):
        raise ValueError("default_sign must be -1, 0, or +1")

    rows_by_layer: dict[int, list[dict[str, Any]]] = {}
    for row in audit.get("by_layer", []):
        if k_values is not None and int(row.get("k", -1)) not in k_values:
            continue
        if metric not in row:
            continue
        rows_by_layer.setdefault(int(row["layer"]), []).append(row)

    layer_signs: dict[str, float] = {}
    details: list[dict[str, Any]] = []
    for layer in sorted(rows_by_layer):
        rows = rows_by_layer[layer]
        selected = []
        positive_sig = 0
        negative_sig = 0
        for row in rows:
            value = float(row[metric])
            ci = row.get(ci_key)
            significant = False
            if isinstance(ci, list) and len(ci) == 2:
                low, high = float(ci[0]), float(ci[1])
                significant = high < 0.0 or low > 0.0
                if low > 0.0:
                    positive_sig += 1
                if high < 0.0:
                    negative_sig += 1
            if not significant_only or significant:
                selected.append(value)

        score = sum(selected) / len(selected) if selected else 0.0
        sign = default_sign if not selected else (1.0 if score >= 0.0 else -1.0)
        layer_signs[str(layer)] = sign
        details.append(
            {
                "layer": layer,
                "sign": sign,
                "score": score,
                "num_rows": len(rows),
                "num_selected_rows": len(selected),
                "positive_significant_rows": positive_sig,
                "negative_significant_rows": negative_sig,
            }
        )

    return {
        "metric": metric,
        "ci_key": ci_key,
        "significant_only": bool(significant_only),
        "default_sign": float(default_sign),
        "layer_signs": layer_signs,
        "by_layer": details,
    }


def apply_layer_sign_calibration(
    records: list[dict[str, Any]],
    *,
    layer_signs: dict[int, float],
    default_sign: float = 1.0,
    alpha: float = 0.0,
    contradiction_weight: float = 1.0,
    drop_token_maps: bool = False,
) -> list[dict[str, Any]]:
    """Recompute QWDC groundedness from stored per-layer maps and signs."""

    import torch

    if default_sign not in (-1.0, 0.0, 1.0):
        raise ValueError("default_sign must be -1, 0, or +1")

    calibrated: list[dict[str, Any]] = []
    for record in records:
        if "qwdc_per_layer_normalized_visual_evidence" not in record:
            raise ValueError("Records must include qwdc_per_layer_normalized_visual_evidence")
        if "qwdc_layer_gates" not in record or "qwdc_layer_indices" not in record:
            raise ValueError("Records must include qwdc_layer_gates and qwdc_layer_indices")

        per_layer = torch.tensor(record["qwdc_per_layer_normalized_visual_evidence"], dtype=torch.float32)
        gates = torch.tensor(record["qwdc_layer_gates"], dtype=torch.float32)
        layer_indices = [int(layer) for layer in record["qwdc_layer_indices"]]
        if per_layer.ndim != 3:
            raise ValueError("qwdc_per_layer_normalized_visual_evidence must have shape [layers,candidates,visuals]")
        if tuple(gates.shape) != (per_layer.shape[1], per_layer.shape[0]):
            raise ValueError("qwdc_layer_gates must have shape [candidates,layers]")
        if len(layer_indices) != per_layer.shape[0]:
            raise ValueError("qwdc_layer_indices length must match per-layer maps")

        signs = torch.tensor(
            [float(layer_signs.get(layer, default_sign)) for layer in layer_indices],
            dtype=torch.float32,
        )
        visual_evidence = torch.einsum("cl,l,lcv->cv", gates, signs, per_layer)
        visual_evidence = visual_evidence / visual_evidence.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)

        coverage = torch.tensor(record["qwdc_coverage"], dtype=torch.float32)
        subject = torch.tensor(record["qwdc_subject_witness"], dtype=torch.float32)
        obj = torch.tensor(record["qwdc_object_witness"], dtype=torch.float32)
        entity = _score_signed_entity_evidence(
            visual_evidence,
            coverage,
            subject,
            obj,
            contradiction_weight=contradiction_weight,
        )

        logits = torch.tensor(record["candidate_logits"], dtype=torch.float32)
        adjusted = calibrated_logits(logits, entity["groundedness"], alpha=alpha)
        raw_index = int(logits.argmax().item())
        adjusted_index = int(adjusted.argmax().item())
        labels = [str(value) for value in record.get("candidate_labels", [])]
        target = str(record.get("target_answer", "")).lower()

        updated = dict(record)
        updated.setdefault("qwdc_original_groundedness", record.get("qwdc_groundedness"))
        updated.setdefault("qwdc_original_logits", record.get("qwdc_logits"))
        updated.setdefault("qwdc_original_normalized_visual_evidence", record.get("qwdc_normalized_visual_evidence"))
        updated.update(
            {
                "qwdc_alpha": float(alpha),
                "qwdc_layer_sign_default": float(default_sign),
                "qwdc_layer_signs": {str(layer): float(layer_signs.get(layer, default_sign)) for layer in layer_indices},
                "qwdc_groundedness": entity["groundedness"].tolist(),
                "qwdc_support": entity["support"].tolist(),
                "qwdc_contradiction": entity["contradiction"].tolist(),
                "qwdc_subject_overlap": entity["subject_overlap"].tolist(),
                "qwdc_object_overlap": entity["object_overlap"].tolist(),
                "qwdc_subject_negative_overlap": entity["subject_negative_overlap"].tolist(),
                "qwdc_object_negative_overlap": entity["object_negative_overlap"].tolist(),
                "qwdc_normalized_visual_evidence": visual_evidence.tolist(),
                "qwdc_pred_groundedness": float(entity["groundedness"][raw_index]),
                "qwdc_logits": adjusted.tolist(),
                "qwdc_pred_answer": labels[adjusted_index] if labels else "",
                "qwdc_correct": bool(labels and labels[adjusted_index].lower() == target),
            }
        )
        if drop_token_maps:
            drop_redundant_qwdc_maps(updated, keep_apply_inputs=False)
        calibrated.append(updated)
    return calibrated


def sweep_layer_sign_configs(
    records: list[dict[str, Any]],
    *,
    layers: list[int] | None = None,
    manual_signs: dict[int, float] | None = None,
    alphas: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate common layer subsets/signs against QWDC summary metrics."""

    from recap.qwdc_analysis import summarize_qwdc

    if not records:
        return []
    if layers is None:
        layers = [int(layer) for layer in records[0].get("qwdc_layer_indices", [])]
    alphas = alphas or [0.0]

    configs: list[tuple[str, dict[int, float] | None, float]] = [("original", None, 1.0)]
    if manual_signs:
        configs.append(("manual", dict(manual_signs), 1.0))
        configs.append(("manual_only", dict(manual_signs), 0.0))
    configs.append(("all_positive", {layer: 1.0 for layer in layers}, 0.0))
    for layer in layers:
        configs.append((f"layer{layer}_positive", {layer: 1.0}, 0.0))
        configs.append((f"layer{layer}_negative", {layer: -1.0}, 0.0))

    rows = []
    for name, signs, default_sign in configs:
        selected = (
            records
            if signs is None
            else apply_layer_sign_calibration(
                records,
                layer_signs=signs,
                default_sign=default_sign,
            )
        )
        report = summarize_qwdc(selected, alphas=alphas)
        calibration = report.get("calibration", [])
        rows.append(
            {
                "name": name,
                "signs": None if signs is None else {str(layer): sign for layer, sign in sorted(signs.items())},
                "default_sign": None if signs is None else default_sign,
                "num_samples": report.get("num_samples", 0),
                "raw_accuracy": report.get("raw_accuracy", 0.0),
                "confidence_error_auroc": report.get("confidence_error_auroc", 0.0),
                "qwdc_error_auroc": report.get("qwdc_error_auroc", 0.0),
                "qwdc_error_average_precision": report.get("qwdc_error_average_precision", 0.0),
                "mean_witness_alignment_gap": report.get("mean_witness_alignment_gap", 0.0),
                "best_calibrated_accuracy": max((row["accuracy"] for row in calibration), default=0.0),
            }
        )
    return sorted(rows, key=lambda row: row["qwdc_error_auroc"], reverse=True)


def split_select_layer_sign_configs(
    records: list[dict[str, Any]],
    *,
    folds: int = 5,
    seed: int = 0,
    layers: list[int] | None = None,
    manual_signs: dict[int, float] | None = None,
    alphas: list[float] | None = None,
    selection_metric: str = "qwdc_error_auroc",
) -> dict[str, Any]:
    """Select a layer-sign config on train folds and evaluate it held out."""

    import hashlib

    from recap.metrics import mean
    from recap.qwdc_analysis import summarize_qwdc

    if folds < 2:
        raise ValueError("folds must be at least 2")
    if not records:
        return {"num_samples": 0, "folds": [], "mean": {}}

    indexed = list(enumerate(records))

    def bucket(index: int, record: dict[str, Any]) -> int:
        key = str(record.get("sample_id", index))
        digest = hashlib.md5(f"{seed}:{key}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % folds

    def evaluate_config(config: dict[str, Any], subset: list[dict[str, Any]]) -> dict[str, Any]:
        raw_signs = config.get("signs")
        if raw_signs is None:
            selected = subset
        else:
            selected = apply_layer_sign_calibration(
                subset,
                layer_signs={int(layer): float(sign) for layer, sign in raw_signs.items()},
                default_sign=float(config.get("default_sign", 0.0)),
            )
        return summarize_qwdc(selected, alphas=alphas or [0.0])

    fold_rows = []
    for fold in range(folds):
        train = [record for index, record in indexed if bucket(index, record) != fold]
        test = [record for index, record in indexed if bucket(index, record) == fold]
        train_sweep = sweep_layer_sign_configs(
            train,
            layers=layers,
            manual_signs=manual_signs,
            alphas=alphas,
        )
        if not train_sweep or not test:
            continue
        selected = max(train_sweep, key=lambda row: float(row.get(selection_metric, 0.0)))
        test_report = evaluate_config(selected, test)
        original_report = summarize_qwdc(test, alphas=alphas or [0.0])
        fold_rows.append(
            {
                "fold": fold,
                "num_train": len(train),
                "num_test": len(test),
                "selected_name": selected["name"],
                "selected_signs": selected.get("signs"),
                "selected_default_sign": selected.get("default_sign"),
                "selected_train_metric": float(selected.get(selection_metric, 0.0)),
                "test_qwdc_error_auroc": test_report.get("qwdc_error_auroc", 0.0),
                "test_qwdc_error_average_precision": test_report.get("qwdc_error_average_precision", 0.0),
                "test_best_calibrated_accuracy": max(
                    (row["accuracy"] for row in test_report.get("calibration", [])),
                    default=0.0,
                ),
                "original_test_qwdc_error_auroc": original_report.get("qwdc_error_auroc", 0.0),
                "original_test_qwdc_error_average_precision": original_report.get("qwdc_error_average_precision", 0.0),
                "original_test_best_calibrated_accuracy": max(
                    (row["accuracy"] for row in original_report.get("calibration", [])),
                    default=0.0,
                ),
            }
        )

    return {
        "num_samples": len(records),
        "fold_count": folds,
        "selection_metric": selection_metric,
        "folds": fold_rows,
        "mean": {
            "test_qwdc_error_auroc": mean([row["test_qwdc_error_auroc"] for row in fold_rows]),
            "test_qwdc_error_average_precision": mean(
                [row["test_qwdc_error_average_precision"] for row in fold_rows]
            ),
            "test_best_calibrated_accuracy": mean([row["test_best_calibrated_accuracy"] for row in fold_rows]),
            "original_test_qwdc_error_auroc": mean(
                [row["original_test_qwdc_error_auroc"] for row in fold_rows]
            ),
            "original_test_qwdc_error_average_precision": mean(
                [row["original_test_qwdc_error_average_precision"] for row in fold_rows]
            ),
            "original_test_best_calibrated_accuracy": mean(
                [row["original_test_best_calibrated_accuracy"] for row in fold_rows]
            ),
        },
    }
def _score_signed_entity_evidence(
    visual_evidence,
    coverage,
    subject_witness,
    object_witness,
    *,
    contradiction_weight: float = 1.0,
    eps: float = 1e-8,
):
    """Entity grounding for maps that are already sink/reliability corrected."""

    import torch

    positive = normalized_nonnegative(visual_evidence.float().clamp_min(0.0), dim=-1, eps=eps)
    negative = normalized_nonnegative((-visual_evidence.float()).clamp_min(0.0), dim=-1, eps=eps)
    subject = normalized_nonnegative(subject_witness.float(), dim=0, eps=eps)
    obj = normalized_nonnegative(object_witness.float(), dim=0, eps=eps)

    subject_overlap = torch.minimum(positive, subject[None, :]).sum(dim=-1)
    object_overlap = torch.minimum(positive, obj[None, :]).sum(dim=-1)
    subject_negative = torch.minimum(negative, subject[None, :]).sum(dim=-1)
    object_negative = torch.minimum(negative, obj[None, :]).sum(dim=-1)
    joint_support = torch.minimum(subject_overlap, object_overlap)
    joint_contradiction = torch.maximum(subject_negative, object_negative)
    coverage = coverage.float()
    return {
        "groundedness": coverage * (joint_support - float(contradiction_weight) * joint_contradiction),
        "support": coverage * joint_support,
        "contradiction": coverage * joint_contradiction,
        "subject_overlap": subject_overlap,
        "object_overlap": object_overlap,
        "subject_negative_overlap": subject_negative,
        "object_negative_overlap": object_negative,
    }
