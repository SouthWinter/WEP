"""Offline metrics and calibration sweeps for QWDC-Flow records."""

from __future__ import annotations

from typing import Any, Sequence

from recap.metrics import average_precision, mean, roc_auc


def summarize_qwdc(records: list[dict[str, Any]], *, alphas: Sequence[float] = (0.0,)) -> dict[str, Any]:
    usable = [record for record in records if record.get("candidate_logits") and record.get("qwdc_groundedness")]
    if not usable:
        return {"num_samples": 0, "calibration": []}

    raw_errors = [0.0 if bool(record.get("correct", False)) else 1.0 for record in usable]
    confidence_risk = []
    qwdc_risk = []
    witness_gaps = []
    correct_grounding = []
    error_grounding = []
    for record, error in zip(usable, raw_errors):
        logits = [float(value) for value in record["candidate_logits"]]
        ordered = sorted(logits, reverse=True)
        confidence_risk.append(-(ordered[0] - ordered[1]))
        predicted_index = max(range(len(logits)), key=logits.__getitem__)
        grounding = [float(value) for value in record["qwdc_groundedness"]]
        predicted_grounding = grounding[predicted_index]
        qwdc_risk.append(-predicted_grounding)
        (error_grounding if error else correct_grounding).append(predicted_grounding)

        target = str(record.get("target_answer", "")).lower()
        labels = [str(value).lower() for value in record.get("candidate_labels", [])]
        if target in labels:
            target_index = labels.index(target)
            strongest_wrong = max(value for index, value in enumerate(grounding) if index != target_index)
            witness_gaps.append(grounding[target_index] - strongest_wrong)

    calibration = []
    for alpha in alphas:
        correct = 0
        for record in usable:
            logits = [float(value) for value in record["candidate_logits"]]
            grounding = [float(value) for value in record["qwdc_groundedness"]]
            center = sum(grounding) / len(grounding)
            adjusted = [logit + float(alpha) * (score - center) for logit, score in zip(logits, grounding)]
            prediction = record["candidate_labels"][max(range(len(adjusted)), key=adjusted.__getitem__)]
            correct += str(prediction).lower() == str(record.get("target_answer", "")).lower()
        calibration.append({"alpha": float(alpha), "accuracy": correct / len(usable)})

    return {
        "num_samples": len(usable),
        "raw_accuracy": 1.0 - mean(raw_errors),
        "confidence_error_auroc": roc_auc(raw_errors, confidence_risk),
        "qwdc_error_auroc": roc_auc(raw_errors, qwdc_risk),
        "qwdc_error_average_precision": average_precision(raw_errors, qwdc_risk),
        "mean_pred_groundedness_correct": mean(correct_grounding),
        "mean_pred_groundedness_error": mean(error_grounding),
        "mean_witness_alignment_gap": mean(witness_gaps),
        "calibration": calibration,
    }
