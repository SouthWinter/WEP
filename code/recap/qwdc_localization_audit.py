"""Reproducible baseline and correctness analysis for QWDC localization."""

from __future__ import annotations

from typing import Any

from recap.bbox import get_bbox
from recap.metrics import mean, roc_auc
from recap.qwdc_faithfulness import bbox_token_targets, localization_metrics


def audit_localization(
    scores: list[dict[str, Any]], annotations: list[dict[str, Any]]
) -> dict[str, Any]:
    annotation_by_id = {
        str(row.get("sample_id", row.get("id", ""))): row
        for row in annotations
        if row.get("sample_id", row.get("id", ""))
    }
    samples = []
    for record in scores:
        annotation = annotation_by_id.get(str(record.get("sample_id", "")))
        if annotation is None or not record.get("qwdc_subject_witness"):
            continue
        subject_bbox = get_bbox(annotation, "subject")
        object_bbox = get_bbox(annotation, "object")
        if subject_bbox is None or object_bbox is None:
            continue
        grid = record["qwdc_image_grid_thw"][0]
        subject_witness = record["qwdc_subject_witness"]
        object_witness = record["qwdc_object_witness"]
        count = len(subject_witness)
        image_path = str(record.get("image", ""))
        subject_targets = bbox_token_targets(grid, count, subject_bbox, image_path=image_path)
        object_targets = bbox_token_targets(grid, count, object_bbox, image_path=image_path)
        subject = localization_metrics(subject_witness, *subject_targets)
        obj = localization_metrics(object_witness, *object_targets)
        uniform = [1.0 / count] * count
        subject_uniform = localization_metrics(uniform, *subject_targets)
        object_uniform = localization_metrics(uniform, *object_targets)
        sink = record.get("qwdc_sink_prior") or uniform
        subject_sink = localization_metrics(sink, *subject_targets)
        object_sink = localization_metrics(sink, *object_targets)
        samples.append(
            {
                "sample_id": record["sample_id"],
                "error": 0.0 if record.get("correct", False) else 1.0,
                "subject_mass": subject["bbox_mass"],
                "object_mass": obj["bbox_mass"],
                "joint_mass": min(subject["bbox_mass"], obj["bbox_mass"]),
                "joint_pointing": subject["pointing"] * obj["pointing"],
                "subject_uniform_mass": subject_uniform["bbox_mass"],
                "object_uniform_mass": object_uniform["bbox_mass"],
                "subject_sink_mass": subject_sink["bbox_mass"],
                "object_sink_mass": object_sink["bbox_mass"],
                "subject_random_pointing": mean(subject_targets[0]),
                "object_random_pointing": mean(object_targets[0]),
            }
        )

    errors = [sample["error"] for sample in samples]

    def values(key: str) -> list[float]:
        return [float(sample[key]) for sample in samples]

    def grouped(key: str, error: bool) -> float:
        return mean([sample[key] for sample in samples if bool(sample["error"]) == error])

    joint_mass = values("joint_mass")
    joint_pointing = values("joint_pointing")
    return {
        "num_evaluated": len(samples),
        "subject_bbox_mass": mean(values("subject_mass")),
        "object_bbox_mass": mean(values("object_mass")),
        "subject_uniform_bbox_mass": mean(values("subject_uniform_mass")),
        "object_uniform_bbox_mass": mean(values("object_uniform_mass")),
        "subject_sink_bbox_mass": mean(values("subject_sink_mass")),
        "object_sink_bbox_mass": mean(values("object_sink_mass")),
        "subject_mass_lift_over_uniform": mean(values("subject_mass")) - mean(values("subject_uniform_mass")),
        "object_mass_lift_over_uniform": mean(values("object_mass")) - mean(values("object_uniform_mass")),
        "expected_random_subject_pointing": mean(values("subject_random_pointing")),
        "expected_random_object_pointing": mean(values("object_random_pointing")),
        "joint_mass_correct": grouped("joint_mass", False),
        "joint_mass_error": grouped("joint_mass", True),
        "joint_pointing_correct": grouped("joint_pointing", False),
        "joint_pointing_error": grouped("joint_pointing", True),
        "joint_mass_error_auroc": roc_auc(errors, [-value for value in joint_mass]),
        "joint_pointing_error_auroc": roc_auc(errors, [-value for value in joint_pointing]),
        "samples": samples,
    }
