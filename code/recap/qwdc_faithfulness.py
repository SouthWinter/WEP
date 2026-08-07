"""Offline localization and intervention metrics for QWDC evidence."""

from __future__ import annotations

import math
from typing import Any, Sequence

from PIL import Image

from recap.bbox import get_bbox
from recap.metrics import average_precision, mean


def merged_grid_shape(grid_thw: Sequence[int], visual_token_count: int) -> tuple[int, int, int, int]:
    """Infer Qwen's spatial merge size and merged token grid."""

    if len(grid_thw) != 3:
        raise ValueError("grid_thw must contain [time, height, width]")
    time, height, width = (int(value) for value in grid_thw)
    ratio = time * height * width / max(1, int(visual_token_count))
    merge = int(round(math.sqrt(ratio)))
    if merge <= 0 or merge * merge * visual_token_count != time * height * width:
        raise ValueError(
            f"Cannot infer square spatial merge for grid={list(grid_thw)} and {visual_token_count} visual tokens"
        )
    if height % merge or width % merge:
        raise ValueError(f"Grid {height}x{width} is not divisible by merge size {merge}")
    return time, height // merge, width // merge, merge


def normalized_bbox(
    bbox: Sequence[float],
    *,
    image_path: str = "",
    image_width: int = 0,
    image_height: int = 0,
) -> tuple[float, float, float, float]:
    values = [float(value) for value in bbox[:4]]
    x1, y1, x2, y2 = values
    if max(abs(value) for value in values) > 1.5:
        width, height = int(image_width), int(image_height)
        if width <= 0 or height <= 0:
            if not image_path:
                raise ValueError("Pixel bbox requires image dimensions or an image path")
            with Image.open(image_path) as image:
                width, height = image.size
        x1, x2 = x1 / width, x2 / width
        y1, y2 = y1 / height, y2 / height
    x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    return x1, y1, x2, y2


def bbox_token_targets(
    grid_thw: Sequence[int],
    visual_token_count: int,
    bbox: Sequence[float],
    *,
    image_path: str = "",
    image_width: int = 0,
    image_height: int = 0,
) -> tuple[list[float], list[float]]:
    """Return token-center labels and fractional cell/bbox intersection targets."""

    time, rows, cols, _ = merged_grid_shape(grid_thw, visual_token_count)
    x1, y1, x2, y2 = normalized_bbox(
        bbox,
        image_path=image_path,
        image_width=image_width,
        image_height=image_height,
    )
    center_labels: list[float] = []
    overlap_fractions: list[float] = []
    cell_area = 1.0 / (rows * cols)
    for _frame in range(time):
        for row in range(rows):
            top, bottom = row / rows, (row + 1) / rows
            for col in range(cols):
                left, right = col / cols, (col + 1) / cols
                center_x, center_y = (left + right) / 2.0, (top + bottom) / 2.0
                center_labels.append(float(x1 <= center_x <= x2 and y1 <= center_y <= y2))
                intersection = max(0.0, min(right, x2) - max(left, x1)) * max(
                    0.0, min(bottom, y2) - max(top, y1)
                )
                overlap_fractions.append(intersection / cell_area)
    return center_labels, overlap_fractions




def bbox_visual_slot_groups(
    record: dict[str, Any],
    annotation: dict[str, Any],
    *,
    overlap_threshold: float = 0.25,
) -> dict[str, list[int]]:
    """Split visual-token slots into subject/object union and background pools."""

    if not 0.0 <= overlap_threshold <= 1.0:
        raise ValueError("overlap_threshold must be between zero and one")
    subject_bbox = get_bbox(annotation, "subject")
    object_bbox = get_bbox(annotation, "object")
    if subject_bbox is None or object_bbox is None:
        raise ValueError("Both subject and object bboxes are required")
    evidence_maps = record.get("qwdc_normalized_visual_evidence") or []
    grids = record.get("qwdc_image_grid_thw") or []
    if not evidence_maps or len(grids) != 1:
        raise ValueError("Stored visual evidence and one image grid are required")
    visual_token_count = len(evidence_maps[0])
    dimensions = {
        "image_path": str(record.get("image", annotation.get("image", ""))),
        "image_width": int(annotation.get("width", 0) or 0),
        "image_height": int(annotation.get("height", 0) or 0),
    }
    _, subject_overlap = bbox_token_targets(
        grids[0], visual_token_count, subject_bbox, **dimensions
    )
    _, object_overlap = bbox_token_targets(
        grids[0], visual_token_count, object_bbox, **dimensions
    )
    subject_slots = [
        index for index, value in enumerate(subject_overlap) if value >= overlap_threshold
    ]
    object_slots = [
        index for index, value in enumerate(object_overlap) if value >= overlap_threshold
    ]
    entity = sorted(set(subject_slots) | set(object_slots))
    entity_set = set(entity)
    background = [index for index in range(visual_token_count) if index not in entity_set]
    if not entity or not background:
        raise ValueError("BBox split produced an empty entity or background pool")
    return {
        "subject": subject_slots,
        "object": object_slots,
        "entity": entity,
        "background": background,
    }


def spatial_visual_slot_groups(
    record: dict[str, Any],
    annotation: dict[str, Any],
    *,
    overlap_threshold: float = 0.5,
) -> dict[str, list[int]]:
    """Split tokens into entities, line-proximal context, and far background."""

    groups = bbox_visual_slot_groups(
        record, annotation, overlap_threshold=overlap_threshold
    )
    subject_bbox = get_bbox(annotation, "subject")
    object_bbox = get_bbox(annotation, "object")
    if subject_bbox is None or object_bbox is None:
        raise ValueError("Both subject and object bboxes are required")
    dimensions = {
        "image_path": str(record.get("image", annotation.get("image", ""))),
        "image_width": int(annotation.get("width", 0) or 0),
        "image_height": int(annotation.get("height", 0) or 0),
    }
    sx1, sy1, sx2, sy2 = normalized_bbox(subject_bbox, **dimensions)
    ox1, oy1, ox2, oy2 = normalized_bbox(object_bbox, **dimensions)
    subject_center = ((sx1 + sx2) / 2.0, (sy1 + sy2) / 2.0)
    object_center = ((ox1 + ox2) / 2.0, (oy1 + oy2) / 2.0)

    evidence_maps = record.get("qwdc_normalized_visual_evidence") or []
    visual_token_count = len(evidence_maps[0])
    time, rows, cols, _ = merged_grid_shape(
        record["qwdc_image_grid_thw"][0], visual_token_count
    )
    centers = [
        ((col + 0.5) / cols, (row + 0.5) / rows)
        for _frame in range(time)
        for row in range(rows)
        for col in range(cols)
    ]

    def segment_distance_squared(point: tuple[float, float]) -> float:
        ax, ay = subject_center
        bx, by = object_center
        px, py = point
        vx, vy = bx - ax, by - ay
        denominator = vx * vx + vy * vy
        if denominator <= 1e-12:
            return (px - ax) ** 2 + (py - ay) ** 2
        projection = max(
            0.0,
            min(1.0, ((px - ax) * vx + (py - ay) * vy) / denominator),
        )
        nearest_x = ax + projection * vx
        nearest_y = ay + projection * vy
        return (px - nearest_x) ** 2 + (py - nearest_y) ** 2

    nonentity_by_distance = sorted(
        groups["background"],
        key=lambda slot: (segment_distance_squared(centers[slot]), slot),
    )
    context_size = (len(nonentity_by_distance) + 1) // 2
    context = nonentity_by_distance[:context_size]
    far_background = nonentity_by_distance[context_size:]
    if not context or not far_background:
        raise ValueError("Spatial split produced an empty context or far-background pool")
    return {
        "subject": groups["subject"],
        "object": groups["object"],
        "entity": groups["entity"],
        "context": context,
        "far_background": far_background,
    }



def localization_metrics(
    distribution: Sequence[float],
    center_labels: Sequence[float],
    overlap_fractions: Sequence[float],
) -> dict[str, float]:
    if not distribution or len(distribution) != len(center_labels):
        raise ValueError("Distribution and bbox token targets must have equal non-zero lengths")
    positive = [max(0.0, float(value)) for value in distribution]
    total = sum(positive)
    probabilities = [value / total for value in positive] if total else [0.0] * len(positive)
    maximum = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {
        "pointing": float(center_labels[maximum] > 0.5),
        "bbox_mass": sum(probability * overlap for probability, overlap in zip(probabilities, overlap_fractions)),
        "token_average_precision": average_precision(list(center_labels), probabilities),
    }


def evaluate_bbox_localization(
    score_records: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Join QWDC token maps with subject/object bbox annotations by sample id."""

    annotation_by_id: dict[str, dict[str, Any]] = {}
    for annotation in annotations:
        sample_id = str(annotation.get("sample_id", annotation.get("id", "")))
        if sample_id and (not annotation.get("probe") or annotation.get("probe") == "orig"):
            annotation_by_id.setdefault(sample_id, annotation)

    samples = []
    missing_annotation = missing_bbox = invalid_grid = 0
    for record in score_records:
        sample_id = str(record.get("sample_id", ""))
        annotation = annotation_by_id.get(sample_id)
        if annotation is None:
            missing_annotation += 1
            continue
        subject_bbox = get_bbox(annotation, "subject")
        object_bbox = get_bbox(annotation, "object")
        if subject_bbox is None or object_bbox is None:
            missing_bbox += 1
            continue
        subject_witness = record.get("qwdc_subject_witness")
        object_witness = record.get("qwdc_object_witness")
        grids = record.get("qwdc_image_grid_thw") or []
        if not subject_witness or not object_witness or len(grids) != 1:
            invalid_grid += 1
            continue
        image_path = str(annotation.get("image", record.get("image", "")))
        try:
            subject_targets = bbox_token_targets(
                grids[0], len(subject_witness), subject_bbox, image_path=image_path
            )
            object_targets = bbox_token_targets(grids[0], len(object_witness), object_bbox, image_path=image_path)
        except (ValueError, FileNotFoundError, OSError):
            invalid_grid += 1
            continue
        subject_metrics = localization_metrics(subject_witness, *subject_targets)
        object_metrics = localization_metrics(object_witness, *object_targets)
        samples.append(
            {
                "sample_id": sample_id,
                "subject": subject_metrics,
                "object": object_metrics,
                "joint_pointing": subject_metrics["pointing"] * object_metrics["pointing"],
            }
        )

    def collect(role: str, metric: str) -> list[float]:
        return [float(sample[role][metric]) for sample in samples]

    return {
        "num_score_records": len(score_records),
        "num_evaluated": len(samples),
        "missing_annotation": missing_annotation,
        "missing_bbox": missing_bbox,
        "invalid_or_missing_grid": invalid_grid,
        "subject_pointing_accuracy": mean(collect("subject", "pointing")),
        "object_pointing_accuracy": mean(collect("object", "pointing")),
        "joint_pointing_accuracy": mean([sample["joint_pointing"] for sample in samples]),
        "subject_bbox_mass": mean(collect("subject", "bbox_mass")),
        "object_bbox_mass": mean(collect("object", "bbox_mass")),
        "subject_token_average_precision": mean(collect("subject", "token_average_precision")),
        "object_token_average_precision": mean(collect("object", "token_average_precision")),
        "samples": samples,
    }


def summarize_patching(records: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [record for record in records if record.get("patching")]
    ks = sorted({int(k) for record in usable for k in record["patching"]})
    by_k = []
    for k in ks:
        rows = [record["patching"][str(k)] for record in usable if str(k) in record["patching"]]
        top = [float(row["top_margin_drop"]) for row in rows]
        random = [float(row["random_margin_drop_mean"]) for row in rows]
        by_k.append(
            {
                "k": k,
                "num_samples": len(rows),
                "top_margin_drop": mean(top),
                "random_margin_drop": mean(random),
                "top_minus_random": mean([a - b for a, b in zip(top, random)]),
                "top_beats_random_rate": mean([float(a > b) for a, b in zip(top, random)]),
            }
        )
    return {
        "num_samples": len(usable),
        "by_k": by_k,
        "top_aopc": mean([row["top_margin_drop"] for row in by_k]),
        "random_aopc": mean([row["random_margin_drop"] for row in by_k]),
    }
