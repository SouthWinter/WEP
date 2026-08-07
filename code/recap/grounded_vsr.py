"""Prepare Grounded-VSR bbox annotations for QWDC localization audits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from recap.io import jsonable


def prepare_grounded_vsr_annotations(
    *,
    config: str = "random",
    split: str = "test",
    dataset_path: str = "tomhodemon/grounded-visual-spatial-reasoning",
    metadata_file: str | None = None,
    cache_dir: str | None = None,
    local_files_only: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Convert Grounded-VSR ``ref_exp.bboxes`` from xywh to xyxy."""

    if config not in {"random", "zeroshot"}:
        raise ValueError("config must be 'random' or 'zeroshot'")
    if metadata_file:
        from recap.vsr import _read_table

        rows = _read_table(metadata_file, split=split)
    else:
        try:
            from datasets import DownloadConfig, load_dataset
        except ImportError as exc:
            raise ImportError("Grounded-VSR preparation requires `datasets` or --metadata-file") from exc
        kwargs: dict[str, Any] = {}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        if local_files_only:
            kwargs["download_config"] = DownloadConfig(local_files_only=True)
        dataset = load_dataset(dataset_path, config, split=split, **kwargs)
        if limit is not None:
            dataset = dataset.select(range(min(limit, len(dataset))))
        rows = [dict(row) for row in dataset]
    if limit is not None:
        rows = rows[:limit]

    annotations = []
    malformed = 0
    for index, row in enumerate(rows):
        ref_exp = row.get("ref_exp") or {}
        labels = list(ref_exp.get("labels") or [])
        boxes = list(ref_exp.get("bboxes") or [])
        if len(labels) < 2 or len(boxes) < 2:
            malformed += 1
            continue
        subject_box = _xywh_to_xyxy(boxes[0])
        object_box = _xywh_to_xyxy(boxes[1])
        image_name = str(row.get("image_file", row.get("image", "")))
        annotations.append(
            jsonable(
                {
                    "id": f"vsr-cambridgeltl-vsr-{config}-{split}-{index}",
                    "sample_id": f"vsr-cambridgeltl-vsr-{config}-{split}-{index}",
                    "dataset": "Grounded-VSR",
                    "source_dataset": dataset_path,
                    "config": config,
                    "split": split,
                    "image_id": image_name,
                    "image_url": str(row.get("image_link", "")),
                    "width": int(row.get("width", 0) or 0),
                    "height": int(row.get("height", 0) or 0),
                    "caption": str(row.get("caption", "")),
                    "relation": str(row.get("relation", "")),
                    "subject": str(labels[0]),
                    "object": str(labels[1]),
                    "subject_bbox": subject_box,
                    "object_bbox": object_box,
                    "bbox_format": "xyxy_pixels",
                    "bbox_source": "Grounded-VSR",
                }
            )
        )
    print(
        f"Grounded-VSR {config}/{split}: prepared {len(annotations)} bbox rows"
        + (f", skipped {malformed} malformed rows" if malformed else "")
    )
    return annotations


def _xywh_to_xyxy(box: Any) -> list[float]:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        raise ValueError(f"Invalid Grounded-VSR bbox: {box!r}")
    x, y, width, height = (float(value) for value in box[:4])
    return [x, y, x + width, y + height]
