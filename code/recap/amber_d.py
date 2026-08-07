"""AMBER-D conversion helpers for QWDC yes/no scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


QUESTION_KEYS = ("question", "query", "prompt", "text")
ANSWER_KEYS = ("answer", "label", "gt_answer", "ground_truth", "target", "truth")
IMAGE_KEYS = ("image", "image_path", "img", "img_path", "file_name", "filename")
CATEGORY_KEYS = ("category", "type", "hallucination_type", "task", "sub_task", "question_type")


def read_amber_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read common AMBER-D JSON/JSONL layouts into a flat row list."""

    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        for key in ("data", "annotations", "questions", "samples", "items", "examples"):
            value = payload.get(key)
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict)]
        return [payload]
    raise ValueError(f"Unsupported AMBER-D payload in {path}")


def convert_amber_d_to_probes(
    rows: list[dict[str, Any]],
    *,
    annotation_rows: list[dict[str, Any]] | None = None,
    image_root: str | Path | None = None,
    probe_name: str = "orig",
    dataset_name: str = "AMBER-D",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Convert AMBER-D style rows into RECAP/QWDC yes-no probes."""

    annotations_by_id = _index_annotations_by_id(annotation_rows or [])
    probes = []
    for index, source_row in enumerate(rows):
        row = _merge_annotation(source_row, annotations_by_id)
        question = _first(row, QUESTION_KEYS)
        answer = _normalize_answer(_first(row, ANSWER_KEYS))
        image = _resolve_image(_first(row, IMAGE_KEYS), image_root=image_root)
        if question is None or answer is None or image is None:
            continue
        category = str(_first(row, CATEGORY_KEYS) or "").strip()
        sample_id = str(row.get("sample_id", row.get("id", row.get("question_id", f"amber-d-{index}"))))
        probe = {
            "sample_id": sample_id,
            "dataset": dataset_name,
            "source_dataset": dataset_name,
            "probe": probe_name,
            "image": image,
            "question": str(question).replace("<image>", "").strip(),
            "target_answer": answer,
            "binary_polarity": answer == "yes",
            "relation": category,
            "base_relation": category,
            "amber_category": category,
            "amber_id": sample_id,
        }
        for source_key, target_key in (
            ("subject", "subject"),
            ("object", "object"),
            ("obj", "object"),
            ("caption", "source_caption"),
            ("source_caption", "source_caption"),
        ):
            if source_key in row and row[source_key] not in (None, ""):
                probe[target_key] = row[source_key]
        probes.append(probe)
        if limit is not None and len(probes) >= int(limit):
            break
    return probes



def _index_annotations_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_id = row.get("id", row.get("sample_id", row.get("question_id")))
        if row_id is not None:
            by_id[str(row_id)] = row
    return by_id


def _merge_annotation(row: dict[str, Any], annotations_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    row_id = row.get("id", row.get("sample_id", row.get("question_id")))
    annotation = annotations_by_id.get(str(row_id)) if row_id is not None else None
    if not annotation:
        return row
    merged = dict(annotation)
    merged.update(row)
    if _first(merged, ANSWER_KEYS) is None:
        annotation_answer = _first(annotation, ANSWER_KEYS)
        if annotation_answer is not None:
            merged["answer"] = annotation_answer
    return merged
def _first(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


def _normalize_answer(value: Any) -> str | None:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)) and value in (0, 1):
        return "yes" if int(value) == 1 else "no"
    text = str(value).strip().lower() if value is not None else ""
    mapping = {
        "yes": "yes",
        "y": "yes",
        "true": "yes",
        "correct": "yes",
        "1": "yes",
        "no": "no",
        "n": "no",
        "false": "no",
        "incorrect": "no",
        "0": "no",
    }
    return mapping.get(text)


def _resolve_image(value: Any, *, image_root: str | Path | None) -> str | None:
    if value is None:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return str(path)
    if image_root:
        return str(Path(image_root) / path)
    return str(path)
