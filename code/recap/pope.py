"""POPE conversion helpers for QWDC yes/no scoring."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable


QUESTION_KEYS = ("question", "text", "query", "prompt")
ANSWER_KEYS = ("answer", "label", "gt_answer", "target", "target_answer", "truth")
IMAGE_KEYS = ("image", "image_path", "img", "img_path", "file_name", "filename")
OBJECT_KEYS = ("object", "object_name", "obj", "category", "class")


def read_pope_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read POPE JSON/JSONL files from a file or directory."""

    path = Path(path)
    files = _input_files(path)
    rows: list[dict[str, Any]] = []
    for file in files:
        split = _infer_split(file)
        for row in _read_file(file):
            if isinstance(row, dict):
                item = dict(row)
                item.setdefault("pope_split", split)
                item.setdefault("pope_source_file", str(file))
                rows.append(item)
    return rows


def convert_pope_to_probes(
    rows: Iterable[dict[str, Any]],
    *,
    image_root: str | Path | None = None,
    probe_name: str = "orig",
    dataset_name: str = "POPE",
    limit: int | None = None,
    limit_per_split: int | None = None,
) -> list[dict[str, Any]]:
    """Convert POPE rows into QWDC yes/no probes."""

    probes = []
    split_counts: dict[str, int] = {}
    for index, row in enumerate(rows):
        question = _first(row, QUESTION_KEYS)
        answer = _normalize_answer(_first(row, ANSWER_KEYS))
        image = _resolve_image(_first(row, IMAGE_KEYS), image_root=image_root)
        if question is None or answer is None or image is None:
            continue
        split = str(row.get("pope_split") or row.get("split") or row.get("type") or "").strip()
        if limit_per_split is not None:
            split_key = split or "pope"
            if split_counts.get(split_key, 0) >= int(limit_per_split):
                continue
        sample_id = str(row.get("sample_id", row.get("question_id", row.get("id", f"pope-{index}"))))
        obj = _first(row, OBJECT_KEYS) or _extract_object_from_question(str(question))
        probe = {
            "sample_id": sample_id,
            "dataset": dataset_name,
            "source_dataset": dataset_name,
            "probe": probe_name,
            "image": image,
            "question": str(question).replace("<image>", "").strip(),
            "target_answer": answer,
            "binary_polarity": answer == "yes",
            "relation": split or "pope",
            "base_relation": split or "pope",
            "pope_split": split,
            "pope_id": sample_id,
        }
        if obj:
            probe["object"] = str(obj)
            probe["subject"] = str(obj)
        probes.append(probe)
        if limit_per_split is not None:
            split_counts[split or "pope"] = split_counts.get(split or "pope", 0) + 1
        if limit is not None and len(probes) >= int(limit):
            break
    return probes


def _input_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.exists():
        raise FileNotFoundError(path)
    files = []
    for pattern in ("*.jsonl", "*.json", "*.txt"):
        files.extend(path.rglob(pattern))
    return sorted(files)


def _read_file(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() in {".jsonl", ".txt"}:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "annotations", "questions", "samples", "items", "examples"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return [payload]
    return []


def _infer_split(path: Path) -> str:
    name = path.stem.lower()
    for split in ("adversarial", "popular", "random"):
        if split in name:
            return split
    parent = path.parent.name.lower()
    for split in ("adversarial", "popular", "random"):
        if split in parent:
            return split
    return ""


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
        "1": "yes",
        "no": "no",
        "n": "no",
        "false": "no",
        "0": "no",
    }
    return mapping.get(text)


def _resolve_image(value: Any, *, image_root: str | Path | None) -> str | None:
    if value is None:
        return None
    text = str(value)
    path = Path(text)
    if path.is_absolute():
        return str(path)
    if image_root:
        root = Path(image_root)
        direct = root / path
        if direct.exists():
            return str(direct)
        filename = path.name
        if filename:
            return str(root / filename)
        return str(direct)
    return text


def _extract_object_from_question(question: str) -> str | None:
    text = question.strip().rstrip("?")
    patterns = [
        r"(?i)^is there (?:a |an |any |the )?(?P<object>.+?) in (?:the|this) image$",
        r"(?i)^are there (?:any |the )?(?P<object>.+?) in (?:the|this) image$",
    ]
    for pattern in patterns:
        match = re.match(pattern, text)
        if match:
            return match.group("object").strip()
    return None
