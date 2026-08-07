"""HallusionBench conversion helpers for QWDC yes/no scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


QUESTION_KEYS = ("question", "query", "prompt", "text")
ANSWER_KEYS = ("gt_answer", "answer", "label", "target", "truth")
IMAGE_KEYS = ("image", "image_path", "img", "img_path", "filename", "file_name")


def read_hallusion_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read HallusionBench JSON/JSONL exports into a flat row list."""

    path = Path(path)
    if path.is_dir():
        rows: list[dict[str, Any]] = []
        for file in sorted(path.rglob("*.json")) + sorted(path.rglob("*.jsonl")):
            rows.extend(read_hallusion_rows(file))
        return rows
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
    return []


def load_hallusion_hf_rows(
    *,
    dataset_path: str = "lmms-lab/HallusionBench",
    split: str = "image",
    cache_dir: str | None = None,
    streaming: bool = False,
    local_files_only: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load HallusionBench rows from Hugging Face datasets."""

    try:
        from datasets import DownloadConfig, load_dataset
    except ImportError as exc:
        raise ImportError("HallusionBench HF loading requires `datasets`.") from exc

    kwargs: dict[str, Any] = {"split": split, "streaming": bool(streaming)}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if local_files_only:
        kwargs["download_config"] = DownloadConfig(local_files_only=True)
    dataset = load_dataset(dataset_path, **kwargs)
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(dataset):
        rows.append(dict(row))
        if limit is not None and index + 1 >= int(limit):
            break
    return rows


def convert_hallusion_to_probes(
    rows: Iterable[dict[str, Any]],
    *,
    image_root: str | Path | None = None,
    image_output_dir: str | Path | None = None,
    probe_name: str = "orig",
    dataset_name: str = "HallusionBench",
    limit: int | None = None,
    include_no_visual: bool = False,
) -> list[dict[str, Any]]:
    """Convert HallusionBench rows into QWDC yes/no probes."""

    probes: list[dict[str, Any]] = []
    image_output = Path(image_output_dir) if image_output_dir else None
    for index, row in enumerate(rows):
        if not include_no_visual and _is_no_visual_row(row):
            continue
        question = _first(row, QUESTION_KEYS)
        answer = _normalize_answer(_first(row, ANSWER_KEYS))
        image = _resolve_or_save_image(
            row,
            index=index,
            image_root=image_root,
            image_output_dir=image_output,
            filename_hint=_filename_hint(row, index),
        )
        if question is None or answer is None or image is None:
            continue
        category = str(row.get("category", "") or "").strip()
        subcategory = str(row.get("subcategory", "") or "").strip()
        relation = "/".join(part for part in (category, subcategory) if part) or "hallusion"
        sample_id = _sample_id(row, index)
        probe = {
            "sample_id": sample_id,
            "dataset": dataset_name,
            "source_dataset": dataset_name,
            "probe": probe_name,
            "image": image,
            "question": str(question).replace("<image>", "").strip(),
            "target_answer": answer,
            "binary_polarity": answer == "yes",
            "relation": relation,
            "base_relation": relation,
            "hallusion_category": category,
            "hallusion_subcategory": subcategory,
            "hallusion_visual_input": str(row.get("visual_input", "") or ""),
            "hallusion_set_id": str(row.get("set_id", "") or ""),
            "hallusion_figure_id": str(row.get("figure_id", "") or ""),
            "hallusion_question_id": str(row.get("question_id", "") or ""),
        }
        if row.get("gt_answer_details") not in (None, ""):
            probe["answer_details"] = str(row["gt_answer_details"])
        if row.get("sample_note") not in (None, ""):
            probe["sample_note"] = str(row["sample_note"])
        probes.append(probe)
        if limit is not None and len(probes) >= int(limit):
            break
    return probes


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


def _is_no_visual_row(row: dict[str, Any]) -> bool:
    visual_input = str(row.get("visual_input", "") or "").strip().lower()
    figure_id = str(row.get("figure_id", "") or "").strip()
    return visual_input in {"0", "false", "no", "none", "text"} or figure_id == "0"


def _resolve_or_save_image(
    row: dict[str, Any],
    *,
    index: int,
    image_root: str | Path | None,
    image_output_dir: Path | None,
    filename_hint: str,
) -> str | None:
    value = _first(row, IMAGE_KEYS)
    if _looks_like_pil_image(value):
        if image_output_dir is None:
            raise ValueError("Rows contain decoded images; pass --image-output-dir to save them.")
        return _save_pil_image(value, image_output_dir / _safe_filename(filename_hint))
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
        return str(root / path.name)
    if image_output_dir and _looks_like_pil_image(row.get("image")):
        return _save_pil_image(row["image"], image_output_dir / _safe_filename(filename_hint))
    return text


def _looks_like_pil_image(value: Any) -> bool:
    return hasattr(value, "save") and hasattr(value, "convert")


def _save_pil_image(image: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.suffix:
        path = path.with_suffix(".jpg")
    if not path.exists():
        image.convert("RGB").save(path)
    return str(path)


def _filename_hint(row: dict[str, Any], index: int) -> str:
    filename = row.get("filename") or row.get("file_name") or row.get("image_path") or row.get("image")
    if isinstance(filename, str) and filename:
        return Path(filename).name
    return f"hallusion_{_sample_id(row, index)}.jpg"


def _sample_id(row: dict[str, Any], index: int) -> str:
    parts = [
        str(row.get("category", "") or "hallusion"),
        str(row.get("subcategory", "") or "sample"),
        str(row.get("set_id", "") or index),
        str(row.get("figure_id", "") or "fig"),
        str(row.get("question_id", "") or "q"),
    ]
    return "hallusion-" + "-".join(_slug(part) for part in parts)


def _safe_filename(value: str) -> str:
    path = Path(str(value)).name
    if not Path(path).suffix:
        path += ".jpg"
    stem = _slug(Path(path).stem) or "image"
    return stem + Path(path).suffix.lower()


def _slug(value: str) -> str:
    text = str(value).strip().replace(" ", "_")
    keep = []
    for char in text:
        keep.append(char if char.isalnum() or char in {"_", "-", "."} else "_")
    return "".join(keep).strip("_") or "x"
