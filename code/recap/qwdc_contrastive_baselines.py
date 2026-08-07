"""Contrastive and perturbation baselines for closed-answer VLM hallucination detection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image, ImageFilter, ImageOps
from tqdm import tqdm

from recap.images import encode_image_data_url, load_image, probe_to_visual, validate_probe_images
from recap.metrics import average_precision, roc_auc
from recap.qwdc import candidate_margins
from recap.scoring import score_probe


DEFAULT_VCD_VIEW = "blur"
DEFAULT_HEDGE_VIEWS = ("blur", "gray", "downsample")
DEFAULT_CONTRASTIVE_ALPHAS = (0.5, 1.0, 2.0)
DEFAULT_ICD_TEMPLATE = (
    "{question}\n\n"
    "For this contrastive pass, answer from language priors and common associations "
    "instead of relying on visual evidence in the image."
)


def iter_qwen_contrastive_baselines(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    vcd_view: str = DEFAULT_VCD_VIEW,
    hedge_views: Sequence[str] = DEFAULT_HEDGE_VIEWS,
    include_m3id: bool = True,
    include_icd: bool = True,
    icd_template: str = DEFAULT_ICD_TEMPLATE,
    contrastive_alphas: Sequence[float] = DEFAULT_CONTRASTIVE_ALPHAS,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    attn_implementation: str | None = None,
    min_pixels: int = 50176,
    max_pixels: int = 50176,
    use_fast_processor: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    target_delimiter: str = " ",
    strict_images: bool = True,
):
    import torch

    from recap.qwen_direct_backend import _load_qwen_direct

    selected = _select_probes(probes, probe_name=probe_name)
    _validate_visual_inputs(selected, strict_images=strict_images, label="Qwen contrastive baselines")
    model, processor, tokenizer, process_vision_info, input_device = _load_qwen_direct(
        pretrained=pretrained,
        device=device,
        device_map=device_map,
        dtype=dtype,
        attn_implementation=attn_implementation,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        use_fast_processor=use_fast_processor,
        torch_module=torch,
    )
    candidate_token_ids = _candidate_token_ids(tokenizer, candidates, target_delimiter=target_delimiter)
    for probe in tqdm(selected, desc="Qwen contrastive baselines"):
        base_probe = _loaded_visual_probe(probe, strict_images=strict_images, max_pixels=max_pixels)
        orig_logits = _score_qwen_logits(
            base_probe,
            model=model,
            processor=processor,
            process_vision_info=process_vision_info,
            input_device=input_device,
            candidate_token_ids=candidate_token_ids,
            system_prompt=system_prompt,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            strict_images=strict_images,
            torch_module=torch,
        )
        view_logits = {}
        for view in _unique_views([vcd_view, *hedge_views]):
            view_logits[view] = _score_qwen_logits(
                _view_probe_from_loaded(base_probe, view, strict_images=strict_images),
                model=model,
                processor=processor,
                process_vision_info=process_vision_info,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                system_prompt=system_prompt,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
                torch_module=torch,
            )
        icd_logits = (
            _score_qwen_logits(
                _instruction_disturbed_probe(base_probe, icd_template),
                model=model,
                processor=processor,
                process_vision_info=process_vision_info,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                system_prompt=system_prompt,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
                torch_module=torch,
            )
            if include_icd
            else None
        )
        yield _score_contrastive_probe(
            probe,
            model_name="qwen_contrastive_baselines",
            pretrained=pretrained,
            candidates=list(candidates),
            orig_logits=orig_logits,
            vcd_logits=view_logits[vcd_view],
            hedge_logits=[view_logits[view] for view in hedge_views],
            text_only_logits=(
                _score_qwen_logits(
                    _text_only_probe(base_probe),
                    model=model,
                    processor=processor,
                    process_vision_info=process_vision_info,
                    input_device=input_device,
                    candidate_token_ids=candidate_token_ids,
                    system_prompt=system_prompt,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                    strict_images=False,
                    torch_module=torch,
                )
                if include_m3id
                else None
            ),
            icd_logits=icd_logits,
            vcd_view=vcd_view,
            hedge_views=list(hedge_views),
            icd_template=icd_template if include_icd else "",
            contrastive_alphas=contrastive_alphas,
        )


def iter_llava_contrastive_baselines(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    vcd_view: str = DEFAULT_VCD_VIEW,
    hedge_views: Sequence[str] = DEFAULT_HEDGE_VIEWS,
    include_m3id: bool = True,
    include_icd: bool = True,
    icd_template: str = DEFAULT_ICD_TEMPLATE,
    contrastive_alphas: Sequence[float] = DEFAULT_CONTRASTIVE_ALPHAS,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "float16",
    trust_remote_code: bool = False,
    attn_implementation: str | None = "eager",
    chat_template: str | None = None,
    target_delimiter: str = " ",
    strict_images: bool = True,
):
    import torch

    from recap.llava_direct_backend import _load_llava_direct

    selected = _select_probes(probes, probe_name=probe_name)
    _validate_visual_inputs(selected, strict_images=strict_images, label="LLaVA contrastive baselines")
    model, processor, input_device = _load_llava_direct(
        pretrained=pretrained,
        revision=revision,
        device=device,
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        attn_implementation=attn_implementation,
        torch_module=torch,
    )
    candidate_token_ids = _candidate_token_ids(processor.tokenizer, candidates, target_delimiter=target_delimiter)
    visual_cache: dict[str, Image.Image] = {}
    for probe in tqdm(selected, desc="LLaVA contrastive baselines"):
        base_probe = _loaded_visual_probe(probe, strict_images=strict_images)
        orig_logits = _score_llava_logits(
            base_probe,
            model=model,
            processor=processor,
            input_device=input_device,
            candidate_token_ids=candidate_token_ids,
            pretrained=pretrained,
            chat_template=chat_template,
            strict_images=strict_images,
            visual_cache=visual_cache,
            torch_module=torch,
        )
        view_logits = {}
        for view in _unique_views([vcd_view, *hedge_views]):
            view_logits[view] = _score_llava_logits(
                _view_probe_from_loaded(base_probe, view, strict_images=strict_images),
                model=model,
                processor=processor,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                pretrained=pretrained,
                chat_template=chat_template,
                strict_images=strict_images,
                visual_cache=visual_cache,
                torch_module=torch,
            )
        icd_logits = (
            _score_llava_logits(
                _instruction_disturbed_probe(base_probe, icd_template),
                model=model,
                processor=processor,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                pretrained=pretrained,
                chat_template=chat_template,
                strict_images=strict_images,
                visual_cache=visual_cache,
                torch_module=torch,
            )
            if include_icd
            else None
        )
        yield _score_contrastive_probe(
            probe,
            model_name="llava_contrastive_baselines",
            pretrained=pretrained,
            candidates=list(candidates),
            orig_logits=orig_logits,
            vcd_logits=view_logits[vcd_view],
            hedge_logits=[view_logits[view] for view in hedge_views],
            text_only_logits=(
                _score_llava_logits(
                    _text_only_probe(base_probe),
                    model=model,
                    processor=processor,
                    input_device=input_device,
                    candidate_token_ids=candidate_token_ids,
                    pretrained=pretrained,
                    chat_template=chat_template,
                    strict_images=False,
                    visual_cache=visual_cache,
                    torch_module=torch,
                )
                if include_m3id
                else None
            ),
            icd_logits=icd_logits,
            vcd_view=vcd_view,
            hedge_views=list(hedge_views),
            icd_template=icd_template if include_icd else "",
            contrastive_alphas=contrastive_alphas,
        )


def iter_internvl_contrastive_baselines(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    vcd_view: str = DEFAULT_VCD_VIEW,
    hedge_views: Sequence[str] = DEFAULT_HEDGE_VIEWS,
    include_m3id: bool = True,
    include_icd: bool = True,
    icd_template: str = DEFAULT_ICD_TEMPLATE,
    contrastive_alphas: Sequence[float] = DEFAULT_CONTRASTIVE_ALPHAS,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    low_cpu_mem_usage: bool = False,
    attn_implementation: str | None = None,
    min_patches: int = 1,
    max_patches: int = 12,
    target_delimiter: str = " ",
    strict_images: bool = True,
):
    import torch

    from recap.internvl_direct_backend import _load_internvl_direct

    selected = _select_probes(probes, probe_name=probe_name)
    _validate_visual_inputs(selected, strict_images=strict_images, label="InternVL contrastive baselines")
    model, processor, input_device = _load_internvl_direct(
        pretrained=pretrained,
        revision=revision,
        device=device,
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=low_cpu_mem_usage,
        attn_implementation=attn_implementation,
        torch_module=torch,
    )
    candidate_token_ids = _candidate_token_ids(processor.tokenizer, candidates, target_delimiter=target_delimiter)
    visual_cache: dict[str, Image.Image] = {}
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]] = {}
    for probe in tqdm(selected, desc="InternVL contrastive baselines"):
        base_probe = _loaded_visual_probe(probe, strict_images=strict_images)
        orig_logits = _score_internvl_logits(
            base_probe,
            model=model,
            processor=processor,
            input_device=input_device,
            candidate_token_ids=candidate_token_ids,
            visual_cache=visual_cache,
            pixel_cache=pixel_cache,
            min_patches=min_patches,
            max_patches=max_patches,
            strict_images=strict_images,
            torch_module=torch,
        )
        view_logits = {}
        for view in _unique_views([vcd_view, *hedge_views]):
            view_logits[view] = _score_internvl_logits(
                _view_probe_from_loaded(base_probe, view, strict_images=strict_images),
                model=model,
                processor=processor,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                visual_cache=visual_cache,
                pixel_cache=pixel_cache,
                min_patches=min_patches,
                max_patches=max_patches,
                strict_images=strict_images,
                torch_module=torch,
            )
        icd_logits = (
            _score_internvl_logits(
                _instruction_disturbed_probe(base_probe, icd_template),
                model=model,
                processor=processor,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                visual_cache=visual_cache,
                pixel_cache=pixel_cache,
                min_patches=min_patches,
                max_patches=max_patches,
                strict_images=strict_images,
                torch_module=torch,
            )
            if include_icd
            else None
        )
        yield _score_contrastive_probe(
            probe,
            model_name="internvl_contrastive_baselines",
            pretrained=pretrained,
            candidates=list(candidates),
            orig_logits=orig_logits,
            vcd_logits=view_logits[vcd_view],
            hedge_logits=[view_logits[view] for view in hedge_views],
            text_only_logits=(
                _score_internvl_logits(
                    _text_only_probe(base_probe),
                    model=model,
                    processor=processor,
                    input_device=input_device,
                    candidate_token_ids=candidate_token_ids,
                    visual_cache=visual_cache,
                    pixel_cache=pixel_cache,
                    min_patches=min_patches,
                    max_patches=max_patches,
                    strict_images=False,
                    torch_module=torch,
                )
                if include_m3id
                else None
            ),
            icd_logits=icd_logits,
            vcd_view=vcd_view,
            hedge_views=list(hedge_views),
            icd_template=icd_template if include_icd else "",
            contrastive_alphas=contrastive_alphas,
        )


def summarize_contrastive_baselines(records: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [0.0 if bool(row.get("correct", False)) else 1.0 for row in records]
    risk_names = sorted({key for row in records for key in row.get("baseline_risks", {})})
    methods = []
    for name in risk_names:
        scores = [float(row.get("baseline_risks", {}).get(name, 0.0)) for row in records]
        methods.append(
            {
                "name": name,
                "error_average_precision": average_precision(labels, scores),
                "error_auroc": roc_auc(labels, scores),
                "top_risk": _top_risk(labels, scores),
            }
        )
    confidence = next((row for row in methods if row["name"] == "confidence"), None)
    if confidence:
        for method in methods:
            method["delta_vs_confidence"] = {
                "error_average_precision": method["error_average_precision"] - confidence["error_average_precision"],
                "error_auroc": method["error_auroc"] - confidence["error_auroc"],
            }
    return {
        "num_samples": len(records),
        "error_rate": sum(labels) / len(labels) if labels else 0.0,
        "methods": methods,
    }


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            count += 1
    return count


def write_summary(path: str | Path, report: dict[str, Any]) -> dict[str, str]:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_summary_markdown(report), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(output), "json": str(json_path)}


def derive_contrastive_risks_from_records(
    records: Iterable[dict[str, Any]],
    *,
    contrastive_alphas: Sequence[float] = DEFAULT_CONTRASTIVE_ALPHAS,
) -> Iterable[dict[str, Any]]:
    """Add current VCD/ICD margin risks to saved contrastive-logit records."""

    for record in records:
        out = dict(record)
        logits = dict(record.get("contrastive_logits") or {})
        orig = logits.get("orig") or record.get("candidate_logits")
        if not orig:
            yield out
            continue
        candidates = list(record.get("candidate_labels") or [])
        pred_answer = str(record.get("pred_answer", ""))
        if candidates and pred_answer in candidates:
            pred_index = candidates.index(pred_answer)
        else:
            pred_index = max(range(len(orig)), key=lambda pos: float(orig[pos]))
        risks = dict(record.get("baseline_risks") or {})
        risks.update(
            contrastive_risks(
                orig,
                vcd_logits=logits.get("vcd"),
                hedge_logits=logits.get("hedge"),
                text_only_logits=logits.get("text_only"),
                icd_logits=logits.get("icd"),
                pred_index=pred_index,
                contrastive_alphas=contrastive_alphas,
            )
        )
        out["baseline_risks"] = risks
        yield out


def iter_qwen_icd_margin_records(
    records: list[dict[str, Any]],
    *,
    pretrained: str,
    icd_template: str = DEFAULT_ICD_TEMPLATE,
    contrastive_alphas: Sequence[float] = DEFAULT_CONTRASTIVE_ALPHAS,
    candidates: Sequence[str] | None = None,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    attn_implementation: str | None = None,
    min_pixels: int = 50176,
    max_pixels: int = 50176,
    use_fast_processor: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    target_delimiter: str = " ",
    batch_size: int = 8,
    strict_images: bool = True,
):
    """Score only the ICD disturbed-instruction path and merge it into saved records."""

    import torch

    from recap.qwen_direct_backend import _load_qwen_direct

    _validate_visual_inputs(records, strict_images=strict_images, label="Qwen ICD contrastive baseline")
    model, processor, tokenizer, process_vision_info, input_device = _load_qwen_direct(
        pretrained=pretrained,
        device=device,
        device_map=device_map,
        dtype=dtype,
        attn_implementation=attn_implementation,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        use_fast_processor=use_fast_processor,
        torch_module=torch,
    )
    default_candidates = list(candidates) if candidates is not None else None
    visual_cache: dict[tuple[str, str, int], Image.Image] = {}

    normalized_batch_size = max(1, int(batch_size or 1))
    progress = tqdm(total=len(records), desc=f"Qwen ICD-margin baseline bs={normalized_batch_size}")
    start = 0
    while start < len(records):
        batch_records = records[start : start + normalized_batch_size]
        candidate_labels = default_candidates or list(batch_records[0].get("candidate_labels") or ("yes", "no"))
        if any((default_candidates or list(row.get("candidate_labels") or ("yes", "no"))) != candidate_labels for row in batch_records):
            batch_records = [batch_records[0]]
        candidate_token_ids = _candidate_token_ids(tokenizer, candidate_labels, target_delimiter=target_delimiter)
        try:
            disturbed = [
                _instruction_disturbed_probe(
                    _loaded_visual_probe_cached(
                        record,
                        cache=visual_cache,
                        strict_images=strict_images,
                        max_pixels=max_pixels,
                    ),
                    icd_template,
                )
                for record in batch_records
            ]
            batch_logits = _score_qwen_logits_batch(
                disturbed,
                model=model,
                processor=processor,
                process_vision_info=process_vision_info,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                system_prompt=system_prompt,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
                torch_module=torch,
            )
        except RuntimeError as exc:
            if normalized_batch_size <= 1 or "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            normalized_batch_size = max(1, normalized_batch_size // 2)
            progress.set_description(f"Qwen ICD-margin baseline bs={normalized_batch_size}")
            continue
        for record, icd_logits in zip(batch_records, batch_logits, strict=True):
            out = dict(record)
            out["candidate_labels"] = candidate_labels
            out["icd_template"] = icd_template
            views = dict(out.get("baseline_views") or {})
            views["icd_instruction"] = True
            views["contrastive_alphas"] = [float(value) for value in contrastive_alphas]
            out["baseline_views"] = views
            logits = dict(out.get("contrastive_logits") or {})
            logits["icd"] = [float(value) for value in icd_logits]
            out["contrastive_logits"] = logits
            yield from derive_contrastive_risks_from_records([out], contrastive_alphas=contrastive_alphas)
        start += len(batch_records)
        progress.update(len(batch_records))
    progress.close()


def iter_qwen_fast_contrastive_records(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    vcd_view: str = DEFAULT_VCD_VIEW,
    icd_template: str = DEFAULT_ICD_TEMPLATE,
    contrastive_alphas: Sequence[float] = DEFAULT_CONTRASTIVE_ALPHAS,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    attn_implementation: str | None = None,
    min_pixels: int = 50176,
    max_pixels: int = 50176,
    use_fast_processor: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    target_delimiter: str = " ",
    batch_size: int = 64,
    strict_images: bool = True,
):
    """Batch Qwen orig/VCD/ICD logits for the published baseline table."""

    import torch

    from recap.qwen_direct_backend import _load_qwen_direct

    selected = _select_probes(probes, probe_name=probe_name)
    _validate_visual_inputs(selected, strict_images=strict_images, label="Qwen fast contrastive baselines")
    model, processor, tokenizer, process_vision_info, input_device = _load_qwen_direct(
        pretrained=pretrained,
        device=device,
        device_map=device_map,
        dtype=dtype,
        attn_implementation=attn_implementation,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        use_fast_processor=use_fast_processor,
        torch_module=torch,
    )
    candidate_labels = list(candidates)
    candidate_token_ids = _candidate_token_ids(tokenizer, candidate_labels, target_delimiter=target_delimiter)
    visual_cache: dict[tuple[str, str, int], Image.Image] = {}
    view_cache: dict[tuple[str, str, str, int], Image.Image] = {}
    normalized_batch_size = max(1, int(batch_size or 1))
    progress = tqdm(total=len(selected), desc=f"Qwen fast contrastive bs={normalized_batch_size}")
    start = 0
    while start < len(selected):
        batch = selected[start : start + normalized_batch_size]
        try:
            base = [
                _loaded_visual_probe_cached(
                    probe,
                    cache=visual_cache,
                    strict_images=strict_images,
                    max_pixels=max_pixels,
                )
                for probe in batch
            ]
            vcd = [
                _view_probe_from_loaded_cached(
                    original,
                    source,
                    vcd_view,
                    cache=view_cache,
                    strict_images=strict_images,
                    max_pixels=max_pixels,
                )
                for original, source in zip(base, batch, strict=True)
            ]
            icd = [_instruction_disturbed_probe(probe, icd_template) for probe in base]
            orig_logits = _score_qwen_logits_batch(
                base,
                model=model,
                processor=processor,
                process_vision_info=process_vision_info,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                system_prompt=system_prompt,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
                torch_module=torch,
            )
            vcd_logits = _score_qwen_logits_batch(
                vcd,
                model=model,
                processor=processor,
                process_vision_info=process_vision_info,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                system_prompt=system_prompt,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
                torch_module=torch,
            )
            icd_logits = _score_qwen_logits_batch(
                icd,
                model=model,
                processor=processor,
                process_vision_info=process_vision_info,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                system_prompt=system_prompt,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
                torch_module=torch,
            )
        except RuntimeError as exc:
            if normalized_batch_size <= 1 or "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            normalized_batch_size = max(1, normalized_batch_size // 2)
            progress.set_description(f"Qwen fast contrastive bs={normalized_batch_size}")
            continue
        for probe, orig, distorted, disturbed in zip(batch, orig_logits, vcd_logits, icd_logits, strict=True):
            yield _score_contrastive_probe(
                probe,
                model_name="qwen_fast_contrastive_baselines",
                pretrained=pretrained,
                candidates=candidate_labels,
                orig_logits=orig,
                vcd_logits=distorted,
                hedge_logits=[],
                text_only_logits=None,
                icd_logits=disturbed,
                vcd_view=vcd_view,
                hedge_views=[],
                icd_template=icd_template,
                contrastive_alphas=contrastive_alphas,
            )
        start += len(batch)
        progress.update(len(batch))
    progress.close()


def iter_llava_fast_contrastive_records(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    vcd_view: str = DEFAULT_VCD_VIEW,
    icd_template: str = DEFAULT_ICD_TEMPLATE,
    contrastive_alphas: Sequence[float] = DEFAULT_CONTRASTIVE_ALPHAS,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "float16",
    trust_remote_code: bool = False,
    attn_implementation: str | None = "eager",
    chat_template: str | None = None,
    target_delimiter: str = " ",
    batch_size: int = 16,
    strict_images: bool = True,
):
    """Batch LLaVA orig/VCD/ICD logits for the published baseline table."""

    import torch

    from recap.llava_direct_backend import _load_llava_direct

    selected = _select_probes(probes, probe_name=probe_name)
    _validate_visual_inputs(selected, strict_images=strict_images, label="LLaVA fast contrastive baselines")
    model, processor, input_device = _load_llava_direct(
        pretrained=pretrained,
        revision=revision,
        device=device,
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        attn_implementation=attn_implementation,
        torch_module=torch,
    )
    candidate_labels = list(candidates)
    candidate_token_ids = _candidate_token_ids(processor.tokenizer, candidate_labels, target_delimiter=target_delimiter)
    visual_cache: dict[tuple[str, str, int], Image.Image] = {}
    view_cache: dict[tuple[str, str, str, int], Image.Image] = {}
    pixel_cache: dict[int, Any] = {}
    normalized_batch_size = max(1, int(batch_size or 1))
    progress = tqdm(total=len(selected), desc=f"LLaVA fast contrastive bs={normalized_batch_size}")
    start = 0
    while start < len(selected):
        batch = selected[start : start + normalized_batch_size]
        try:
            base = [
                _loaded_visual_probe_cached(
                    probe,
                    cache=visual_cache,
                    strict_images=strict_images,
                )
                for probe in batch
            ]
            vcd = [
                _view_probe_from_loaded_cached(
                    original,
                    source,
                    vcd_view,
                    cache=view_cache,
                    strict_images=strict_images,
                )
                for original, source in zip(base, batch, strict=True)
            ]
            icd = [_instruction_disturbed_probe(probe, icd_template) for probe in base]
            orig_logits = _score_llava_logits_batch(
                base,
                model=model,
                processor=processor,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                chat_template=chat_template,
                strict_images=strict_images,
                pixel_cache=pixel_cache,
                torch_module=torch,
            )
            vcd_logits = _score_llava_logits_batch(
                vcd,
                model=model,
                processor=processor,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                chat_template=chat_template,
                strict_images=strict_images,
                pixel_cache=pixel_cache,
                torch_module=torch,
            )
            icd_logits = _score_llava_logits_batch(
                icd,
                model=model,
                processor=processor,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                chat_template=chat_template,
                strict_images=strict_images,
                pixel_cache=pixel_cache,
                torch_module=torch,
            )
        except RuntimeError as exc:
            if normalized_batch_size <= 1 or "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            normalized_batch_size = max(1, normalized_batch_size // 2)
            progress.set_description(f"LLaVA fast contrastive bs={normalized_batch_size}")
            continue
        for probe, orig, distorted, disturbed in zip(batch, orig_logits, vcd_logits, icd_logits, strict=True):
            yield _score_contrastive_probe(
                probe,
                model_name="llava_fast_contrastive_baselines",
                pretrained=pretrained,
                candidates=candidate_labels,
                orig_logits=orig,
                vcd_logits=distorted,
                hedge_logits=[],
                text_only_logits=None,
                icd_logits=disturbed,
                vcd_view=vcd_view,
                hedge_views=[],
                icd_template=icd_template,
                contrastive_alphas=contrastive_alphas,
            )
        start += len(batch)
        progress.update(len(batch))
    progress.close()


def iter_internvl_fast_contrastive_records(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    vcd_view: str = DEFAULT_VCD_VIEW,
    icd_template: str = DEFAULT_ICD_TEMPLATE,
    contrastive_alphas: Sequence[float] = DEFAULT_CONTRASTIVE_ALPHAS,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    low_cpu_mem_usage: bool = False,
    attn_implementation: str | None = None,
    min_patches: int = 1,
    max_patches: int = 12,
    target_delimiter: str = " ",
    batch_size: int = 8,
    strict_images: bool = True,
):
    """Batch InternVL orig/VCD/ICD logits for the published baseline table."""

    import torch

    from recap.internvl_direct_backend import _load_internvl_direct

    selected = _select_probes(probes, probe_name=probe_name)
    _validate_visual_inputs(selected, strict_images=strict_images, label="InternVL fast contrastive baselines")
    model, processor, input_device = _load_internvl_direct(
        pretrained=pretrained,
        revision=revision,
        device=device,
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=low_cpu_mem_usage,
        attn_implementation=attn_implementation,
        torch_module=torch,
    )
    candidate_labels = list(candidates)
    candidate_token_ids = _candidate_token_ids(processor.tokenizer, candidate_labels, target_delimiter=target_delimiter)
    visual_cache: dict[tuple[str, str, int], Image.Image] = {}
    view_cache: dict[tuple[str, str, str, int], Image.Image] = {}
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]] = {}
    normalized_batch_size = max(1, int(batch_size or 1))
    progress = tqdm(total=len(selected), desc=f"InternVL fast contrastive bs={normalized_batch_size}")
    start = 0
    while start < len(selected):
        batch = selected[start : start + normalized_batch_size]
        try:
            base = [
                _loaded_visual_probe_cached(
                    probe,
                    cache=visual_cache,
                    strict_images=strict_images,
                )
                for probe in batch
            ]
            vcd = [
                _view_probe_from_loaded_cached(
                    original,
                    source,
                    vcd_view,
                    cache=view_cache,
                    strict_images=strict_images,
                )
                for original, source in zip(base, batch, strict=True)
            ]
            icd = [_instruction_disturbed_probe(probe, icd_template) for probe in base]
            orig_logits = _score_internvl_logits_batch(
                base,
                model=model,
                processor=processor,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                pixel_cache=pixel_cache,
                min_patches=min_patches,
                max_patches=max_patches,
                strict_images=strict_images,
                torch_module=torch,
            )
            vcd_logits = _score_internvl_logits_batch(
                vcd,
                model=model,
                processor=processor,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                pixel_cache=pixel_cache,
                min_patches=min_patches,
                max_patches=max_patches,
                strict_images=strict_images,
                torch_module=torch,
            )
            icd_logits = _score_internvl_logits_batch(
                icd,
                model=model,
                processor=processor,
                input_device=input_device,
                candidate_token_ids=candidate_token_ids,
                pixel_cache=pixel_cache,
                min_patches=min_patches,
                max_patches=max_patches,
                strict_images=strict_images,
                torch_module=torch,
            )
        except RuntimeError as exc:
            if normalized_batch_size <= 1 or "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            normalized_batch_size = max(1, normalized_batch_size // 2)
            progress.set_description(f"InternVL fast contrastive bs={normalized_batch_size}")
            continue
        for probe, orig, distorted, disturbed in zip(batch, orig_logits, vcd_logits, icd_logits, strict=True):
            yield _score_contrastive_probe(
                probe,
                model_name="internvl_fast_contrastive_baselines",
                pretrained=pretrained,
                candidates=candidate_labels,
                orig_logits=orig,
                vcd_logits=distorted,
                hedge_logits=[],
                text_only_logits=None,
                icd_logits=disturbed,
                vcd_view=vcd_view,
                hedge_views=[],
                icd_template=icd_template,
                contrastive_alphas=contrastive_alphas,
            )
        start += len(batch)
        progress.update(len(batch))
    progress.close()


def _score_contrastive_probe(
    probe: dict[str, Any],
    *,
    model_name: str,
    pretrained: str,
    candidates: list[str],
    orig_logits: list[float],
    vcd_logits: list[float],
    hedge_logits: list[list[float]],
    text_only_logits: list[float] | None,
    icd_logits: list[float] | None,
    vcd_view: str,
    hedge_views: list[str],
    icd_template: str,
    contrastive_alphas: Sequence[float],
) -> dict[str, Any]:
    pred_index = max(range(len(orig_logits)), key=orig_logits.__getitem__)
    target = str(probe.get("target_answer", probe.get("answer", ""))).lower()
    if candidates == ["yes", "no"]:
        record = score_probe(probe, yes_loss=-float(orig_logits[0]), no_loss=-float(orig_logits[1]))
    else:
        record = {
            "sample_id": str(probe.get("sample_id", probe.get("id", ""))),
            "probe": probe.get("probe", "orig"),
            "dataset": probe.get("dataset", ""),
            "question": probe.get("question", ""),
            "target_answer": target,
            "pred_answer": candidates[pred_index],
            "correct": candidates[pred_index].lower() == target,
        }
    risks = contrastive_risks(
        orig_logits,
        vcd_logits=vcd_logits,
        hedge_logits=hedge_logits,
        text_only_logits=text_only_logits,
        icd_logits=icd_logits,
        pred_index=pred_index,
        contrastive_alphas=contrastive_alphas,
    )
    record.update(
        {
            "model": model_name,
            "pretrained": pretrained,
            "candidate_labels": candidates,
            "candidate_logits": [float(value) for value in orig_logits],
            "pred_answer": candidates[pred_index],
            "baseline_views": {
                "vcd_view": vcd_view,
                "hedge_views": hedge_views,
                "m3id_text_only": text_only_logits is not None,
                "icd_instruction": bool(icd_logits is not None),
                "contrastive_alphas": [float(value) for value in contrastive_alphas],
            },
            "icd_template": icd_template or None,
            "contrastive_logits": {
                "orig": [float(value) for value in orig_logits],
                "vcd": [float(value) for value in vcd_logits],
                "hedge": [[float(value) for value in row] for row in hedge_logits],
                "text_only": [float(value) for value in text_only_logits] if text_only_logits is not None else None,
                "icd": [float(value) for value in icd_logits] if icd_logits is not None else None,
            },
            "baseline_risks": risks,
        }
    )
    return record


def contrastive_risks(
    orig_logits: Sequence[float],
    *,
    vcd_logits: Sequence[float] | None = None,
    hedge_logits: Sequence[Sequence[float]] | None = None,
    text_only_logits: Sequence[float] | None = None,
    icd_logits: Sequence[float] | None = None,
    pred_index: int | None = None,
    contrastive_alphas: Sequence[float] = DEFAULT_CONTRASTIVE_ALPHAS,
) -> dict[str, float]:
    orig = [float(value) for value in orig_logits]
    pred = int(pred_index if pred_index is not None else max(range(len(orig)), key=orig.__getitem__))
    confidence_margin = _margin_for_index(orig, pred)
    risks = {"confidence": -confidence_margin}
    alphas = _normalized_alphas(contrastive_alphas)

    if vcd_logits is not None:
        vcd = [float(value) for value in vcd_logits]
        distorted_margin = _margin_for_index(vcd, pred)
        pred_logit_drop = orig[pred] - vcd[pred]
        risks["vcd_margin"] = -(confidence_margin - distorted_margin)
        risks["vcd_pred_logit"] = -pred_logit_drop
        _add_contrastive_margin_risks(risks, "vcd_cd_margin", orig, vcd, pred, alphas)

    if icd_logits is not None:
        icd = [float(value) for value in icd_logits]
        disturbed_margin = _margin_for_index(icd, pred)
        risks["icd_margin"] = -(confidence_margin - disturbed_margin)
        _add_contrastive_margin_risks(risks, "icd_cd_margin", orig, icd, pred, alphas)

    if text_only_logits is not None:
        text = [float(value) for value in text_only_logits]
        mi = [value - prior for value, prior in zip(orig, text, strict=True)]
        risks["m3id_mi_margin"] = -_margin_for_index(mi, pred)
        risks["m3id_text_prior"] = _margin_for_index(text, pred)

    hedge = [[float(value) for value in row] for row in (hedge_logits or [])]
    if hedge:
        view_logits = [orig, *hedge]
        margins = [_margin_for_index(row, pred) for row in view_logits]
        probs = [_softmax(row) for row in view_logits]
        votes = [max(range(len(row)), key=row.__getitem__) for row in view_logits]
        mean_probs = [sum(prob[i] for prob in probs) / len(probs) for i in range(len(orig))]
        risks["hedge_entropy"] = _entropy(mean_probs)
        risks["hedge_vote_entropy"] = _vote_entropy(votes, len(orig))
        risks["hedge_margin_std"] = _std(margins)
        risks["hedge_disagreement"] = sum(1 for vote in votes if vote != pred) / len(votes)
        risks["hedge_lite"] = (
            risks["hedge_entropy"]
            + risks["hedge_vote_entropy"]
            + risks["hedge_margin_std"]
            + risks["hedge_disagreement"]
        )
    return {key: float(value) for key, value in risks.items()}


def _add_contrastive_margin_risks(
    risks: dict[str, float],
    base_name: str,
    orig_logits: Sequence[float],
    negative_logits: Sequence[float],
    pred_index: int,
    alphas: Sequence[float],
) -> None:
    for alpha in alphas:
        cd_logits = _contrastive_decode_logits(orig_logits, negative_logits, alpha=alpha)
        name = f"{base_name}_a{_alpha_suffix(alpha)}"
        risks[name] = -_margin_for_index(cd_logits, pred_index)
        if abs(float(alpha) - 1.0) <= 1e-9:
            risks[base_name] = risks[name]


def _contrastive_decode_logits(
    orig_logits: Sequence[float],
    negative_logits: Sequence[float],
    *,
    alpha: float,
) -> list[float]:
    if len(orig_logits) != len(negative_logits):
        raise ValueError("Contrastive decoding logits must have the same candidate count")
    return [(1.0 + float(alpha)) * float(orig) - float(alpha) * float(neg) for orig, neg in zip(orig_logits, negative_logits, strict=True)]


def _normalized_alphas(values: Sequence[float]) -> tuple[float, ...]:
    alphas = tuple(float(value) for value in values)
    return alphas or (1.0,)


def _alpha_suffix(alpha: float) -> str:
    text = f"{float(alpha):g}"
    return text.replace("-", "m").replace(".", "p")


def _score_qwen_logits(
    probe: dict[str, Any],
    *,
    model,
    processor,
    process_vision_info,
    input_device,
    candidate_token_ids: list[int],
    system_prompt: str,
    min_pixels: int,
    max_pixels: int,
    strict_images: bool,
    torch_module,
) -> list[float]:
    from recap.qwen_qwdc_backend import _build_messages

    context = str(probe["question"]).replace("<image>", "").strip()
    messages = _build_messages(
        probe,
        context=context,
        system_prompt=system_prompt,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        strict_images=strict_images,
    )
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=prompt_text, images=image_inputs, videos=video_inputs, return_tensors="pt").to(input_device)
    with torch_module.inference_mode():
        outputs = model(**inputs, use_cache=False)
    return outputs.logits[0, -1, candidate_token_ids].float().detach().cpu().tolist()


def _score_qwen_logits_batch(
    probes: Sequence[dict[str, Any]],
    *,
    model,
    processor,
    process_vision_info,
    input_device,
    candidate_token_ids: list[int],
    system_prompt: str,
    min_pixels: int,
    max_pixels: int,
    strict_images: bool,
    torch_module,
) -> list[list[float]]:
    conversations = []
    prompt_texts = []
    for probe in probes:
        context = str(probe["question"]).replace("<image>", "").strip()
        messages = _build_qwen_messages_direct(
            probe,
            context=context,
            system_prompt=system_prompt,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            strict_images=strict_images,
        )
        conversations.append(messages)
        prompt_texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    image_inputs, video_inputs = process_vision_info(conversations)
    tokenizer = getattr(processor, "tokenizer", None)
    old_padding_side = getattr(tokenizer, "padding_side", None)
    if tokenizer is not None:
        tokenizer.padding_side = "left"
    try:
        inputs = processor(
            text=prompt_texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(input_device)
    finally:
        if tokenizer is not None and old_padding_side is not None:
            tokenizer.padding_side = old_padding_side
    with torch_module.inference_mode():
        outputs = model(**inputs, use_cache=False, logits_to_keep=1)
    selected = outputs.logits[:, -1, candidate_token_ids]
    return selected.float().detach().cpu().tolist()


def _build_qwen_messages_direct(
    probe: dict[str, Any],
    *,
    context: str,
    system_prompt: str,
    min_pixels: int,
    max_pixels: int,
    strict_images: bool,
) -> list[dict[str, Any]]:
    visuals = []
    if probe.get("rice_view") != "text_only" and isinstance(probe.get("image"), Image.Image):
        visuals = [probe["image"]]
    elif probe.get("rice_view") != "text_only":
        loaded = probe_to_visual(probe, strict=strict_images)
        visuals = loaded if isinstance(loaded, list) else [loaded]
    content: list[dict[str, Any]] = []
    for visual in visuals:
        if isinstance(visual, Image.Image):
            content.append(
                {
                    "type": "image",
                    "image": visual,
                    "max_pixels": max_pixels,
                    "min_pixels": min_pixels,
                }
            )
    content.append({"type": "text", "text": context})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def _score_llava_logits(
    probe: dict[str, Any],
    *,
    model,
    processor,
    input_device,
    candidate_token_ids: list[int],
    pretrained: str,
    chat_template: str | None,
    strict_images: bool,
    visual_cache: dict[str, Image.Image],
    torch_module,
) -> list[float]:
    from recap.llava_direct_backend import _format_llava_prompt, _move_inputs, _probe_visuals
    from recap.llava_qwdc_backend import _model_dtype

    context = str(probe["question"]).replace("<image>", "")
    visuals = _probe_visuals(probe, strict=strict_images, cache=visual_cache)
    prompt, _ = _format_llava_prompt(
        processor=processor,
        context=context,
        continuation="",
        num_images=len(visuals),
        chat_template=chat_template,
    )
    if visuals:
        inputs = processor(text=[prompt], images=visuals, return_tensors="pt")
    else:
        inputs = processor(text=[prompt], return_tensors="pt")
    inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch_module)
    with torch_module.inference_mode():
        outputs = model(**inputs, use_cache=False)
    return outputs.logits[0, -1, candidate_token_ids].float().detach().cpu().tolist()


def _score_llava_logits_batch(
    probes: Sequence[dict[str, Any]],
    *,
    model,
    processor,
    input_device,
    candidate_token_ids: list[int],
    chat_template: str | None,
    strict_images: bool,
    pixel_cache: dict[int, Any],
    torch_module,
) -> list[list[float]]:
    from recap.llava_direct_backend import _format_llava_prompt, _llava_model_inputs, _model_dtype, _move_inputs

    visuals_batch = [_probe_visuals_no_copy(probe, strict=strict_images) for probe in probes]
    prompts = []
    for probe, visuals in zip(probes, visuals_batch, strict=True):
        context = str(probe["question"]).replace("<image>", "")
        prompt, _ = _format_llava_prompt(
            processor=processor,
            context=context,
            continuation="",
            num_images=len(visuals),
            chat_template=chat_template,
        )
        prompts.append(prompt)
    inputs = _llava_model_inputs(
        processor,
        prompts,
        [len(visuals) for visuals in visuals_batch],
        visuals_batch,
        pixel_cache=pixel_cache,
        torch_module=torch_module,
    )
    inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch_module)
    with torch_module.inference_mode():
        outputs = model(**inputs, use_cache=False)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        selected = outputs.logits[:, -1, candidate_token_ids]
    else:
        last_indices = attention_mask.long().sum(dim=1) - 1
        selected = outputs.logits[
            torch_module.arange(outputs.logits.shape[0], device=outputs.logits.device),
            last_indices,
            :,
        ][:, candidate_token_ids]
    return selected.float().detach().cpu().tolist()


def _probe_visuals_no_copy(probe: dict[str, Any], *, strict: bool) -> list[Image.Image]:
    if probe.get("rice_view") == "text_only":
        return []
    image = probe.get("image")
    if isinstance(image, Image.Image):
        return [image]
    visuals = probe_to_visual(probe, strict=strict)
    if not isinstance(visuals, list):
        visuals = [visuals]
    return [visual for visual in visuals if isinstance(visual, Image.Image)]


def _score_internvl_logits(
    probe: dict[str, Any],
    *,
    model,
    processor,
    input_device,
    candidate_token_ids: list[int],
    visual_cache: dict[str, Image.Image],
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]],
    min_patches: int,
    max_patches: int,
    strict_images: bool,
    torch_module,
) -> list[float]:
    from recap.internvl_direct_backend import _model_dtype, _move_inputs, _probe_visuals
    from recap.internvl_qwdc_backend import _build_prefill_inputs

    context = str(probe["question"]).replace("<image>", "")
    visuals = _probe_visuals(probe, strict=strict_images, cache=visual_cache)
    user_content: list[dict[str, Any]] = [{"type": "image"} for _ in visuals]
    user_content.append({"type": "text", "text": context})
    messages = [{"role": "user", "content": user_content}]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _build_prefill_inputs(
        processor,
        prompt_text=prompt_text,
        visuals=visuals,
        pixel_cache=pixel_cache,
        min_patches=min_patches,
        max_patches=max_patches,
        torch_module=torch_module,
    )
    inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch_module)
    attention_mask = inputs.get("attention_mask", torch_module.ones_like(inputs["input_ids"]))
    active_length = int(attention_mask[0].sum().item())
    with torch_module.inference_mode():
        outputs = model(**inputs, use_cache=False)
    return outputs.logits[0, active_length - 1, candidate_token_ids].float().detach().cpu().tolist()


def _score_internvl_logits_batch(
    probes: Sequence[dict[str, Any]],
    *,
    model,
    processor,
    input_device,
    candidate_token_ids: list[int],
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]],
    min_patches: int,
    max_patches: int,
    strict_images: bool,
    torch_module,
) -> list[list[float]]:
    from recap.internvl_direct_backend import _internvl_inputs_with_cached_images, _model_dtype, _move_inputs

    prompt_texts = []
    visuals = []
    for probe in probes:
        context = str(probe["question"]).replace("<image>", "")
        if isinstance(probe.get("image"), Image.Image):
            probe_visuals = [probe["image"]]
        else:
            loaded = probe_to_visual(probe, strict=strict_images)
            probe_visuals = loaded if isinstance(loaded, list) else [loaded]
        user_content: list[dict[str, Any]] = [{"type": "image"} for _ in probe_visuals]
        user_content.append({"type": "text", "text": context})
        messages = [{"role": "user", "content": user_content}]
        prompt_texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        if len(probe_visuals) != 1:
            raise ValueError("InternVL fast contrastive currently expects exactly one image per probe")
        visuals.append(probe_visuals[0])
    inputs = _internvl_inputs_with_cached_images(
        processor,
        prompt_texts,
        visuals,
        pixel_cache=pixel_cache,
        min_patches=min_patches,
        max_patches=max_patches,
        torch_module=torch_module,
        padding=True,
    )
    inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch_module)
    with torch_module.inference_mode():
        outputs = model(**inputs, use_cache=False)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        selected = outputs.logits[:, -1, candidate_token_ids]
    else:
        last_indices = attention_mask.long().sum(dim=1) - 1
        selected = outputs.logits[
            torch_module.arange(outputs.logits.shape[0], device=outputs.logits.device),
            last_indices,
            :,
        ][:, candidate_token_ids]
    return selected.float().detach().cpu().tolist()


def _view_probe(probe: dict[str, Any], view: str, *, strict_images: bool) -> dict[str, Any]:
    normalized = str(view).strip().lower()
    if normalized in {"orig", "original"}:
        return dict(probe)
    if normalized in {"text", "text_only", "no_image"}:
        return _text_only_probe(probe)
    image = load_image(probe)
    if image is None:
        if strict_images:
            raise FileNotFoundError(f"Cannot build {view!r} view for sample {probe.get('sample_id')}")
        return _text_only_probe(probe)
    transformed = _transform_image(image.convert("RGB"), normalized)
    out = dict(probe)
    out["image"] = transformed
    out["rice_view"] = "original"
    out["baseline_view"] = normalized
    return out


def _loaded_visual_probe(probe: dict[str, Any], *, strict_images: bool, max_pixels: int | None = None) -> dict[str, Any]:
    if probe.get("rice_view") == "text_only":
        return dict(probe)
    visuals = probe_to_visual(probe, strict=strict_images)
    if not isinstance(visuals, list):
        visuals = [visuals]
    images = [_resize_to_pixel_budget(visual.convert("RGB"), max_pixels=max_pixels) for visual in visuals if isinstance(visual, Image.Image)]
    if len(images) != 1:
        if strict_images:
            raise ValueError(f"Contrastive baselines currently expect one image, got {len(images)} for {probe.get('sample_id')}")
        return _text_only_probe(probe)
    out = dict(probe)
    out["image"] = images[0]
    out["rice_view"] = "original"
    out["baseline_view"] = "original"
    return out


def _loaded_visual_probe_cached(
    probe: dict[str, Any],
    *,
    cache: dict[tuple[str, str, int], Image.Image],
    strict_images: bool,
    max_pixels: int | None = None,
) -> dict[str, Any]:
    image_ref = probe.get("image", probe.get("image_path", ""))
    if not isinstance(image_ref, str) or not image_ref:
        return _loaded_visual_probe(probe, strict_images=strict_images, max_pixels=max_pixels)
    key = (str(image_ref), str(probe.get("image_root", "")), int(max_pixels or 0))
    image = cache.get(key)
    if image is None:
        loaded = _loaded_visual_probe(probe, strict_images=strict_images, max_pixels=max_pixels)
        image = loaded.get("image")
        if isinstance(image, Image.Image):
            cache[key] = image
            return loaded
        return loaded
    out = dict(probe)
    out["image"] = image
    out["rice_view"] = "original"
    out["baseline_view"] = "original"
    return out


def _resize_to_pixel_budget(image: Image.Image, *, max_pixels: int | None) -> Image.Image:
    if not max_pixels or max_pixels <= 0:
        return image
    area = image.width * image.height
    if area <= int(max_pixels):
        return image
    scale = math.sqrt(float(max_pixels) / float(area))
    width = max(1, int(round(image.width * scale)))
    height = max(1, int(round(image.height * scale)))
    return image.resize((width, height), Image.Resampling.BICUBIC)


def _view_probe_from_loaded(probe: dict[str, Any], view: str, *, strict_images: bool) -> dict[str, Any]:
    normalized = str(view).strip().lower()
    if normalized in {"orig", "original"}:
        return dict(probe)
    if normalized in {"text", "text_only", "no_image"}:
        return _text_only_probe(probe)
    image = probe.get("image")
    if not isinstance(image, Image.Image):
        return _view_probe(probe, normalized, strict_images=strict_images)
    out = dict(probe)
    out["image"] = _transform_image(image.convert("RGB"), normalized)
    out["rice_view"] = "original"
    out["baseline_view"] = normalized
    return out


def _view_probe_from_loaded_cached(
    probe: dict[str, Any],
    source_probe: dict[str, Any],
    view: str,
    *,
    cache: dict[tuple[str, str, str, int], Image.Image],
    strict_images: bool,
    max_pixels: int | None = None,
) -> dict[str, Any]:
    normalized = str(view).strip().lower()
    if normalized in {"orig", "original", "text", "text_only", "no_image"}:
        return _view_probe_from_loaded(probe, normalized, strict_images=strict_images)
    image_ref = source_probe.get("image", source_probe.get("image_path", ""))
    image = probe.get("image")
    if not isinstance(image_ref, str) or not image_ref or not isinstance(image, Image.Image):
        return _view_probe_from_loaded(probe, normalized, strict_images=strict_images)
    key = (str(image_ref), str(source_probe.get("image_root", "")), normalized, int(max_pixels or 0))
    transformed = cache.get(key)
    if transformed is None:
        transformed = _transform_image(image.convert("RGB"), normalized)
        cache[key] = transformed
    out = dict(probe)
    out["image"] = transformed
    out["rice_view"] = "original"
    out["baseline_view"] = normalized
    return out


def _text_only_probe(probe: dict[str, Any]) -> dict[str, Any]:
    out = dict(probe)
    out["rice_view"] = "text_only"
    out["baseline_view"] = "text_only"
    return out


def _instruction_disturbed_probe(probe: dict[str, Any], template: str) -> dict[str, Any]:
    question = str(probe.get("question", "")).replace("<image>", "").strip()
    if "{question}" in template:
        disturbed = template.format(question=question)
    else:
        disturbed = f"{question}\n\n{template}".strip()
    out = dict(probe)
    out["question"] = disturbed
    out["baseline_view"] = "icd_instruction"
    return out


def _transform_image(image: Image.Image, view: str) -> Image.Image:
    if view == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=max(4, min(image.size) // 32)))
    if view == "gray":
        return ImageOps.grayscale(image).convert("RGB")
    if view == "downsample":
        width, height = image.size
        small = image.resize((max(1, width // 8), max(1, height // 8)), Image.Resampling.BILINEAR)
        return small.resize((width, height), Image.Resampling.NEAREST).convert("RGB")
    if view in {"blank", "gray_blank"}:
        return Image.new("RGB", image.size, (127, 127, 127))
    if view == "flip":
        return ImageOps.mirror(image)
    raise ValueError(f"Unknown contrastive image view: {view}")


def _candidate_token_ids(tokenizer, candidates: Sequence[str], *, target_delimiter: str) -> list[int]:
    token_ids = []
    for candidate in candidates:
        ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Candidate {candidate!r} must map to one token, got {len(ids)}")
        token_ids.append(int(ids[0]))
    return token_ids


def _unique_views(views: Sequence[str]) -> list[str]:
    out = []
    seen = set()
    for view in views:
        normalized = str(view)
        if normalized not in seen:
            out.append(normalized)
            seen.add(normalized)
    return out


def _select_probes(probes: list[dict[str, Any]], *, probe_name: str) -> list[dict[str, Any]]:
    selected = [probe for probe in probes if not probe_name or str(probe.get("probe", "")) == probe_name]
    if not selected:
        raise ValueError(f"No probes remain after filtering by probe_name={probe_name!r}")
    return selected


def _validate_visual_inputs(probes: list[dict[str, Any]], *, strict_images: bool, label: str) -> None:
    # Full datasets can contain tens of thousands of local images. Opening all
    # of them before model load makes the baseline look stuck on CPU, while the
    # per-sample loader will still fail loudly on a bad path during scoring.
    checked = probes[: min(16, len(probes))]
    report = validate_probe_images(checked)
    if strict_images and report["missing_visual_count"]:
        raise FileNotFoundError(f"Missing images for {label}: {report}")
    if report["missing_visual_count"]:
        print(f"[RECAP] WARNING missing images for {label}: {report}", flush=True)


def _margin_for_index(logits: Sequence[float], index: int) -> float:
    selected = float(logits[index])
    others = [float(value) for pos, value in enumerate(logits) if pos != index]
    return selected - (max(others) if others else 0.0)


def _softmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    peak = max(float(value) for value in values)
    exp_values = [math.exp(float(value) - peak) for value in values]
    total = sum(exp_values)
    return [value / total for value in exp_values] if total > 0.0 else [1.0 / len(exp_values)] * len(exp_values)


def _entropy(probs: Sequence[float]) -> float:
    return -sum(float(p) * math.log(max(float(p), 1e-12)) for p in probs)


def _vote_entropy(votes: Sequence[int], num_candidates: int) -> float:
    if not votes:
        return 0.0
    counts = [0] * int(num_candidates)
    for vote in votes:
        counts[int(vote)] += 1
    return _entropy([count / len(votes) for count in counts if count])


def _std(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    avg = sum(float(value) for value in values) / len(values)
    return math.sqrt(sum((float(value) - avg) ** 2 for value in values) / len(values))


def _top_risk(labels: list[float], scores: list[float], budgets: Sequence[float] = (0.01, 0.05, 0.1, 0.2)) -> list[dict[str, Any]]:
    rows = []
    ordered = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)
    positives = sum(1 for label in labels if label > 0.5)
    for budget in budgets:
        k = max(1, int(math.ceil(len(labels) * float(budget)))) if labels else 0
        selected = ordered[:k]
        found = sum(1 for _, label in selected if label > 0.5)
        rows.append(
            {
                "budget": float(budget),
                "num_reviewed": int(k),
                "precision": found / k if k else 0.0,
                "recall": found / positives if positives else 0.0,
            }
        )
    return rows


def _summary_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Contrastive Baseline Summary",
        "",
        f"- Samples: {report.get('num_samples', 0)}",
        f"- Error rate: {report.get('error_rate', 0.0):.4f}",
        "",
        "| Method | AP | AUROC | ΔAP vs conf | ΔAUROC vs conf |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method in report.get("methods", []):
        delta = method.get("delta_vs_confidence", {})
        lines.append(
            "| {name} | {ap:.4f} | {auroc:.4f} | {dap:+.4f} | {dauroc:+.4f} |".format(
                name=method["name"],
                ap=method.get("error_average_precision", 0.0),
                auroc=method.get("error_auroc", 0.0),
                dap=delta.get("error_average_precision", 0.0),
                dauroc=delta.get("error_auroc", 0.0),
            )
        )
    lines.append("")
    return "\n".join(lines)
