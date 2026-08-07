"""Compact full-vocabulary risk baselines from one multimodal prefill."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from tqdm import tqdm

from recap.images import validate_probe_images


def vocabulary_risk_summary(logits, candidate_token_ids: Sequence[int]) -> dict[str, float | int | list[float]]:
    """Reduce one full-vocabulary logit vector to compact risk scalars."""

    import torch

    values = logits.detach().float().reshape(-1)
    candidate_ids = [int(value) for value in candidate_token_ids]
    if not candidate_ids:
        raise ValueError("candidate_token_ids cannot be empty")
    if min(candidate_ids) < 0 or max(candidate_ids) >= values.numel():
        raise ValueError("candidate token id is outside the vocabulary")

    log_partition = torch.logsumexp(values, dim=0)
    probabilities = torch.softmax(values, dim=0)
    entropy = log_partition - torch.sum(probabilities * values)
    candidate_logits = values[candidate_ids]
    predicted_index = int(candidate_logits.argmax().item())
    predicted_token_id = candidate_ids[predicted_index]
    predicted_logit = candidate_logits[predicted_index]

    noncandidate = values.clone()
    noncandidate[candidate_ids] = -torch.inf
    best_noncandidate = noncandidate.max()
    vocabulary_margin = predicted_logit - best_noncandidate
    predicted_log_probability = predicted_logit - log_partition

    return {
        "candidate_logits": [float(value) for value in candidate_logits.cpu().tolist()],
        "predicted_candidate_index": predicted_index,
        "predicted_candidate_token_id": predicted_token_id,
        "vocab_entropy_risk": float(entropy.item()),
        "vocab_energy_risk": float((-log_partition).item()),
        "vocab_nll_risk": float((-predicted_log_probability).item()),
        "vocab_margin_risk": float((-vocabulary_margin).item()),
        "vocab_top1_risk": float((1.0 - probabilities.max()).item()),
        "vocab_log_partition": float(log_partition.item()),
        "best_noncandidate_logit": float(best_noncandidate.item()),
    }


def run_vocab_baselines(
    probes: list[dict[str, Any]],
    *,
    backend: str,
    pretrained: str,
    output_path: str | Path,
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    limit: int | None = None,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    attn_implementation: str | None = None,
    target_delimiter: str | None = None,
    min_pixels: int = 50176,
    max_pixels: int = 50176,
    min_patches: int = 1,
    max_patches: int = 12,
    revision: str = "main",
    low_cpu_mem_usage: bool = False,
    batch_size: int = 1,
    resume: bool = False,
    strict_images: bool = True,
) -> dict[str, Any]:
    """Run a compact full-vocabulary baseline stream for one backbone."""

    selected = [
        row for row in probes if not probe_name or str(row.get("probe", "")) == probe_name
    ]
    if limit is not None:
        selected = selected[: max(0, int(limit))]
    output = Path(output_path)
    completed: set[str] = set()
    existing_count = 0
    existing_matches = 0
    if resume and output.is_file():
        with output.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                completed.add(str(row.get("sample_id", "")))
                existing_count += 1
                existing_matches += int(bool(row.get("source_prediction_match", False)))
        selected = [
            row for row in selected if str(row.get("sample_id", "")) not in completed
        ]
    if not selected and existing_count == 0:
        raise ValueError("No probes remain after filtering")
    if not selected:
        return {
            "backend": str(backend).lower(),
            "pretrained": pretrained,
            "output": str(output),
            "num_samples": existing_count,
            "num_existing": existing_count,
            "num_added": 0,
            "source_prediction_matches": existing_matches,
            "source_prediction_match_rate": (
                existing_matches / existing_count if existing_count else 0.0
            ),
        }
    image_report = validate_probe_images(selected) if selected else {"missing_visual_count": 0}
    if strict_images and image_report["missing_visual_count"]:
        raise FileNotFoundError(f"Missing images for vocabulary baselines: {image_report}")

    normalized = str(backend).lower()
    if normalized == "qwen":
        iterator = _iter_qwen(
            selected,
            pretrained=pretrained,
            candidates=candidates,
            device=device,
            device_map=device_map,
            dtype=dtype,
            attn_implementation=attn_implementation,
            target_delimiter=" " if target_delimiter is None else target_delimiter,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            batch_size=batch_size,
            strict_images=strict_images,
        )
    elif normalized == "llava":
        iterator = _iter_llava(
            selected,
            pretrained=pretrained,
            revision=revision,
            candidates=candidates,
            device=device,
            device_map=device_map,
            dtype=dtype,
            attn_implementation=attn_implementation,
            target_delimiter="" if target_delimiter is None else target_delimiter,
            batch_size=batch_size,
            strict_images=strict_images,
        )
    elif normalized == "internvl":
        iterator = _iter_internvl(
            selected,
            pretrained=pretrained,
            revision=revision,
            candidates=candidates,
            device=device,
            device_map=device_map,
            dtype=dtype,
            attn_implementation=attn_implementation,
            target_delimiter=" " if target_delimiter is None else target_delimiter,
            min_patches=min_patches,
            max_patches=max_patches,
            low_cpu_mem_usage=low_cpu_mem_usage,
            batch_size=batch_size,
            strict_images=strict_images,
        )
    else:
        raise ValueError(f"Unsupported vocabulary baseline backend: {backend!r}")

    output.parent.mkdir(parents=True, exist_ok=True)
    count = existing_count
    matches = existing_matches
    with output.open("a" if resume else "w", encoding="utf-8") as handle:
        for record in iterator:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            matches += int(bool(record.get("source_prediction_match", False)))
    return {
        "backend": normalized,
        "pretrained": pretrained,
        "output": str(output),
        "num_samples": count,
        "num_existing": existing_count,
        "num_added": count - existing_count,
        "source_prediction_matches": matches,
        "source_prediction_match_rate": matches / count if count else 0.0,
    }


def _record(probe: dict[str, Any], labels: Sequence[str], summary: dict[str, Any]) -> dict[str, Any]:
    index = int(summary["predicted_candidate_index"])
    predicted = str(labels[index])
    target = str(probe.get("target_answer", probe.get("answer", ""))).lower()
    source_prediction = str(probe.get("pred_answer", "")).lower()
    return {
        "sample_id": str(probe.get("sample_id", "")),
        "image_group": str(
            probe.get("image_group")
            or probe.get("image_id")
            or probe.get("image")
            or probe.get("sample_id", "")
        ),
        "candidate_labels": list(labels),
        "pred_answer": predicted,
        "target_answer": target,
        "error": float(predicted.lower() != target),
        "source_pred_answer": source_prediction,
        "source_prediction_match": not source_prediction or source_prediction == predicted.lower(),
        **summary,
    }


def _candidate_ids(tokenizer, candidates: Sequence[str], delimiter: str) -> list[int]:
    token_ids = []
    for candidate in candidates:
        values = tokenizer.encode(f"{delimiter}{candidate}", add_special_tokens=False)
        if len(values) != 1:
            raise ValueError(
                f"Candidate {candidate!r} maps to {len(values)} tokens with delimiter {delimiter!r}"
            )
        token_ids.append(int(values[0]))
    return token_ids


def _iter_qwen(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    candidates: Sequence[str],
    device: str,
    device_map: str,
    dtype: str,
    attn_implementation: str | None,
    target_delimiter: str,
    min_pixels: int,
    max_pixels: int,
    batch_size: int,
    strict_images: bool,
) -> Iterable[dict[str, Any]]:
    import torch

    from recap.qwen_direct_backend import _load_qwen_direct
    from recap.qwen_qwdc_backend import _build_messages

    model, processor, tokenizer, process_vision_info, input_device = _load_qwen_direct(
        pretrained=pretrained,
        device=device,
        device_map=device_map,
        dtype=dtype,
        attn_implementation=attn_implementation,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        use_fast_processor=False,
        torch_module=torch,
    )
    candidate_ids = _candidate_ids(tokenizer, candidates, target_delimiter)
    start = 0
    current_batch_size = max(1, int(batch_size))
    progress = tqdm(total=len(probes), desc=f"Qwen vocabulary baselines bs={current_batch_size}")
    while start < len(probes):
        batch = probes[start : start + current_batch_size]
        try:
            conversations = []
            prompts = []
            for probe in batch:
                context = str(probe["question"]).replace("<image>", "").strip()
                messages = _build_messages(
                    probe,
                    context=context,
                    system_prompt="You are a helpful assistant.",
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                    strict_images=strict_images,
                )
                conversations.append(messages)
                prompts.append(
                    processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            images, videos = process_vision_info(conversations)
            old_padding_side = getattr(tokenizer, "padding_side", None)
            tokenizer.padding_side = "right"
            try:
                inputs = processor(
                    text=prompts,
                    images=images,
                    videos=videos,
                    padding=True,
                    return_tensors="pt",
                ).to(input_device)
            finally:
                if old_padding_side is not None:
                    tokenizer.padding_side = old_padding_side
            attention_mask = inputs.get(
                "attention_mask", torch.ones_like(inputs["input_ids"])
            )
            decision_indices = _last_active_indices(attention_mask)
            with torch.inference_mode():
                output = model(**inputs, use_cache=False)
            logits = output.logits[
                torch.arange(len(batch), device=output.logits.device),
                decision_indices,
                :,
            ]
            for probe, row in zip(batch, logits, strict=True):
                yield _record(
                    probe, candidates, vocabulary_risk_summary(row, candidate_ids)
                )
        except torch.OutOfMemoryError:
            if current_batch_size <= 1:
                raise
            torch.cuda.empty_cache()
            current_batch_size = max(1, current_batch_size // 2)
            progress.set_description(f"Qwen vocabulary baselines bs={current_batch_size}")
            continue
        start += len(batch)
        progress.update(len(batch))
    progress.close()


def _iter_llava(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str,
    candidates: Sequence[str],
    device: str,
    device_map: str,
    dtype: str,
    attn_implementation: str | None,
    target_delimiter: str,
    batch_size: int,
    strict_images: bool,
) -> Iterable[dict[str, Any]]:
    import torch

    from recap.llava_direct_backend import (
        _format_llava_prompt,
        _llava_model_inputs,
        _load_llava_direct,
        _move_inputs,
    )
    from recap.llava_qwdc_backend import _model_dtype
    from recap.qwdc_contrastive_baselines import _probe_visuals_no_copy

    model, processor, input_device = _load_llava_direct(
        pretrained=pretrained,
        revision=revision,
        device=device,
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=False,
        attn_implementation=attn_implementation,
        torch_module=torch,
    )
    candidate_ids = _candidate_ids(processor.tokenizer, candidates, target_delimiter)
    start = 0
    current_batch_size = max(1, int(batch_size))
    progress = tqdm(total=len(probes), desc=f"LLaVA vocabulary baselines bs={current_batch_size}")
    while start < len(probes):
        batch = probes[start : start + current_batch_size]
        try:
            visuals_batch = [
                _probe_visuals_no_copy(probe, strict=strict_images) for probe in batch
            ]
            prompts = []
            for probe, visuals in zip(batch, visuals_batch, strict=True):
                prompt, _ = _format_llava_prompt(
                    processor=processor,
                    context=str(probe["question"]).replace("<image>", ""),
                    continuation="",
                    num_images=len(visuals),
                    chat_template=None,
                )
                prompts.append(prompt)
            inputs = _llava_model_inputs(
                processor,
                prompts,
                [len(visuals) for visuals in visuals_batch],
                visuals_batch,
                pixel_cache={},
                torch_module=torch,
            )
            inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch)
            attention_mask = inputs.get(
                "attention_mask", torch.ones_like(inputs["input_ids"])
            )
            decision_indices = _last_active_indices(attention_mask)
            with torch.inference_mode():
                output = model(**inputs, use_cache=False)
            logits = output.logits[
                torch.arange(len(batch), device=output.logits.device),
                decision_indices,
                :,
            ]
            for probe, row in zip(batch, logits, strict=True):
                yield _record(
                    probe, candidates, vocabulary_risk_summary(row, candidate_ids)
                )
        except torch.OutOfMemoryError:
            if current_batch_size <= 1:
                raise
            torch.cuda.empty_cache()
            current_batch_size = max(1, current_batch_size // 2)
            progress.set_description(f"LLaVA vocabulary baselines bs={current_batch_size}")
            continue
        start += len(batch)
        progress.update(len(batch))
    progress.close()


def _iter_internvl(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str,
    candidates: Sequence[str],
    device: str,
    device_map: str,
    dtype: str,
    attn_implementation: str | None,
    target_delimiter: str,
    min_patches: int,
    max_patches: int,
    low_cpu_mem_usage: bool,
    batch_size: int,
    strict_images: bool,
) -> Iterable[dict[str, Any]]:
    import torch

    from recap.internvl_direct_backend import (
        _probe_visuals,
        _load_internvl_direct,
        _internvl_inputs_with_cached_images,
        _model_dtype,
        _move_inputs,
    )

    model, processor, input_device = _load_internvl_direct(
        pretrained=pretrained,
        revision=revision,
        device=device,
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=False,
        low_cpu_mem_usage=low_cpu_mem_usage,
        attn_implementation=attn_implementation,
        torch_module=torch,
    )
    candidate_ids = _candidate_ids(processor.tokenizer, candidates, target_delimiter)
    start = 0
    current_batch_size = max(1, int(batch_size))
    visual_cache: dict[str, Any] = {}
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]] = {}
    progress = tqdm(
        total=len(probes), desc=f"InternVL vocabulary baselines bs={current_batch_size}"
    )
    while start < len(probes):
        batch = probes[start : start + current_batch_size]
        try:
            visuals = []
            prompts = []
            for probe in batch:
                probe_visuals = _probe_visuals(
                    probe, strict=strict_images, cache=visual_cache
                )
                if len(probe_visuals) != 1:
                    raise ValueError(
                        "InternVL vocabulary batching expects one image per probe"
                    )
                content = [{"type": "image"}]
                content.append(
                    {
                        "type": "text",
                        "text": str(probe["question"]).replace("<image>", ""),
                    }
                )
                prompts.append(
                    processor.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                visuals.append(probe_visuals[0])
            inputs = _internvl_inputs_with_cached_images(
                processor,
                prompts,
                visuals,
                pixel_cache=pixel_cache,
                min_patches=min_patches,
                max_patches=max_patches,
                torch_module=torch,
                padding=True,
            )
            inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch)
            attention_mask = inputs.get(
                "attention_mask", torch.ones_like(inputs["input_ids"])
            )
            decision_indices = _last_active_indices(attention_mask)
            with torch.inference_mode():
                output = model(**inputs, use_cache=False)
            logits = output.logits[
                torch.arange(len(batch), device=output.logits.device),
                decision_indices,
                :,
            ]
            for probe, row in zip(batch, logits, strict=True):
                yield _record(
                    probe, candidates, vocabulary_risk_summary(row, candidate_ids)
                )
        except torch.OutOfMemoryError:
            if current_batch_size <= 1:
                raise
            torch.cuda.empty_cache()
            current_batch_size = max(1, current_batch_size // 2)
            progress.set_description(
                f"InternVL vocabulary baselines bs={current_batch_size}"
            )
            continue
        _trim_internvl_caches(visual_cache, pixel_cache, max_images=16)
        start += len(batch)
        progress.update(len(batch))
    progress.close()


def _last_active_indices(attention_mask):
    """Return each row's final non-padding position for either padding side."""

    import torch

    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [batch, sequence]")
    positions = torch.arange(
        attention_mask.shape[1], device=attention_mask.device
    ).unsqueeze(0)
    masked = positions.masked_fill(~attention_mask.bool(), -1)
    indices = masked.max(dim=1).values
    if bool((indices < 0).any()):
        raise ValueError("attention_mask contains an empty sequence")
    return indices


def _trim_internvl_caches(
    visual_cache: dict[str, Any],
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]],
    *,
    max_images: int,
) -> None:
    """Bound CPU image-patch caching while retaining nearby repeated images."""

    limit = max(1, int(max_images))
    while len(visual_cache) > limit:
        visual_cache.pop(next(iter(visual_cache)))
    active_image_ids = {id(image) for image in visual_cache.values()}
    for key in list(pixel_cache):
        if int(key[0]) not in active_image_ids:
            pixel_cache.pop(key)
