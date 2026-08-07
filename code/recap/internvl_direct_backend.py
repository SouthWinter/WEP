"""Direct InternVL HF scorer for RECAP probes.

This file implements the small yes/no likelihood path RECAP needs using the
native HF ``InternVLForConditionalGeneration`` interface.
"""

from __future__ import annotations

import os
from typing import Any

from PIL import Image
from tqdm import tqdm

from recap.images import probe_to_visual, resolve_path, validate_probe_images
from recap.scoring import score_probe


def score_probes_with_internvl_direct(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    low_cpu_mem_usage: bool = False,
    attn_implementation: str | None = None,
    min_patches: int = 1,
    max_patches: int = 12,
    target_delimiter: str = " ",
    batch_size: int = 1,
    debug_forward: bool = False,
    strict_images: bool = True,
) -> list[dict[str, Any]]:
    return list(
        iter_score_probes_with_internvl_direct(
            probes,
            pretrained=pretrained,
            revision=revision,
            device=device,
            device_map=device_map,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=low_cpu_mem_usage,
            attn_implementation=attn_implementation,
            min_patches=min_patches,
            max_patches=max_patches,
            target_delimiter=target_delimiter,
            batch_size=batch_size,
            debug_forward=debug_forward,
            strict_images=strict_images,
        )
    )


def iter_score_probes_with_internvl_direct(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    low_cpu_mem_usage: bool = False,
    attn_implementation: str | None = None,
    min_patches: int = 1,
    max_patches: int = 12,
    target_delimiter: str = " ",
    batch_size: int = 1,
    debug_forward: bool = False,
    strict_images: bool = True,
):
    import torch

    if not _skip_image_validation():
        image_report = validate_probe_images(probes)
        if strict_images and image_report["missing_visual_count"]:
            raise FileNotFoundError(f"Missing images for RECAP visual probes: {image_report}")
        if image_report["missing_visual_count"]:
            print(f"[RECAP-InternVLDirect] WARNING missing images for visual probes: {image_report}", flush=True)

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

    visual_cache: dict[str, Image.Image] = {}
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]] = {}
    normalized_batch_size = max(1, int(batch_size or 1))
    progress = tqdm(probes, desc="RECAP-InternVLDirect probes", disable=_disable_tqdm())
    if normalized_batch_size == 1:
        for probe in progress:
            yield _score_one_probe(
                probe,
                _probe_visuals(probe, strict=strict_images, cache=visual_cache),
                model=model,
                processor=processor,
                input_device=input_device,
                pretrained=pretrained,
                pixel_cache=pixel_cache,
                min_patches=min_patches,
                max_patches=max_patches,
                target_delimiter=target_delimiter,
                debug_forward=debug_forward,
                torch_module=torch,
            )
        return

    batch: list[dict[str, Any]] = []
    for probe in progress:
        batch.append(probe)
        if len(batch) >= normalized_batch_size:
            yield from _score_probe_batch(
                batch,
                visual_cache=visual_cache,
                strict_images=strict_images,
                model=model,
                processor=processor,
                input_device=input_device,
                pretrained=pretrained,
                pixel_cache=pixel_cache,
                min_patches=min_patches,
                max_patches=max_patches,
                target_delimiter=target_delimiter,
                debug_forward=debug_forward,
                torch_module=torch,
            )
            batch = []
    if batch:
        yield from _score_probe_batch(
            batch,
            visual_cache=visual_cache,
            strict_images=strict_images,
            model=model,
            processor=processor,
            input_device=input_device,
            pretrained=pretrained,
            pixel_cache=pixel_cache,
            min_patches=min_patches,
            max_patches=max_patches,
            target_delimiter=target_delimiter,
            debug_forward=debug_forward,
            torch_module=torch,
        )


def _score_one_probe(
    probe: dict[str, Any],
    visuals: list[Image.Image],
    *,
    model,
    processor,
    input_device,
    pretrained: str,
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]],
    min_patches: int,
    max_patches: int,
    target_delimiter: str,
    debug_forward: bool,
    torch_module,
) -> dict[str, Any]:
    yes_loss, yes_greedy, no_loss, no_greedy = _score_yes_no_pair(
        probe,
        visuals,
        model=model,
        processor=processor,
        input_device=input_device,
        pixel_cache=pixel_cache,
        min_patches=min_patches,
        max_patches=max_patches,
        target_delimiter=target_delimiter,
        debug_forward=debug_forward,
        torch_module=torch_module,
    )
    record = score_probe(probe, yes_loss=yes_loss, no_loss=no_loss)
    record["yes_is_greedy"] = bool(yes_greedy)
    record["no_is_greedy"] = bool(no_greedy)
    record["model"] = "internvl_direct"
    record["pretrained"] = pretrained
    return record


def _score_yes_no_pair(
    probe: dict[str, Any],
    visuals: list[Image.Image],
    *,
    model,
    processor,
    input_device,
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]],
    min_patches: int,
    max_patches: int,
    target_delimiter: str,
    debug_forward: bool,
    torch_module,
) -> tuple[float, bool, float, bool]:
    context = str(probe["question"]).replace("<image>", "")
    user_content: list[dict[str, Any]] = [{"type": "image"} for _ in visuals]
    user_content.append({"type": "text", "text": context})
    prompt_messages = [{"role": "user", "content": user_content}]
    prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    continuations = [f"{target_delimiter}yes", f"{target_delimiter}no"]
    full_texts = [
        processor.apply_chat_template(
            prompt_messages + [{"role": "assistant", "content": continuation}],
            tokenize=False,
            add_generation_prompt=False,
        )
        for continuation in continuations
    ]

    if debug_forward:
        print(f"[RECAP-InternVLDirect] scoring {probe.get('sample_id')}::{probe.get('probe')} yes/no pair", flush=True)

    if len(visuals) == 1:
        inputs = _internvl_inputs_with_cached_images(
            processor,
            full_texts,
            [visuals[0], visuals[0]],
            pixel_cache=pixel_cache,
            min_patches=min_patches,
            max_patches=max_patches,
            torch_module=torch_module,
            padding=True,
        )
        prompt_inputs = _internvl_inputs_with_cached_images(
            processor,
            [prompt_text],
            [visuals[0]],
            pixel_cache=pixel_cache,
            min_patches=min_patches,
            max_patches=max_patches,
            torch_module=torch_module,
            padding=False,
        )
    else:
        processor_kwargs = {"min_patches": min_patches, "max_patches": max_patches}
        image_inputs = visuals or None
        tokenizer = getattr(processor, "tokenizer", None)
        old_padding_side = getattr(tokenizer, "padding_side", None)
        if tokenizer is not None:
            tokenizer.padding_side = "right"
        try:
            inputs = processor(images=image_inputs, text=full_texts, return_tensors="pt", padding=True, **processor_kwargs)
            prompt_inputs = processor(images=image_inputs, text=prompt_text, return_tensors="pt", **processor_kwargs)
        finally:
            if tokenizer is not None and old_padding_side is not None:
                tokenizer.padding_side = old_padding_side

    prompt_len = int(prompt_inputs["attention_mask"].sum(dim=1)[0].item())
    inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch_module)
    labels = inputs["input_ids"].clone()
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        labels = labels.masked_fill(attention_mask == 0, -100)
    labels[:, :prompt_len] = -100

    with torch_module.inference_mode():
        outputs = model(**inputs)

    logits = outputs["logits"]
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    vocab_size = shift_logits.shape[-1]
    token_losses = torch_module.nn.functional.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(shift_labels.shape)
    scored_mask = shift_labels != -100
    token_counts = scored_mask.sum(dim=1).clamp_min(1)
    losses = (token_losses.sum(dim=1) / token_counts).detach().cpu().tolist()
    greedy_tokens = shift_logits.argmax(dim=-1)
    greedy = ((greedy_tokens == shift_labels) | ~scored_mask).all(dim=1).detach().cpu().tolist()
    return float(losses[0]), bool(greedy[0]), float(losses[1]), bool(greedy[1])


def _internvl_inputs_with_cached_images(
    processor,
    texts: list[str],
    images: list[Image.Image],
    *,
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]],
    min_patches: int,
    max_patches: int,
    torch_module,
    padding: bool,
):
    import numpy as np

    pixel_values_list = []
    num_patches: list[int] = []
    for image in images:
        cached_pixels, cached_num_patches = _internvl_cached_image_patches(
            processor,
            image,
            pixel_cache=pixel_cache,
            min_patches=min_patches,
            max_patches=max_patches,
        )
        pixel_values_list.append(cached_pixels)
        num_patches.append(cached_num_patches)
    image_pixel_values = torch_module.cat(pixel_values_list, dim=0)
    image_num_patches_indices = np.cumsum(num_patches)
    processed_texts, image_video_patches, image_index, video_index = processor._insert_media_placeholders(
        texts,
        image_pixel_values,
        None,
        num_patches,
        [],
        image_num_patches_indices,
        np.array([0]),
        np.array([0]),
    )
    if image_index != len(images):
        raise ValueError("Number of image placeholders in the prompt does not match the number of images.")

    tokenizer = processor.tokenizer
    old_padding_side = getattr(tokenizer, "padding_side", None)
    tokenizer.padding_side = "right"
    try:
        inputs = tokenizer(processed_texts, return_tensors="pt", padding=padding)
    finally:
        if old_padding_side is not None:
            tokenizer.padding_side = old_padding_side
    inputs["pixel_values"] = torch_module.cat(image_video_patches, dim=0)
    return inputs


def _internvl_cached_image_patches(
    processor,
    image: Image.Image,
    *,
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]],
    min_patches: int,
    max_patches: int,
) -> tuple[Any, int]:
    key = (id(image), int(min_patches), int(max_patches))
    if key not in pixel_cache:
        image_inputs = processor.image_processor(
            images=[image],
            return_tensors="pt",
            crop_to_patches=True,
            min_patches=min_patches,
            max_patches=max_patches,
        )
        num_patches = int(image_inputs["num_patches"][0].item())
        pixel_cache[key] = (image_inputs["pixel_values"], num_patches)
    return pixel_cache[key]


def _score_probe_batch(
    probes: list[dict[str, Any]],
    *,
    visual_cache: dict[str, Image.Image],
    strict_images: bool,
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]],
    model,
    processor,
    input_device,
    pretrained: str,
    min_patches: int,
    max_patches: int,
    target_delimiter: str,
    debug_forward: bool,
    torch_module,
):
    visuals_batch = [_probe_visuals(probe, strict=strict_images, cache=visual_cache) for probe in probes]
    if any(len(visuals) != len(visuals_batch[0]) for visuals in visuals_batch) or len(visuals_batch[0]) > 1:
        for probe, visuals in zip(probes, visuals_batch, strict=True):
            yield _score_one_probe(
                probe,
                visuals,
                model=model,
                processor=processor,
                input_device=input_device,
                pretrained=pretrained,
                pixel_cache=pixel_cache,
                min_patches=min_patches,
                max_patches=max_patches,
                target_delimiter=target_delimiter,
                debug_forward=debug_forward,
                torch_module=torch_module,
            )
        return

    yes_scores = _score_continuation_batch(
        probes,
        visuals_batch,
        f"{target_delimiter}yes",
        model=model,
        processor=processor,
        input_device=input_device,
        min_patches=min_patches,
        max_patches=max_patches,
        debug_forward=debug_forward,
        torch_module=torch_module,
    )
    no_scores = _score_continuation_batch(
        probes,
        visuals_batch,
        f"{target_delimiter}no",
        model=model,
        processor=processor,
        input_device=input_device,
        min_patches=min_patches,
        max_patches=max_patches,
        debug_forward=debug_forward,
        torch_module=torch_module,
    )
    for probe, (yes_loss, yes_greedy), (no_loss, no_greedy) in zip(probes, yes_scores, no_scores, strict=True):
        record = score_probe(probe, yes_loss=yes_loss, no_loss=no_loss)
        record["yes_is_greedy"] = bool(yes_greedy)
        record["no_is_greedy"] = bool(no_greedy)
        record["model"] = "internvl_direct"
        record["pretrained"] = pretrained
        yield record


def _score_continuation_batch(
    probes: list[dict[str, Any]],
    visuals_batch: list[list[Image.Image]],
    continuation: str,
    *,
    model,
    processor,
    input_device,
    min_patches: int,
    max_patches: int,
    debug_forward: bool,
    torch_module,
) -> list[tuple[float, bool]]:
    prompt_texts: list[str] = []
    full_texts: list[str] = []
    for probe, visuals in zip(probes, visuals_batch, strict=True):
        context = str(probe["question"]).replace("<image>", "")
        user_content: list[dict[str, Any]] = [{"type": "image"} for _ in visuals]
        user_content.append({"type": "text", "text": context})
        prompt_messages = [{"role": "user", "content": user_content}]
        full_messages = prompt_messages + [{"role": "assistant", "content": continuation}]
        prompt_texts.append(processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True))
        full_texts.append(processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False))

    if debug_forward:
        print(
            f"[RECAP-InternVLDirect] scoring batch={len(probes)} continuation={continuation!r}",
            flush=True,
        )

    image_inputs = [visuals[0] for visuals in visuals_batch] if visuals_batch and visuals_batch[0] else None
    processor_kwargs = {"min_patches": min_patches, "max_patches": max_patches}
    tokenizer = getattr(processor, "tokenizer", None)
    old_padding_side = getattr(tokenizer, "padding_side", None)
    if tokenizer is not None:
        tokenizer.padding_side = "right"
    try:
        inputs = processor(images=image_inputs, text=full_texts, return_tensors="pt", padding=True, **processor_kwargs)
        prompt_inputs = processor(images=image_inputs, text=prompt_texts, return_tensors="pt", padding=True, **processor_kwargs)
    finally:
        if tokenizer is not None and old_padding_side is not None:
            tokenizer.padding_side = old_padding_side

    prompt_lengths = prompt_inputs["attention_mask"].sum(dim=1)
    inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch_module)
    labels = inputs["input_ids"].clone()
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        labels = labels.masked_fill(attention_mask == 0, -100)
    prompt_lengths = prompt_lengths.to(labels.device)
    for row, prompt_len in enumerate(prompt_lengths.tolist()):
        labels[row, : int(prompt_len)] = -100

    with torch_module.inference_mode():
        outputs = model(**inputs)

    logits = outputs["logits"]
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    vocab_size = shift_logits.shape[-1]
    token_losses = torch_module.nn.functional.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(shift_labels.shape)
    scored_mask = shift_labels != -100
    token_counts = scored_mask.sum(dim=1).clamp_min(1)
    losses = (token_losses.sum(dim=1) / token_counts).detach().cpu().tolist()
    greedy_tokens = shift_logits.argmax(dim=-1)
    greedy = ((greedy_tokens == shift_labels) | ~scored_mask).all(dim=1).detach().cpu().tolist()
    return [(float(loss), bool(is_greedy)) for loss, is_greedy in zip(losses, greedy, strict=True)]


def _score_continuation(
    probe: dict[str, Any],
    visuals: list[Image.Image],
    continuation: str,
    *,
    model,
    processor,
    input_device,
    min_patches: int,
    max_patches: int,
    debug_forward: bool,
    torch_module,
) -> tuple[float, bool]:
    context = str(probe["question"]).replace("<image>", "")
    user_content: list[dict[str, Any]] = []
    for _ in visuals:
        user_content.append({"type": "image"})
    user_content.append({"type": "text", "text": context})

    prompt_messages = [{"role": "user", "content": user_content}]
    full_messages = prompt_messages + [{"role": "assistant", "content": continuation}]

    if debug_forward:
        print(
            f"[RECAP-InternVLDirect] scoring {probe.get('sample_id')}::{probe.get('probe')} continuation={continuation!r}",
            flush=True,
        )

    prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    full_text = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
    image_inputs = visuals or None

    processor_kwargs = {"min_patches": min_patches, "max_patches": max_patches}
    inputs = processor(images=image_inputs, text=full_text, return_tensors="pt", **processor_kwargs)
    prompt_inputs = processor(images=image_inputs, text=prompt_text, return_tensors="pt", **processor_kwargs)

    inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch_module)
    prompt_inputs = prompt_inputs.to(input_device)
    labels = inputs["input_ids"].clone()
    prompt_len = prompt_inputs["input_ids"].shape[1]
    labels[:, :prompt_len] = -100

    with torch_module.inference_mode():
        outputs = model(**inputs, labels=labels)

    logits = outputs["logits"]
    continuation_tokens = inputs["input_ids"][:, prompt_len:]
    if continuation_tokens.numel() == 0:
        is_greedy = False
    else:
        greedy_tokens = logits[:, prompt_len - 1 : -1].argmax(dim=-1)
        is_greedy = bool((greedy_tokens == continuation_tokens).all().item())
    return float(outputs["loss"].item()), is_greedy


def _load_internvl_direct(
    *,
    pretrained: str,
    revision: str,
    device: str,
    device_map: str,
    dtype: str,
    trust_remote_code: bool,
    low_cpu_mem_usage: bool,
    attn_implementation: str | None,
    torch_module,
):
    from transformers import AutoProcessor

    model_cls = _resolve_internvl_model_class()
    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "torch_dtype": _resolve_dtype(dtype, torch_module),
        "low_cpu_mem_usage": low_cpu_mem_usage,
        "trust_remote_code": trust_remote_code,
    }
    normalized_device_map = str(device_map).lower()
    if normalized_device_map not in {"", "none", "null", "disabled"}:
        model_kwargs["device_map"] = device_map
    if attn_implementation:
        model_kwargs["attn_implementation"] = attn_implementation

    print(f"[RECAP-InternVLDirect] Loading {model_cls.__name__} from {pretrained} with kwargs={model_kwargs}", flush=True)
    model = model_cls.from_pretrained(pretrained, **model_kwargs).eval()
    if "device_map" not in model_kwargs:
        print(f"[RECAP-InternVLDirect] Moving model to {device}", flush=True)
        model.to(device)

    print("[RECAP-InternVLDirect] Loading processor", flush=True)
    processor = AutoProcessor.from_pretrained(pretrained, revision=revision, trust_remote_code=trust_remote_code)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    input_device = _resolve_input_device(model, device)
    print(f"[RECAP-InternVLDirect] Input tensors will be moved to {input_device}", flush=True)
    return model, processor, input_device


def _resolve_internvl_model_class():
    import transformers

    model_cls = getattr(transformers, "InternVLForConditionalGeneration", None)
    if model_cls is not None:
        return model_cls
    fallback = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(transformers, "AutoModelForVision2Seq", None)
    if fallback is not None:
        return fallback
    raise ImportError(
        "Could not find InternVLForConditionalGeneration in transformers. "
        "Upgrade transformers on the run machine to the version used by the InternVL3.5 HF wrapper."
    )


def _resolve_dtype(dtype: str, torch_module):
    normalized = str(dtype).lower()
    if normalized == "auto":
        return "auto"
    if normalized in {"bf16", "bfloat16"}:
        return torch_module.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch_module.float16
    if normalized in {"fp32", "float32"}:
        return torch_module.float32
    raise ValueError(f"Unsupported dtype '{dtype}'. Use auto, bfloat16, float16, or float32.")


def _resolve_input_device(model, fallback: str):
    try:
        device = model.device
        if getattr(device, "type", None) != "meta":
            return device
    except Exception:
        pass
    for parameter in model.parameters():
        if getattr(parameter.device, "type", None) != "meta":
            return parameter.device
    return fallback


def _model_dtype(model):
    dtype = getattr(model, "dtype", None)
    if dtype is not None:
        return dtype
    for parameter in model.parameters():
        return parameter.dtype
    return None


def _move_inputs(inputs, device, dtype, torch_module):
    inputs = inputs.to(device)
    if dtype is None:
        return inputs
    for key, value in list(inputs.items()):
        if torch_module.is_tensor(value) and torch_module.is_floating_point(value):
            inputs[key] = value.to(dtype=dtype)
    return inputs


def _disable_tqdm() -> bool:
    return str(os.environ.get("TQDM_DISABLE", "")).lower() in {"1", "true", "yes"}


def _skip_image_validation() -> bool:
    return str(os.environ.get("RECAP_SKIP_IMAGE_VALIDATION", "")).lower() in {"1", "true", "yes"}


def _probe_visuals(probe: dict[str, Any], *, strict: bool, cache: dict[str, Image.Image]) -> list[Image.Image]:
    if str(probe.get("rice_view", "original")) in {"", "original"} and isinstance(probe.get("image"), str):
        path = resolve_path(str(probe["image"]), probe)
        key = f"{path}|{_max_image_side()}"
        if key not in cache:
            image = Image.open(path).convert("RGB")
            max_side = _max_image_side()
            if max_side > 0 and max(image.size) > max_side:
                image = image.copy()
                image.thumbnail((max_side, max_side))
            cache[key] = image
        return [cache[key]]
    visuals = probe_to_visual(probe, strict=strict)
    if not isinstance(visuals, list):
        visuals = [visuals]
    return [visual for visual in visuals if isinstance(visual, Image.Image)]


def _max_image_side() -> int:
    try:
        return int(os.environ.get("RECAP_MAX_IMAGE_SIDE", "0") or "0")
    except ValueError:
        return 0
