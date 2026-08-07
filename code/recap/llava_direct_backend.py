"""Direct LLaVA HF scorer for RECAP probes.

The progress bar is per RECAP probe, matching the Qwen direct backend, while
each probe still scores both yes and no continuations.
"""

from __future__ import annotations

import os
from typing import Any

from PIL import Image
from tqdm import tqdm

from recap.images import probe_to_visual, resolve_path, validate_probe_images
from recap.scoring import score_probe

DEFAULT_IMAGE_TOKEN = "<image>"
VICUNA_CHAT_TEMPLATE = "{% for message in messages %}{% if loop.index0 == 0 %}A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. USER: {{ message['content'] }} {% elif message['role'] == 'user' %}USER: {{ message['content'] }} {% else %} ASSISTANT: {{ message['content'] }}{{ eos_token }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}"


def score_probes_with_llava_direct(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    trust_remote_code: bool = False,
    attn_implementation: str | None = None,
    chat_template: str | None = None,
    target_delimiter: str = " ",
    batch_size: int = 1,
    debug_forward: bool = False,
    strict_images: bool = True,
) -> list[dict[str, Any]]:
    return list(
        iter_score_probes_with_llava_direct(
            probes,
            pretrained=pretrained,
            revision=revision,
            device=device,
            device_map=device_map,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
            chat_template=chat_template,
            target_delimiter=target_delimiter,
            batch_size=batch_size,
            debug_forward=debug_forward,
            strict_images=strict_images,
        )
    )


def iter_score_probes_with_llava_direct(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    trust_remote_code: bool = False,
    attn_implementation: str | None = None,
    chat_template: str | None = None,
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
            print(f"[RECAP-LLaVADirect] WARNING missing images for visual probes: {image_report}", flush=True)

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

    visual_cache: dict[str, Image.Image] = {}
    pixel_cache: dict[int, Any] = {}
    normalized_batch_size = max(1, int(batch_size or 1))
    progress = tqdm(probes, desc="RECAP-LLaVADirect probes", disable=_disable_tqdm())
    if normalized_batch_size == 1:
        for probe in progress:
            yield _score_one_probe(
                probe,
                _probe_visuals(probe, strict=strict_images, cache=visual_cache),
                model=model,
                processor=processor,
                input_device=input_device,
                pretrained=pretrained,
                target_delimiter=target_delimiter,
                chat_template=chat_template,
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
                pixel_cache=pixel_cache,
                model=model,
                processor=processor,
                input_device=input_device,
                pretrained=pretrained,
                target_delimiter=target_delimiter,
                chat_template=chat_template,
                debug_forward=debug_forward,
                torch_module=torch,
            )
            batch = []
    if batch:
        yield from _score_probe_batch(
            batch,
            visual_cache=visual_cache,
            strict_images=strict_images,
            pixel_cache=pixel_cache,
            model=model,
            processor=processor,
            input_device=input_device,
            pretrained=pretrained,
            target_delimiter=target_delimiter,
            chat_template=chat_template,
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
    target_delimiter: str,
    chat_template: str | None,
    debug_forward: bool,
    torch_module,
) -> dict[str, Any]:
    yes_loss, yes_greedy = _score_continuation(
        probe,
        visuals,
        f"{target_delimiter}yes",
        model=model,
        processor=processor,
        input_device=input_device,
        chat_template=chat_template,
        debug_forward=debug_forward,
        torch_module=torch_module,
    )
    no_loss, no_greedy = _score_continuation(
        probe,
        visuals,
        f"{target_delimiter}no",
        model=model,
        processor=processor,
        input_device=input_device,
        chat_template=chat_template,
        debug_forward=debug_forward,
        torch_module=torch_module,
    )
    record = score_probe(probe, yes_loss=yes_loss, no_loss=no_loss)
    record["yes_is_greedy"] = bool(yes_greedy)
    record["no_is_greedy"] = bool(no_greedy)
    record["model"] = "llava_direct"
    record["pretrained"] = pretrained
    return record


def _score_probe_batch(
    probes: list[dict[str, Any]],
    *,
    visual_cache: dict[str, Image.Image],
    strict_images: bool,
    pixel_cache: dict[int, Any],
    model,
    processor,
    input_device,
    pretrained: str,
    target_delimiter: str,
    chat_template: str | None,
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
                target_delimiter=target_delimiter,
                chat_template=chat_template,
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
        chat_template=chat_template,
        pixel_cache=pixel_cache,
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
        chat_template=chat_template,
        pixel_cache=pixel_cache,
        debug_forward=debug_forward,
        torch_module=torch_module,
    )
    for probe, (yes_loss, yes_greedy), (no_loss, no_greedy) in zip(probes, yes_scores, no_scores, strict=True):
        record = score_probe(probe, yes_loss=yes_loss, no_loss=no_loss)
        record["yes_is_greedy"] = bool(yes_greedy)
        record["no_is_greedy"] = bool(no_greedy)
        record["model"] = "llava_direct"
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
    chat_template: str | None,
    pixel_cache: dict[int, Any],
    debug_forward: bool,
    torch_module,
) -> list[tuple[float, bool]]:
    prompts: list[str] = []
    prompt_and_continuations: list[str] = []
    for probe, visuals in zip(probes, visuals_batch, strict=True):
        context = str(probe["question"]).replace("<image>", "")
        prompt, prompt_and_continuation = _format_llava_prompt(
            processor=processor,
            context=context,
            continuation=continuation,
            num_images=len(visuals),
            chat_template=chat_template,
        )
        prompts.append(prompt)
        prompt_and_continuations.append(prompt_and_continuation)

    if debug_forward:
        print(
            f"[RECAP-LLaVADirect] scoring batch={len(probes)} continuation={continuation!r}",
            flush=True,
        )

    model_inputs = _llava_model_inputs(
        processor,
        prompt_and_continuations,
        [len(visuals) for visuals in visuals_batch],
        visuals_batch,
        pixel_cache=pixel_cache,
        torch_module=torch_module,
    )

    prompt_lengths = _llava_prompt_lengths(processor, prompts, [len(visuals) for visuals in visuals_batch])
    model_inputs = _move_inputs(model_inputs, input_device, _model_dtype(model), torch_module)
    labels = model_inputs["input_ids"].clone()
    attention_mask = model_inputs.get("attention_mask")
    if attention_mask is not None:
        labels = labels.masked_fill(attention_mask == 0, -100)
    prompt_lengths = prompt_lengths.to(labels.device)
    for row, prompt_len in enumerate(prompt_lengths.tolist()):
        labels[row, : int(prompt_len)] = -100

    with torch_module.inference_mode():
        outputs = model(**model_inputs)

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
    chat_template: str | None,
    debug_forward: bool,
    torch_module,
) -> tuple[float, bool]:
    context = str(probe["question"]).replace("<image>", "")
    prompt, prompt_and_continuation = _format_llava_prompt(
        processor=processor,
        context=context,
        continuation=continuation,
        num_images=len(visuals),
        chat_template=chat_template,
    )

    if debug_forward:
        print(
            f"[RECAP-LLaVADirect] scoring {probe.get('sample_id')}::{probe.get('probe')} continuation={continuation!r}",
            flush=True,
        )

    if visuals:
        model_inputs = processor(text=[prompt_and_continuation], images=visuals, return_tensors="pt")
        prompt_inputs = None
    else:
        model_inputs = processor(text=[prompt_and_continuation], return_tensors="pt")
        prompt_inputs = None
    prompt_len = int(_llava_prompt_lengths(processor, [prompt], [len(visuals)])[0].item())

    model_inputs = _move_inputs(model_inputs, input_device, _model_dtype(model), torch_module)
    labels = model_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100

    with torch_module.inference_mode():
        outputs = model(**model_inputs, labels=labels)

    logits = outputs["logits"]
    continuation_tokens = model_inputs["input_ids"][:, prompt_len:]
    if continuation_tokens.numel() == 0:
        is_greedy = False
    else:
        greedy_tokens = logits[:, prompt_len - 1 : -1].argmax(dim=-1)
        is_greedy = bool((greedy_tokens == continuation_tokens).all().item())
    return float(outputs["loss"].item()), is_greedy


def _llava_model_inputs(
    processor,
    texts: list[str],
    num_images: list[int],
    visuals_batch: list[list[Image.Image]],
    *,
    pixel_cache: dict[int, Any],
    torch_module,
):
    expanded_texts = [
        _expand_llava_image_tokens_for_model(processor, text, image_count)
        for text, image_count in zip(texts, num_images, strict=True)
    ]
    tokenizer = processor.tokenizer
    old_padding_side = getattr(tokenizer, "padding_side", None)
    tokenizer.padding_side = "right"
    try:
        model_inputs = tokenizer(expanded_texts, return_tensors="pt", padding=True)
    finally:
        if old_padding_side is not None:
            tokenizer.padding_side = old_padding_side

    if visuals_batch and visuals_batch[0]:
        model_inputs["pixel_values"] = _llava_pixel_values(
            processor,
            [visuals[0] for visuals in visuals_batch],
            pixel_cache=pixel_cache,
            torch_module=torch_module,
        )
    return model_inputs


def _expand_llava_image_tokens_for_model(processor, text: str, num_images: int) -> str:
    image_token_count = _llava_image_token_count(processor)
    expanded = text
    for _ in range(num_images):
        expanded = expanded.replace(DEFAULT_IMAGE_TOKEN, DEFAULT_IMAGE_TOKEN * image_token_count, 1)
    return expanded


def _llava_pixel_values(processor, images: list[Image.Image], *, pixel_cache: dict[int, Any], torch_module):
    tensors = []
    for image in images:
        key = id(image)
        if key not in pixel_cache:
            pixel_cache[key] = processor.image_processor(image, return_tensors="pt")["pixel_values"]
        tensors.append(pixel_cache[key])
    return torch_module.cat(tensors, dim=0)


def _llava_prompt_lengths(processor, prompts: list[str], num_images: list[int]):
    tokenizer = processor.tokenizer
    old_padding_side = getattr(tokenizer, "padding_side", None)
    tokenizer.padding_side = "right"
    try:
        tokenized = tokenizer(prompts, return_tensors="pt", padding=True)
    finally:
        if old_padding_side is not None:
            tokenizer.padding_side = old_padding_side
    base_lengths = tokenized["attention_mask"].sum(dim=1)
    extra_image_tokens = [_llava_image_token_count(processor) - 1 for _ in prompts]
    for row, image_count in enumerate(num_images):
        base_lengths[row] += int(image_count) * extra_image_tokens[row]
    return base_lengths


def _llava_image_token_count(processor) -> int:
    token_count = getattr(processor, "num_image_tokens", None)
    if isinstance(token_count, int) and token_count > 0:
        return token_count
    patch_size = getattr(processor, "patch_size", None)
    image_processor = getattr(processor, "image_processor", None)
    size = getattr(image_processor, "size", {}) or {}
    image_size = size.get("shortest_edge") or size.get("height") or size.get("width")
    if patch_size and image_size:
        return int(image_size // patch_size) ** 2
    return 576


def _format_llava_prompt(
    *,
    processor,
    context: str,
    continuation: str,
    num_images: int,
    chat_template: str | None,
) -> tuple[str, str]:
    tokenizer = processor.tokenizer
    if chat_template is not None:
        tokenizer.chat_template = chat_template
        return _format_llava_text_prompt(
            tokenizer=tokenizer,
            context=context,
            continuation=continuation,
            num_images=num_images,
        )

    if hasattr(processor, "apply_chat_template"):
        content: list[dict[str, str]] = [{"type": "image"} for _ in range(num_images)]
        content.append({"type": "text", "text": context})
        prompt_messages = [{"role": "user", "content": content}]
        full_messages = prompt_messages + [{"role": "assistant", "content": [{"type": "text", "text": continuation}]}]
        try:
            prompt = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
            prompt_and_continuation = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
            if num_images == 0 or DEFAULT_IMAGE_TOKEN in prompt_and_continuation:
                return prompt, prompt_and_continuation
        except Exception:
            pass

    if tokenizer.chat_template is None:
        tokenizer.chat_template = VICUNA_CHAT_TEMPLATE
    return _format_llava_text_prompt(
        tokenizer=tokenizer,
        context=context,
        continuation=continuation,
        num_images=num_images,
    )


def _format_llava_text_prompt(*, tokenizer, context: str, continuation: str, num_images: int) -> tuple[str, str]:
    if num_images:
        image_tokens = " ".join([DEFAULT_IMAGE_TOKEN] * num_images)
        context = f"{image_tokens}\n{context}"
    messages = [{"role": "user", "content": context}, {"role": "assistant", "content": continuation}]
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    prompt_and_continuation = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return prompt, prompt_and_continuation


def _load_llava_direct(
    *,
    pretrained: str,
    revision: str,
    device: str,
    device_map: str,
    dtype: str,
    trust_remote_code: bool,
    attn_implementation: str | None,
    torch_module,
):
    from transformers import AutoConfig, AutoProcessor

    model_cls = _resolve_llava_model_class(pretrained, trust_remote_code=trust_remote_code)
    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "torch_dtype": _resolve_dtype(dtype, torch_module),
        "trust_remote_code": trust_remote_code,
    }
    normalized_device_map = str(device_map).lower()
    if normalized_device_map not in {"", "none", "null", "disabled"}:
        model_kwargs["device_map"] = device_map
    if attn_implementation:
        model_kwargs["attn_implementation"] = attn_implementation

    print(f"[RECAP-LLaVADirect] Loading {model_cls.__name__} from {pretrained} with kwargs={model_kwargs}", flush=True)
    model = model_cls.from_pretrained(pretrained, **model_kwargs)
    model.eval()
    if "device_map" not in model_kwargs:
        print(f"[RECAP-LLaVADirect] Moving model to {device}", flush=True)
        model.to(device)

    print("[RECAP-LLaVADirect] Loading processor", flush=True)
    processor = AutoProcessor.from_pretrained(pretrained, revision=revision, trust_remote_code=trust_remote_code)
    _configure_llava_processor(processor, model.config)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    input_device = _resolve_input_device(model, device)
    print(f"[RECAP-LLaVADirect] Input tensors will be moved to {input_device}", flush=True)
    return model, processor, input_device


def _configure_llava_processor(processor, config) -> None:
    vision_config = getattr(config, "vision_config", None)
    patch_size = getattr(vision_config, "patch_size", None)
    if patch_size is not None and getattr(processor, "patch_size", None) is None:
        processor.patch_size = patch_size
    feature_strategy = getattr(config, "vision_feature_select_strategy", None)
    if feature_strategy is not None and getattr(processor, "vision_feature_select_strategy", None) is None:
        processor.vision_feature_select_strategy = feature_strategy
    additional_tokens = getattr(config, "num_additional_image_tokens", None)
    if additional_tokens is not None and getattr(processor, "num_additional_image_tokens", None) is None:
        processor.num_additional_image_tokens = additional_tokens


def _resolve_llava_model_class(pretrained: str, *, trust_remote_code: bool):
    from transformers import AutoConfig
    import transformers

    config = AutoConfig.from_pretrained(pretrained, trust_remote_code=trust_remote_code)
    model_type = str(getattr(config, "model_type", "llava")).lower()
    candidates = {
        "llava": "LlavaForConditionalGeneration",
        "llava_next": "LlavaNextForConditionalGeneration",
        "llava_onevision": "LlavaOnevisionForConditionalGeneration",
    }
    class_name = candidates.get(model_type)
    if class_name:
        model_cls = getattr(transformers, class_name, None)
        if model_cls is not None:
            return model_cls
    fallback = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(transformers, "AutoModelForVision2Seq", None)
    if fallback is not None:
        return fallback
    raise ImportError(f"Could not resolve a LLaVA-compatible model class for model_type={model_type!r}.")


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
