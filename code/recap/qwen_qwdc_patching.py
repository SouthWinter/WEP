"""Activation-patching faithfulness runner for Qwen3-VL QWDC evidence."""

from __future__ import annotations

import random
from typing import Any, Sequence

from tqdm import tqdm

from recap.qwdc import candidate_margins
from recap.qwdc_faithfulness import (
    bbox_visual_slot_groups,
    spatial_visual_slot_groups,
)
from recap.qwen_qwdc_backend import _build_messages, _visual_indices


def run_qwen_qwdc_patching(
    score_records: list[dict[str, Any]],
    *,
    pretrained: str,
    k_values: Sequence[int] = (1, 3, 5),
    random_repeats: int = 3,
    seed: int = 0,
    rank_mode: str = "positive",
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
) -> list[dict[str, Any]]:
    """Compare top-evidence ablations with matched random visual-token ablations."""

    import torch

    from recap.qwen_direct_backend import _load_qwen_direct

    if rank_mode not in {"positive", "negative", "absolute"}:
        raise ValueError("rank_mode must be 'positive', 'negative', or 'absolute'")
    k_values = sorted({int(k) for k in k_values if int(k) > 0})
    if not k_values:
        raise ValueError("At least one positive k value is required")
    if random_repeats < 1:
        raise ValueError("random_repeats must be positive")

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
    outputs = []
    for record_index, record in enumerate(tqdm(score_records, desc="QWDC activation patching")):
        outputs.append(
            _patch_record(
                record,
                model=model,
                processor=processor,
                tokenizer=tokenizer,
                process_vision_info=process_vision_info,
                input_device=input_device,
                k_values=k_values,
                random_repeats=random_repeats,
                rng=random.Random(seed + record_index * 1000003),
                rank_mode=rank_mode,
                system_prompt=system_prompt,
                target_delimiter=target_delimiter,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
            )
        )
    return outputs


def _patch_record(
    record: dict[str, Any],
    *,
    model,
    processor,
    tokenizer,
    process_vision_info,
    input_device,
    k_values: list[int],
    random_repeats: int,
    rng: random.Random,
    rank_mode: str,
    system_prompt: str,
    target_delimiter: str,
    min_pixels: int,
    max_pixels: int,
    strict_images: bool,
) -> dict[str, Any]:
    import torch

    cached_logits = [float(value) for value in record.get("candidate_logits", [])]
    candidates = [str(value) for value in record.get("candidate_labels", [])]
    if len(cached_logits) < 2 or len(candidates) != len(cached_logits):
        raise ValueError(
            f"Record {record.get('sample_id')} needs candidate logits and candidate labels"
        )
    predicted_index = max(range(len(cached_logits)), key=cached_logits.__getitem__)
    evidence, evidence_source = _predicted_visual_evidence(record, predicted_index)
    ranking = _rank_evidence_slots(evidence, rank_mode)

    context = str(record["question"]).replace("<image>", "").strip()
    messages = _build_messages(
        record,
        context=context,
        system_prompt=system_prompt,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        strict_images=strict_images,
    )
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=prompt_text, images=image_inputs, videos=video_inputs, return_tensors="pt").to(input_device)
    active_length = int(inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))[0].sum().item())
    sequence_ids = inputs["input_ids"][0, :active_length].tolist()
    visual_indices = _visual_indices(model, sequence_ids)
    if len(visual_indices) != len(evidence):
        raise ValueError(
            f"Visual token count changed for {record.get('sample_id')}: score={len(evidence)}, patch={len(visual_indices)}"
        )
    candidate_ids = []
    for candidate in candidates:
        ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Candidate {candidate!r} no longer maps to one token")
        candidate_ids.append(int(ids[0]))

    cached_tensor = torch.tensor(cached_logits, dtype=torch.float32)
    baseline_margin = float(candidate_margins(cached_tensor)[predicted_index])
    max_k = min(max(k_values), len(visual_indices))
    random_pool = [slot for slot in range(len(visual_indices)) if slot not in set(ranking[:max_k])]
    if len(random_pool) < max_k:
        random_pool = list(range(len(visual_indices)))

    patching = {}
    for requested_k in k_values:
        k = min(requested_k, len(visual_indices))
        top_slots = ranking[:k]
        top_logits = _patched_candidate_logits(
            model,
            inputs,
            candidate_ids,
            selected_indices=[visual_indices[slot] for slot in top_slots],
            all_visual_indices=visual_indices,
        )
        top_margin = float(candidate_margins(top_logits)[predicted_index])
        random_drops = []
        random_slots_all = []
        for _ in range(random_repeats):
            slots = rng.sample(random_pool, k)
            random_logits = _patched_candidate_logits(
                model,
                inputs,
                candidate_ids,
                selected_indices=[visual_indices[slot] for slot in slots],
                all_visual_indices=visual_indices,
            )
            random_margin = float(candidate_margins(random_logits)[predicted_index])
            random_drops.append(baseline_margin - random_margin)
            random_slots_all.append(slots)
        patching[str(requested_k)] = {
            "effective_k": k,
            "top_visual_slots": top_slots,
            "top_candidate_logits": top_logits.tolist(),
            "top_margin_drop": baseline_margin - top_margin,
            "random_visual_slots": random_slots_all,
            "random_margin_drops": random_drops,
            "random_margin_drop_mean": sum(random_drops) / len(random_drops),
        }

    return {
        "sample_id": str(record.get("sample_id", "")),
        "dataset": record.get("dataset", ""),
        "relation": record.get("base_relation", record.get("relation", "")),
        "correct": bool(record.get("correct", False)),
        "target_answer": record.get("target_answer", ""),
        "pred_answer": record.get("pred_answer", candidates[predicted_index]),
        "candidate_labels": candidates,
        "baseline_candidate_logits": cached_logits,
        "baseline_margin": baseline_margin,
        "rank_mode": rank_mode,
        "evidence_source": evidence_source,
        "random_repeats": random_repeats,
        "patching": patching,
    }


def _predicted_visual_evidence(record: dict[str, Any], predicted_index: int) -> tuple[list[float], str]:
    """Return visual-token evidence for the predicted candidate.

    Older patching runs stored the final candidate-by-token evidence matrix as
    ``qwdc_normalized_visual_evidence``.  Newer route-scoring runs may only
    store per-layer evidence plus candidate-specific gates; for patching we use
    the gated layer sum as the token ranking signal.
    """

    evidence_maps = record.get("qwdc_normalized_visual_evidence")
    if evidence_maps and predicted_index < len(evidence_maps):
        return [float(value) for value in evidence_maps[predicted_index]], "normalized_visual_evidence"

    per_layer = record.get("qwdc_per_layer_normalized_visual_evidence")
    if not per_layer:
        raise ValueError(
            f"Record {record.get('sample_id')} needs qwdc_normalized_visual_evidence "
            "or qwdc_per_layer_normalized_visual_evidence"
        )
    first_layer = per_layer[0]
    if predicted_index >= len(first_layer):
        raise ValueError(f"Predicted index {predicted_index} is missing from per-layer evidence")
    token_count = len(first_layer[predicted_index])
    evidence = [0.0] * token_count
    gates = record.get("qwdc_layer_gates") or []
    candidate_gates = gates[predicted_index] if predicted_index < len(gates) else []
    for layer_pos, layer_values in enumerate(per_layer):
        if predicted_index >= len(layer_values):
            continue
        weight = float(candidate_gates[layer_pos]) if layer_pos < len(candidate_gates) else 1.0
        for slot, value in enumerate(layer_values[predicted_index]):
            evidence[slot] += weight * float(value)
    return evidence, "gated_per_layer_visual_evidence"


def _rank_evidence_slots(
    evidence: Sequence[float], rank_mode: str, *, pool: Sequence[int] | None = None
) -> list[int]:
    slots = list(range(len(evidence))) if pool is None else list(pool)
    if rank_mode == "positive" and any(float(evidence[index]) > 0.0 for index in slots):
        return sorted(slots, key=lambda index: float(evidence[index]), reverse=True)
    if rank_mode == "negative" and any(float(evidence[index]) < 0.0 for index in slots):
        return sorted(slots, key=lambda index: float(evidence[index]))
    return sorted(slots, key=lambda index: abs(float(evidence[index])), reverse=True)


def _patched_candidate_logits(
    model,
    inputs,
    candidate_ids,
    *,
    selected_indices,
    all_visual_indices,
    layer_indices: Sequence[int] | None = None,
):
    import torch

    language_model = getattr(getattr(model, "model", model), "language_model", None)
    if language_model is None:
        language_model = getattr(model, "language_model", None)
    if language_model is None:
        raise TypeError("Could not locate Qwen language model for activation patching")
    selected = list(selected_indices)
    remaining = [index for index in all_visual_indices if index not in set(selected)]
    handles = []

    def patch_hook(_module, args, kwargs):
        hidden = args[0]
        patched = hidden.clone()
        selected_tensor = torch.tensor(selected, dtype=torch.long, device=hidden.device)
        if remaining:
            remaining_tensor = torch.tensor(remaining, dtype=torch.long, device=hidden.device)
            replacement = hidden.index_select(1, remaining_tensor).mean(dim=1, keepdim=True)
        else:
            replacement = torch.zeros_like(hidden[:, :1])
        patched[:, selected_tensor, :] = replacement.expand(-1, len(selected), -1)
        return (patched, *args[1:]), kwargs

    try:
        layers = list(language_model.layers)
        if layer_indices is None:
            selected_layers = layers
        else:
            normalized = [
                index if index >= 0 else len(layers) + index
                for index in layer_indices
            ]
            if any(index < 0 or index >= len(layers) for index in normalized):
                raise ValueError(f"Invalid patch layer indices: {list(layer_indices)}")
            selected_layers = [layers[index] for index in normalized]
        for layer in selected_layers:
            handles.append(layer.register_forward_pre_hook(patch_hook, with_kwargs=True))
        with torch.inference_mode():
            output = model(**inputs, use_cache=False, logits_to_keep=1)
        return output.logits[0, -1, candidate_ids].float().detach().cpu()
    finally:
        for handle in handles:
            handle.remove()



def run_qwen_qwdc_bbox_patching(
    score_records: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    *,
    pretrained: str,
    k_values: Sequence[int] = (5,),
    random_repeats: int = 3,
    seed: int = 0,
    rank_mode: str = "positive",
    overlap_threshold: float = 0.5,
    disjoint_controls: bool = True,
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
) -> list[dict[str, Any]]:
    """Run a 2x2 entity/background by top/random activation-patching audit."""

    import torch

    from recap.qwen_direct_backend import _load_qwen_direct

    if rank_mode not in {"positive", "negative", "absolute"}:
        raise ValueError("rank_mode must be 'positive', 'negative', or 'absolute'")
    k_values = sorted({int(k) for k in k_values if int(k) > 0})
    if not k_values:
        raise ValueError("At least one positive k value is required")
    if random_repeats < 1:
        raise ValueError("random_repeats must be positive")

    annotation_by_id = {
        str(item.get("sample_id", item.get("id", ""))): item for item in annotations
    }
    required_pool_size = max(k_values) * (2 if disjoint_controls else 1)
    prepared = []
    skipped = 0
    for record in score_records:
        annotation = annotation_by_id.get(str(record.get("sample_id", "")))
        if annotation is None:
            skipped += 1
            continue
        try:
            groups = bbox_visual_slot_groups(
                record, annotation, overlap_threshold=overlap_threshold
            )
        except (ValueError, FileNotFoundError, OSError):
            skipped += 1
            continue
        if min(len(groups["entity"]), len(groups["background"])) < required_pool_size:
            skipped += 1
            continue
        prepared.append((record, groups))
    print(
        f"BBox patching: {len(prepared)} usable records, {skipped} skipped "
        f"(required pool size={required_pool_size})"
    )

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
    outputs = []
    for record_index, (record, groups) in enumerate(
        tqdm(prepared, desc="QWDC bbox activation patching")
    ):
        outputs.append(
            _patch_bbox_record(
                record,
                groups=groups,
                model=model,
                processor=processor,
                tokenizer=tokenizer,
                process_vision_info=process_vision_info,
                input_device=input_device,
                k_values=k_values,
                random_repeats=random_repeats,
                rng=random.Random(seed + record_index * 1000003),
                rank_mode=rank_mode,
                overlap_threshold=overlap_threshold,
                system_prompt=system_prompt,
                target_delimiter=target_delimiter,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
            )
        )
    return outputs


def _patch_bbox_record(
    record: dict[str, Any],
    *,
    groups: dict[str, list[int]],
    model,
    processor,
    tokenizer,
    process_vision_info,
    input_device,
    k_values: list[int],
    random_repeats: int,
    rng: random.Random,
    rank_mode: str,
    overlap_threshold: float,
    system_prompt: str,
    target_delimiter: str,
    min_pixels: int,
    max_pixels: int,
    strict_images: bool,
) -> dict[str, Any]:
    import torch

    evidence_maps = record.get("qwdc_normalized_visual_evidence") or []
    cached_logits = [float(value) for value in record.get("candidate_logits", [])]
    candidates = [str(value) for value in record.get("candidate_labels", [])]
    if not evidence_maps or len(cached_logits) < 2 or len(candidates) != len(cached_logits):
        raise ValueError(
            f"Record {record.get('sample_id')} needs token maps, candidate logits, and labels"
        )
    predicted_index = max(range(len(cached_logits)), key=cached_logits.__getitem__)
    evidence = [float(value) for value in evidence_maps[predicted_index]]

    def rank(pool: list[int]) -> list[int]:
        return _rank_evidence_slots(evidence, rank_mode, pool=pool)

    entity_ranking = rank(groups["entity"])
    background_ranking = rank(groups["background"])
    global_ranking = rank(list(range(len(evidence))))

    context = str(record["question"]).replace("<image>", "").strip()
    messages = _build_messages(
        record,
        context=context,
        system_prompt=system_prompt,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        strict_images=strict_images,
    )
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=prompt_text, images=image_inputs, videos=video_inputs, return_tensors="pt"
    ).to(input_device)
    active_length = int(
        inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))[0].sum().item()
    )
    sequence_ids = inputs["input_ids"][0, :active_length].tolist()
    visual_indices = _visual_indices(model, sequence_ids)
    if len(visual_indices) != len(evidence):
        raise ValueError(
            f"Visual token count changed for {record.get('sample_id')}: "
            f"score={len(evidence)}, patch={len(visual_indices)}"
        )

    candidate_ids = []
    for candidate in candidates:
        ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Candidate {candidate!r} no longer maps to one token")
        candidate_ids.append(int(ids[0]))
    baseline_margin = float(
        candidate_margins(torch.tensor(cached_logits, dtype=torch.float32))[predicted_index]
    )

    def patch_slots(slots: list[int]) -> tuple[list[float], float]:
        logits = _patched_candidate_logits(
            model,
            inputs,
            candidate_ids,
            selected_indices=[visual_indices[slot] for slot in slots],
            all_visual_indices=visual_indices,
        )
        margin = float(candidate_margins(logits)[predicted_index])
        return logits.tolist(), baseline_margin - margin

    patching = {}
    entity_set = set(groups["entity"])
    for k in k_values:
        entity_top = entity_ranking[:k]
        background_top = background_ranking[:k]
        entity_top_logits, entity_top_drop = patch_slots(entity_top)
        background_top_logits, background_top_drop = patch_slots(background_top)
        entity_control_pool = [slot for slot in groups["entity"] if slot not in set(entity_top)]
        background_control_pool = [
            slot for slot in groups["background"] if slot not in set(background_top)
        ]
        entity_random_slots = []
        background_random_slots = []
        entity_random_drops = []
        background_random_drops = []
        for _ in range(random_repeats):
            entity_random = rng.sample(entity_control_pool, k)
            background_random = rng.sample(background_control_pool, k)
            _, entity_random_drop = patch_slots(entity_random)
            _, background_random_drop = patch_slots(background_random)
            entity_random_slots.append(entity_random)
            background_random_slots.append(background_random)
            entity_random_drops.append(entity_random_drop)
            background_random_drops.append(background_random_drop)
        patching[str(k)] = {
            "effective_k": k,
            "global_top_entity_fraction": sum(
                slot in entity_set for slot in global_ranking[:k]
            ) / k,
            "entity_top_visual_slots": entity_top,
            "entity_top_candidate_logits": entity_top_logits,
            "entity_top_margin_drop": entity_top_drop,
            "entity_random_visual_slots": entity_random_slots,
            "entity_random_margin_drops": entity_random_drops,
            "entity_random_margin_drop_mean": sum(entity_random_drops)
            / len(entity_random_drops),
            "background_top_visual_slots": background_top,
            "background_top_candidate_logits": background_top_logits,
            "background_top_margin_drop": background_top_drop,
            "background_random_visual_slots": background_random_slots,
            "background_random_margin_drops": background_random_drops,
            "background_random_margin_drop_mean": sum(background_random_drops)
            / len(background_random_drops),
        }

    return {
        "sample_id": str(record.get("sample_id", "")),
        "dataset": record.get("dataset", ""),
        "relation": record.get("base_relation", record.get("relation", "")),
        "correct": bool(record.get("correct", False)),
        "target_answer": record.get("target_answer", ""),
        "pred_answer": record.get("pred_answer", candidates[predicted_index]),
        "candidate_labels": candidates,
        "baseline_candidate_logits": cached_logits,
        "baseline_margin": baseline_margin,
        "rank_mode": rank_mode,
        "random_repeats": random_repeats,
        "bbox_overlap_threshold": overlap_threshold,
        "subject_pool_size": len(groups["subject"]),
        "object_pool_size": len(groups["object"]),
        "entity_pool_size": len(groups["entity"]),
        "background_pool_size": len(groups["background"]),
        "bbox_patching": patching,
    }



def run_qwen_qwdc_spatial_patching(
    score_records: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    *,
    pretrained: str,
    k_values: Sequence[int] = (5,),
    random_repeats: int = 3,
    seed: int = 0,
    rank_mode: str = "positive",
    overlap_threshold: float = 0.5,
    disjoint_controls: bool = True,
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
) -> list[dict[str, Any]]:
    """Patch entity, line-proximal context, and far-background token zones."""

    import torch

    from recap.qwen_direct_backend import _load_qwen_direct

    if rank_mode not in {"positive", "negative", "absolute"}:
        raise ValueError("rank_mode must be 'positive', 'negative', or 'absolute'")
    k_values = sorted({int(k) for k in k_values if int(k) > 0})
    if not k_values:
        raise ValueError("At least one positive k value is required")
    if random_repeats < 1:
        raise ValueError("random_repeats must be positive")

    zone_names = ("entity", "context", "far_background")
    annotation_by_id = {
        str(item.get("sample_id", item.get("id", ""))): item for item in annotations
    }
    required_pool_size = max(k_values) * (2 if disjoint_controls else 1)
    prepared = []
    skipped = 0
    for record in score_records:
        annotation = annotation_by_id.get(str(record.get("sample_id", "")))
        if annotation is None:
            skipped += 1
            continue
        try:
            groups = spatial_visual_slot_groups(
                record, annotation, overlap_threshold=overlap_threshold
            )
        except (ValueError, FileNotFoundError, OSError):
            skipped += 1
            continue
        if min(len(groups[name]) for name in zone_names) < required_pool_size:
            skipped += 1
            continue
        prepared.append((record, groups))
    print(
        f"Spatial patching: {len(prepared)} usable records, {skipped} skipped "
        f"(required pool size={required_pool_size})"
    )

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
    outputs = []
    for record_index, (record, groups) in enumerate(
        tqdm(prepared, desc="QWDC spatial activation patching")
    ):
        outputs.append(
            _patch_zoned_record(
                record,
                groups=groups,
                zone_names=zone_names,
                output_field="spatial_patching",
                model=model,
                processor=processor,
                tokenizer=tokenizer,
                process_vision_info=process_vision_info,
                input_device=input_device,
                k_values=k_values,
                random_repeats=random_repeats,
                rng=random.Random(seed + record_index * 1000003),
                rank_mode=rank_mode,
                overlap_threshold=overlap_threshold,
                system_prompt=system_prompt,
                target_delimiter=target_delimiter,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
            )
        )
    return outputs


def _patch_zoned_record(
    record: dict[str, Any],
    *,
    groups: dict[str, list[int]],
    zone_names: Sequence[str],
    output_field: str,
    model,
    processor,
    tokenizer,
    process_vision_info,
    input_device,
    k_values: list[int],
    random_repeats: int,
    rng: random.Random,
    rank_mode: str,
    overlap_threshold: float,
    system_prompt: str,
    target_delimiter: str,
    min_pixels: int,
    max_pixels: int,
    strict_images: bool,
) -> dict[str, Any]:
    import torch

    evidence_maps = record.get("qwdc_normalized_visual_evidence") or []
    cached_logits = [float(value) for value in record.get("candidate_logits", [])]
    candidates = [str(value) for value in record.get("candidate_labels", [])]
    if not evidence_maps or len(cached_logits) < 2 or len(candidates) != len(cached_logits):
        raise ValueError(
            f"Record {record.get('sample_id')} needs token maps, candidate logits, and labels"
        )
    predicted_index = max(range(len(cached_logits)), key=cached_logits.__getitem__)
    evidence = [float(value) for value in evidence_maps[predicted_index]]

    def rank(pool: Sequence[int]) -> list[int]:
        return _rank_evidence_slots(evidence, rank_mode, pool=pool)

    rankings = {name: rank(groups[name]) for name in zone_names}
    global_ranking = rank(list(range(len(evidence))))

    context = str(record["question"]).replace("<image>", "").strip()
    messages = _build_messages(
        record,
        context=context,
        system_prompt=system_prompt,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        strict_images=strict_images,
    )
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=prompt_text, images=image_inputs, videos=video_inputs, return_tensors="pt"
    ).to(input_device)
    active_length = int(
        inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))[0].sum().item()
    )
    sequence_ids = inputs["input_ids"][0, :active_length].tolist()
    visual_indices = _visual_indices(model, sequence_ids)
    if len(visual_indices) != len(evidence):
        raise ValueError(
            f"Visual token count changed for {record.get('sample_id')}: "
            f"score={len(evidence)}, patch={len(visual_indices)}"
        )

    candidate_ids = []
    for candidate in candidates:
        ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Candidate {candidate!r} no longer maps to one token")
        candidate_ids.append(int(ids[0]))
    baseline_margin = float(
        candidate_margins(torch.tensor(cached_logits, dtype=torch.float32))[predicted_index]
    )

    def patch_slots(slots: list[int]) -> tuple[list[float], float]:
        logits = _patched_candidate_logits(
            model,
            inputs,
            candidate_ids,
            selected_indices=[visual_indices[slot] for slot in slots],
            all_visual_indices=visual_indices,
        )
        margin = float(candidate_margins(logits)[predicted_index])
        return logits.tolist(), baseline_margin - margin

    patching = {}
    zone_sets = {name: set(groups[name]) for name in zone_names}
    for k in k_values:
        row: dict[str, Any] = {"effective_k": k}
        for name in zone_names:
            row[f"global_top_{name}_fraction"] = sum(
                slot in zone_sets[name] for slot in global_ranking[:k]
            ) / k
            top = rankings[name][:k]
            top_logits, top_drop = patch_slots(top)
            control_pool = [slot for slot in groups[name] if slot not in set(top)]
            if len(control_pool) < k:
                control_pool = list(groups[name])
            random_slots = []
            random_drops = []
            for _ in range(random_repeats):
                selected = rng.sample(control_pool, k)
                _, random_drop = patch_slots(selected)
                random_slots.append(selected)
                random_drops.append(random_drop)
            row.update(
                {
                    f"{name}_top_visual_slots": top,
                    f"{name}_top_candidate_logits": top_logits,
                    f"{name}_top_margin_drop": top_drop,
                    f"{name}_random_visual_slots": random_slots,
                    f"{name}_random_margin_drops": random_drops,
                    f"{name}_random_margin_drop_mean": sum(random_drops)
                    / len(random_drops),
                }
            )
        patching[str(k)] = row

    output = {
        "sample_id": str(record.get("sample_id", "")),
        "dataset": record.get("dataset", ""),
        "relation": record.get("base_relation", record.get("relation", "")),
        "correct": bool(record.get("correct", False)),
        "target_answer": record.get("target_answer", ""),
        "pred_answer": record.get("pred_answer", candidates[predicted_index]),
        "candidate_labels": candidates,
        "baseline_candidate_logits": cached_logits,
        "baseline_margin": baseline_margin,
        "rank_mode": rank_mode,
        "random_repeats": random_repeats,
        "bbox_overlap_threshold": overlap_threshold,
        output_field: patching,
    }
    output.update({f"{name}_pool_size": len(groups[name]) for name in zone_names})
    return output



def run_qwen_qwdc_layerwise_spatial_patching(
    score_records: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    *,
    pretrained: str,
    layer_indices: Sequence[int] = (0, 12, 24, 30, 35),
    k_values: Sequence[int] = (5,),
    random_repeats: int = 1,
    seed: int = 0,
    rank_mode: str = "positive",
    overlap_threshold: float = 0.5,
    disjoint_controls: bool = True,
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
) -> list[dict[str, Any]]:
    """Sweep single-layer interventions over the three spatial token zones."""

    import torch

    from recap.qwen_direct_backend import _load_qwen_direct

    if rank_mode not in {"positive", "negative", "absolute"}:
        raise ValueError("rank_mode must be 'positive', 'negative', or 'absolute'")
    k_values = sorted({int(k) for k in k_values if int(k) > 0})
    if not k_values:
        raise ValueError("At least one positive k value is required")
    if random_repeats < 1:
        raise ValueError("random_repeats must be positive")

    zone_names = ("entity", "context", "far_background")
    annotation_by_id = {
        str(item.get("sample_id", item.get("id", ""))): item for item in annotations
    }
    required_pool_size = max(k_values) * (2 if disjoint_controls else 1)
    prepared = []
    skipped = 0
    for record in score_records:
        annotation = annotation_by_id.get(str(record.get("sample_id", "")))
        if annotation is None:
            skipped += 1
            continue
        try:
            groups = spatial_visual_slot_groups(
                record, annotation, overlap_threshold=overlap_threshold
            )
        except (ValueError, FileNotFoundError, OSError):
            skipped += 1
            continue
        if min(len(groups[name]) for name in zone_names) < required_pool_size:
            skipped += 1
            continue
        prepared.append((record, groups))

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
    language_model = getattr(getattr(model, "model", model), "language_model", None)
    if language_model is None:
        language_model = getattr(model, "language_model", None)
    if language_model is None:
        raise TypeError("Could not locate Qwen language model for layer sweep")
    num_layers = len(language_model.layers)
    normalized_layers = sorted(
        {
            int(index) if int(index) >= 0 else num_layers + int(index)
            for index in layer_indices
        }
    )
    if any(index < 0 or index >= num_layers for index in normalized_layers):
        raise ValueError(
            f"Layer sweep indices {list(layer_indices)} are invalid for {num_layers} layers"
        )
    print(
        f"Layer-wise spatial patching: {len(prepared)} usable records, {skipped} skipped; "
        f"layers={normalized_layers}, required pool size={required_pool_size}"
    )

    outputs = []
    for record_index, (record, groups) in enumerate(
        tqdm(prepared, desc="QWDC layer-wise spatial patching")
    ):
        outputs.append(
            _patch_layerwise_spatial_record(
                record,
                groups=groups,
                layer_indices=normalized_layers,
                zone_names=zone_names,
                model=model,
                processor=processor,
                tokenizer=tokenizer,
                process_vision_info=process_vision_info,
                input_device=input_device,
                k_values=k_values,
                random_repeats=random_repeats,
                rng=random.Random(seed + record_index * 1000003),
                rank_mode=rank_mode,
                overlap_threshold=overlap_threshold,
                system_prompt=system_prompt,
                target_delimiter=target_delimiter,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
            )
        )
    return outputs


def _patch_layerwise_spatial_record(
    record: dict[str, Any],
    *,
    groups: dict[str, list[int]],
    layer_indices: Sequence[int],
    zone_names: Sequence[str],
    model,
    processor,
    tokenizer,
    process_vision_info,
    input_device,
    k_values: list[int],
    random_repeats: int,
    rng: random.Random,
    rank_mode: str,
    overlap_threshold: float,
    system_prompt: str,
    target_delimiter: str,
    min_pixels: int,
    max_pixels: int,
    strict_images: bool,
) -> dict[str, Any]:
    import torch

    evidence_maps = record.get("qwdc_normalized_visual_evidence") or []
    cached_logits = [float(value) for value in record.get("candidate_logits", [])]
    candidates = [str(value) for value in record.get("candidate_labels", [])]
    if not evidence_maps or len(cached_logits) < 2 or len(candidates) != len(cached_logits):
        raise ValueError(
            f"Record {record.get('sample_id')} needs token maps, candidate logits, and labels"
        )
    predicted_index = max(range(len(cached_logits)), key=cached_logits.__getitem__)
    evidence = [float(value) for value in evidence_maps[predicted_index]]

    def rank(pool: Sequence[int]) -> list[int]:
        return _rank_evidence_slots(evidence, rank_mode, pool=pool)

    rankings = {name: rank(groups[name]) for name in zone_names}
    global_ranking = rank(list(range(len(evidence))))
    context = str(record["question"]).replace("<image>", "").strip()
    messages = _build_messages(
        record,
        context=context,
        system_prompt=system_prompt,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        strict_images=strict_images,
    )
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=prompt_text, images=image_inputs, videos=video_inputs, return_tensors="pt"
    ).to(input_device)
    active_length = int(
        inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))[0].sum().item()
    )
    sequence_ids = inputs["input_ids"][0, :active_length].tolist()
    visual_indices = _visual_indices(model, sequence_ids)
    if len(visual_indices) != len(evidence):
        raise ValueError(
            f"Visual token count changed for {record.get('sample_id')}: "
            f"score={len(evidence)}, patch={len(visual_indices)}"
        )

    candidate_ids = []
    for candidate in candidates:
        ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Candidate {candidate!r} no longer maps to one token")
        candidate_ids.append(int(ids[0]))
    baseline_margin = float(
        candidate_margins(torch.tensor(cached_logits, dtype=torch.float32))[predicted_index]
    )

    def patch_slots(slots: list[int], layer_index: int) -> tuple[list[float], float]:
        logits = _patched_candidate_logits(
            model,
            inputs,
            candidate_ids,
            selected_indices=[visual_indices[slot] for slot in slots],
            all_visual_indices=visual_indices,
            layer_indices=[layer_index],
        )
        margin = float(candidate_margins(logits)[predicted_index])
        return logits.tolist(), baseline_margin - margin

    plans: dict[str, dict[str, dict[str, Any]]] = {}
    zone_sets = {name: set(groups[name]) for name in zone_names}
    for k in k_values:
        plans[str(k)] = {}
        for name in zone_names:
            top = rankings[name][:k]
            control_pool = [slot for slot in groups[name] if slot not in set(top)]
            if len(control_pool) < k:
                control_pool = list(groups[name])
            plans[str(k)][name] = {
                "top": top,
                "random": [
                    rng.sample(control_pool, k) for _ in range(random_repeats)
                ],
                "global_top_fraction": sum(
                    slot in zone_sets[name] for slot in global_ranking[:k]
                )
                / k,
            }

    layerwise = {}
    for layer_index in layer_indices:
        layer_rows = {}
        for k in k_values:
            row: dict[str, Any] = {"effective_k": k}
            for name in zone_names:
                plan = plans[str(k)][name]
                top_logits, top_drop = patch_slots(plan["top"], layer_index)
                random_drops = [
                    patch_slots(slots, layer_index)[1]
                    for slots in plan["random"]
                ]
                row.update(
                    {
                        f"global_top_{name}_fraction": plan[
                            "global_top_fraction"
                        ],
                        f"{name}_top_visual_slots": plan["top"],
                        f"{name}_top_candidate_logits": top_logits,
                        f"{name}_top_margin_drop": top_drop,
                        f"{name}_random_visual_slots": plan["random"],
                        f"{name}_random_margin_drops": random_drops,
                        f"{name}_random_margin_drop_mean": sum(random_drops)
                        / len(random_drops),
                    }
                )
            layer_rows[str(k)] = row
        layerwise[str(layer_index)] = layer_rows

    output = {
        "sample_id": str(record.get("sample_id", "")),
        "dataset": record.get("dataset", ""),
        "relation": record.get("base_relation", record.get("relation", "")),
        "correct": bool(record.get("correct", False)),
        "target_answer": record.get("target_answer", ""),
        "pred_answer": record.get("pred_answer", candidates[predicted_index]),
        "candidate_labels": candidates,
        "baseline_candidate_logits": cached_logits,
        "baseline_margin": baseline_margin,
        "rank_mode": rank_mode,
        "random_repeats": random_repeats,
        "bbox_overlap_threshold": overlap_threshold,
        "patch_layer_indices": list(layer_indices),
        "layerwise_spatial_patching": layerwise,
    }
    output.update({f"{name}_pool_size": len(groups[name]) for name in zone_names})
    return output
