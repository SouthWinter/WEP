"""Matched-layer activation patching for per-layer QWDC evidence."""

from __future__ import annotations

import random
from typing import Any, Sequence

from tqdm import tqdm

from recap.qwdc import candidate_margins
from recap.qwen_qwdc_backend import _build_messages, _visual_indices
from recap.qwen_qwdc_patching import _patched_candidate_logits


def _value_patched_candidate_logits(
    model,
    inputs,
    candidate_ids,
    *,
    selected_indices,
    all_visual_indices,
    layer_index: int,
):
    """Replace selected V projections while leaving Q, K, and attention fixed."""

    import torch

    language_model = getattr(getattr(model, "model", model), "language_model", None)
    if language_model is None:
        language_model = getattr(model, "language_model", None)
    if language_model is None:
        raise TypeError("Could not locate Qwen language model for value patching")
    layers = list(language_model.layers)
    normalized_layer = layer_index if layer_index >= 0 else len(layers) + layer_index
    if normalized_layer < 0 or normalized_layer >= len(layers):
        raise ValueError(f"Invalid value patch layer index: {layer_index}")
    selected = list(selected_indices)
    selected_set = set(selected)
    remaining = [index for index in all_visual_indices if index not in selected_set]

    def patch_value(_module, _args, output):
        patched = output.clone()
        selected_tensor = torch.tensor(selected, dtype=torch.long, device=output.device)
        if remaining:
            remaining_tensor = torch.tensor(
                remaining, dtype=torch.long, device=output.device
            )
            replacement = output.index_select(1, remaining_tensor).mean(
                dim=1, keepdim=True
            )
        else:
            replacement = torch.zeros_like(output[:, :1])
        patched[:, selected_tensor, :] = replacement.expand(-1, len(selected), -1)
        return patched

    handle = layers[normalized_layer].self_attn.v_proj.register_forward_hook(
        patch_value
    )
    try:
        with torch.inference_mode():
            output = model(**inputs, use_cache=False, logits_to_keep=1)
        return output.logits[0, -1, candidate_ids].float().detach().cpu()
    finally:
        handle.remove()

def run_qwen_qwdc_matched_layer_patching(
    score_records: list[dict[str, Any]],
    *,
    pretrained: str,
    layer_indices: Sequence[int] | None = None,
    k_values: Sequence[int] = (5,),
    random_repeats: int = 1,
    seed: int = 0,
    rank_mode: str = "positive",
    intervention_mode: str = "value",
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
    """Rank with layer-l evidence and patch only layer l."""

    import torch
    if intervention_mode not in {"hidden", "value"}:
        raise ValueError("intervention_mode must be 'hidden' or 'value'")

    from recap.qwen_direct_backend import _load_qwen_direct

    if rank_mode not in {"positive", "absolute"}:
        raise ValueError("rank_mode must be 'positive' or 'absolute'")
    k_values = sorted({int(k) for k in k_values if int(k) > 0})
    if not k_values:
        raise ValueError("At least one positive k value is required")
    if random_repeats < 1:
        raise ValueError("random_repeats must be positive")
    if not score_records:
        raise ValueError("Matched-layer patching received zero score records")
    missing_maps = [
        str(record.get("sample_id", ""))
        for record in score_records
        if not record.get("qwdc_per_layer_normalized_visual_evidence")
    ]
    if missing_maps:
        preview = ", ".join(missing_maps[:3])
        raise ValueError(
            "Matched-layer patching requires newly generated scores with "
            f"qwdc_per_layer_normalized_visual_evidence; missing for {preview}"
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
    language_model = getattr(getattr(model, "model", model), "language_model", None)
    if language_model is None:
        language_model = getattr(model, "language_model", None)
    if language_model is None:
        raise TypeError("Could not locate Qwen language model for matched-layer patching")
    num_layers = len(language_model.layers)
    requested = (
        list(layer_indices)
        if layer_indices is not None
        else list(score_records[0].get("qwdc_layer_indices", []))
    )
    normalized_layers = sorted(
        {
            int(index) if int(index) >= 0 else num_layers + int(index)
            for index in requested
        }
    )
    if any(index < 0 or index >= num_layers for index in normalized_layers):
        raise ValueError(f"Invalid matched layer indices: {requested}")
    if not normalized_layers:
        raise ValueError("At least one matched layer index is required")

    print(
        f"Matched-layer patching: {len(score_records)} records; "
        f"layers={normalized_layers}, k={k_values}, mode={intervention_mode}"
    )
    outputs = []
    for record_index, record in enumerate(
        tqdm(score_records, desc="QWDC matched-layer patching")
    ):
        outputs.append(
            _patch_matched_layer_record(
                record,
                layer_indices=normalized_layers,
                model=model,
                processor=processor,
                tokenizer=tokenizer,
                process_vision_info=process_vision_info,
                input_device=input_device,
                k_values=k_values,
                random_repeats=random_repeats,
                rng=random.Random(seed + record_index * 1000003),
                rank_mode=rank_mode,
                intervention_mode=intervention_mode,
                system_prompt=system_prompt,
                target_delimiter=target_delimiter,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                strict_images=strict_images,
            )
        )
    return outputs


def _patch_matched_layer_record(
    record: dict[str, Any],
    *,
    layer_indices: Sequence[int],
    model,
    processor,
    tokenizer,
    process_vision_info,
    input_device,
    k_values: list[int],
    random_repeats: int,
    rng: random.Random,
    rank_mode: str,
    intervention_mode: str,
    system_prompt: str,
    target_delimiter: str,
    min_pixels: int,
    max_pixels: int,
    strict_images: bool,
) -> dict[str, Any]:
    import torch

    per_layer_maps = record.get("qwdc_per_layer_normalized_visual_evidence") or []
    stored_layers = [int(value) for value in record.get("qwdc_layer_indices", [])]
    cached_logits = [float(value) for value in record.get("candidate_logits", [])]
    candidates = [str(value) for value in record.get("candidate_labels", [])]
    if len(per_layer_maps) != len(stored_layers):
        raise ValueError(
            f"Record {record.get('sample_id')} has mismatched layer maps and indices"
        )
    if len(cached_logits) < 2 or len(candidates) != len(cached_logits):
        raise ValueError(
            f"Record {record.get('sample_id')} needs candidate logits and labels"
        )
    layer_positions = {layer: position for position, layer in enumerate(stored_layers)}
    missing_layers = [layer for layer in layer_indices if layer not in layer_positions]
    if missing_layers:
        raise ValueError(
            f"Record {record.get('sample_id')} has no evidence for layers {missing_layers}; "
            f"stored layers are {stored_layers}"
        )
    predicted_index = max(range(len(cached_logits)), key=cached_logits.__getitem__)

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

    candidate_ids = []
    for candidate in candidates:
        ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Candidate {candidate!r} no longer maps to one token")
        candidate_ids.append(int(ids[0]))
    baseline_margin = float(
        candidate_margins(torch.tensor(cached_logits, dtype=torch.float32))[predicted_index]
    )
    layer_gates = record.get("qwdc_layer_gates") or []
    max_k = max(k_values)
    matched = {}

    def patch_slots(slots: list[int], layer_index: int):
        selected_indices = [visual_indices[slot] for slot in slots]
        if intervention_mode == "value":
            return _value_patched_candidate_logits(
                model,
                inputs,
                candidate_ids,
                selected_indices=selected_indices,
                all_visual_indices=visual_indices,
                layer_index=layer_index,
            )
        return _patched_candidate_logits(
            model,
            inputs,
            candidate_ids,
            selected_indices=selected_indices,
            all_visual_indices=visual_indices,
            layer_indices=[layer_index],
        )

    for layer_index in layer_indices:
        position = layer_positions[layer_index]
        evidence = [
            float(value) for value in per_layer_maps[position][predicted_index]
        ]
        if len(evidence) != len(visual_indices):
            raise ValueError(
                f"Visual token count changed for {record.get('sample_id')} at layer "
                f"{layer_index}: score={len(evidence)}, patch={len(visual_indices)}"
            )
        if rank_mode == "positive" and any(value > 0.0 for value in evidence):
            support_ranking = sorted(
                range(len(evidence)), key=lambda index: evidence[index], reverse=True
            )
        else:
            support_ranking = sorted(
                range(len(evidence)), key=lambda index: abs(evidence[index]), reverse=True
            )
        contradiction_ranking = sorted(range(len(evidence)), key=evidence.__getitem__)
        exclusion = set(support_ranking[:max_k]) | set(contradiction_ranking[:max_k])
        random_pool = [slot for slot in range(len(evidence)) if slot not in exclusion]
        layer_rows = {}
        for requested_k in k_values:
            k = min(requested_k, len(evidence))
            top_slots = support_ranking[:k]
            contradiction_slots = contradiction_ranking[:k]
            top_logits = patch_slots(top_slots, layer_index)
            top_margin = float(candidate_margins(top_logits)[predicted_index])
            contradiction_logits = patch_slots(contradiction_slots, layer_index)
            contradiction_margin = float(
                candidate_margins(contradiction_logits)[predicted_index]
            )
            pool = random_pool if len(random_pool) >= k else list(range(len(evidence)))
            random_slots = []
            random_drops = []
            for _ in range(random_repeats):
                slots = rng.sample(pool, k)
                random_logits = patch_slots(slots, layer_index)
                random_margin = float(candidate_margins(random_logits)[predicted_index])
                random_slots.append(slots)
                random_drops.append(baseline_margin - random_margin)
            gate = None
            if predicted_index < len(layer_gates) and position < len(layer_gates[predicted_index]):
                gate = float(layer_gates[predicted_index][position])
            layer_rows[str(requested_k)] = {
                "effective_k": k,
                "layer_gate": gate,
                "positive_evidence_mass": sum(max(0.0, value) for value in evidence),
                "negative_evidence_mass": sum(max(0.0, -value) for value in evidence),
                "top_visual_slots": top_slots,
                "top_evidence": [evidence[slot] for slot in top_slots],
                "top_candidate_logits": top_logits.tolist(),
                "top_margin_drop": baseline_margin - top_margin,
                "contradiction_visual_slots": contradiction_slots,
                "contradiction_evidence": [
                    evidence[slot] for slot in contradiction_slots
                ],
                "contradiction_candidate_logits": contradiction_logits.tolist(),
                "contradiction_margin_drop": baseline_margin - contradiction_margin,
                "random_visual_slots": random_slots,
                "random_margin_drops": random_drops,
                "random_margin_drop_mean": sum(random_drops) / len(random_drops),
            }
        matched[str(layer_index)] = layer_rows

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
        "intervention_mode": intervention_mode,
        "random_repeats": random_repeats,
        "patch_layer_indices": list(layer_indices),
        "matched_layer_patching": matched,
    }
