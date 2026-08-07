"""Matched-layer value patching for LLaVA and InternVL WEP evidence maps."""

from __future__ import annotations

import random
from typing import Any, Callable, Sequence

from PIL import Image
from tqdm import tqdm

from recap.qwdc import candidate_margins


def run_llava_qwdc_matched_layer_patching(
    score_records: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    layer_indices: Sequence[int] | None = None,
    k_values: Sequence[int] = (3,),
    random_repeats: int = 3,
    seed: int = 0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "float16",
    trust_remote_code: bool = False,
    attn_implementation: str | None = None,
    chat_template: str | None = None,
    target_delimiter: str = "",
    strict_images: bool = True,
) -> list[dict[str, Any]]:
    """Patch LLaVA value vectors at the layer that produced each evidence map."""

    import torch

    from recap.llava_direct_backend import _load_llava_direct
    from recap.llava_qwdc_patching import _build_inputs_and_visual_indices

    stored_layers, normalized_k = _validate_records(
        score_records, layer_indices=layer_indices, k_values=k_values
    )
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
    layers = _language_layers(model)
    selected_layers = _normalize_layers(stored_layers, len(layers))
    cache: dict[str, Image.Image] = {}

    def build(record):
        return _build_inputs_and_visual_indices(
            record,
            model=model,
            processor=processor,
            input_device=input_device,
            chat_template=chat_template,
            strict_images=strict_images,
            visual_cache=cache,
            torch_module=torch,
        )

    return _run_records(
        score_records,
        model=model,
        processor=processor,
        layers=layers,
        layer_indices=selected_layers,
        k_values=normalized_k,
        random_repeats=random_repeats,
        seed=seed,
        target_delimiter=target_delimiter,
        build_inputs=build,
        desc="WEP-LLaVA matched-layer value patching",
    )


def run_internvl_qwdc_matched_layer_patching(
    score_records: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    layer_indices: Sequence[int] | None = None,
    k_values: Sequence[int] = (3,),
    random_repeats: int = 3,
    seed: int = 0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    low_cpu_mem_usage: bool = False,
    attn_implementation: str | None = None,
    min_patches: int = 1,
    max_patches: int = 12,
    target_delimiter: str = "",
    strict_images: bool = True,
) -> list[dict[str, Any]]:
    """Patch InternVL value vectors at the layer that produced each evidence map."""

    import torch

    from recap.internvl_direct_backend import _load_internvl_direct
    from recap.internvl_qwdc_patching import _build_inputs_and_visual_indices

    stored_layers, normalized_k = _validate_records(
        score_records, layer_indices=layer_indices, k_values=k_values
    )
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
    layers = _language_layers(model)
    selected_layers = _normalize_layers(stored_layers, len(layers))
    visual_cache: dict[str, Image.Image] = {}
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]] = {}

    def build(record):
        return _build_inputs_and_visual_indices(
            record,
            model=model,
            processor=processor,
            input_device=input_device,
            min_patches=min_patches,
            max_patches=max_patches,
            strict_images=strict_images,
            visual_cache=visual_cache,
            pixel_cache=pixel_cache,
            torch_module=torch,
        )

    return _run_records(
        score_records,
        model=model,
        processor=processor,
        layers=layers,
        layer_indices=selected_layers,
        k_values=normalized_k,
        random_repeats=random_repeats,
        seed=seed,
        target_delimiter=target_delimiter,
        build_inputs=build,
        desc="WEP-InternVL matched-layer value patching",
    )


def _validate_records(
    records: list[dict[str, Any]],
    *,
    layer_indices: Sequence[int] | None,
    k_values: Sequence[int],
) -> tuple[list[int], list[int]]:
    if not records:
        raise ValueError("Matched-layer patching received zero score records")
    missing = [
        str(record.get("sample_id", ""))
        for record in records
        if not record.get("qwdc_per_layer_normalized_visual_evidence")
    ]
    if missing:
        raise ValueError(
            "Matched-layer patching requires per-layer visual evidence maps; "
            f"missing for {', '.join(missing[:3])}"
        )
    stored = [int(value) for value in records[0].get("qwdc_layer_indices", [])]
    requested = list(layer_indices) if layer_indices is not None else stored
    if not requested:
        raise ValueError("At least one matched layer index is required")
    k = sorted({int(value) for value in k_values if int(value) > 0})
    if not k:
        raise ValueError("At least one positive k value is required")
    return [int(value) for value in requested], k


def _normalize_layers(layer_indices: Sequence[int], num_layers: int) -> list[int]:
    normalized = sorted(
        {index if index >= 0 else num_layers + index for index in map(int, layer_indices)}
    )
    if any(index < 0 or index >= num_layers for index in normalized):
        raise ValueError(f"Invalid matched layer indices: {list(layer_indices)}")
    return normalized


def _run_records(
    records: list[dict[str, Any]],
    *,
    model,
    processor,
    layers: Sequence[Any],
    layer_indices: Sequence[int],
    k_values: Sequence[int],
    random_repeats: int,
    seed: int,
    target_delimiter: str,
    build_inputs: Callable[[dict[str, Any]], tuple[Any, list[int]]],
    desc: str,
) -> list[dict[str, Any]]:
    if random_repeats < 1:
        raise ValueError("random_repeats must be positive")
    print(
        f"{desc}: {len(records)} records; layers={list(layer_indices)}, "
        f"k={list(k_values)}, random={random_repeats}",
        flush=True,
    )
    outputs = []
    for record_index, record in enumerate(tqdm(records, desc=desc)):
        inputs, visual_indices = build_inputs(record)
        outputs.append(
            _patch_record(
                record,
                model=model,
                processor=processor,
                inputs=inputs,
                visual_indices=visual_indices,
                layers=layers,
                layer_indices=layer_indices,
                k_values=k_values,
                random_repeats=random_repeats,
                rng=random.Random(seed + record_index * 1000003),
                target_delimiter=target_delimiter,
            )
        )
    return outputs


def _patch_record(
    record: dict[str, Any],
    *,
    model,
    processor,
    inputs,
    visual_indices: Sequence[int],
    layers: Sequence[Any],
    layer_indices: Sequence[int],
    k_values: Sequence[int],
    random_repeats: int,
    rng: random.Random,
    target_delimiter: str,
) -> dict[str, Any]:
    import torch

    cached_logits = [float(value) for value in record.get("candidate_logits", [])]
    candidates = [str(value) for value in record.get("candidate_labels", [])]
    if len(cached_logits) < 2 or len(candidates) != len(cached_logits):
        raise ValueError(f"Record {record.get('sample_id')} needs candidate logits and labels")
    predicted_index = max(range(len(cached_logits)), key=cached_logits.__getitem__)
    stored_layers = [int(value) for value in record.get("qwdc_layer_indices", [])]
    per_layer_maps = record.get("qwdc_per_layer_normalized_visual_evidence") or []
    if len(stored_layers) != len(per_layer_maps):
        raise ValueError(f"Record {record.get('sample_id')} has mismatched maps and layers")
    positions = {layer: position for position, layer in enumerate(stored_layers)}
    missing = [layer for layer in layer_indices if layer not in positions]
    if missing:
        raise ValueError(f"Record {record.get('sample_id')} has no maps for layers {missing}")
    expected_count = int(record.get("qwdc_visual_token_count", len(visual_indices)))
    if expected_count != len(visual_indices):
        raise ValueError(
            f"Visual token count changed for {record.get('sample_id')}: "
            f"score={expected_count}, patch={len(visual_indices)}"
        )
    candidate_ids = _candidate_ids(
        record, candidates, processor.tokenizer, target_delimiter=target_delimiter
    )
    baseline_margin = float(
        candidate_margins(torch.tensor(cached_logits, dtype=torch.float32))[predicted_index]
    )
    max_k = max(k_values)
    layer_gates = record.get("qwdc_layer_gates") or []
    matched = {}
    for layer_index in layer_indices:
        position = positions[layer_index]
        evidence = [float(value) for value in per_layer_maps[position][predicted_index]]
        if len(evidence) != len(visual_indices):
            raise ValueError(
                f"Evidence/token mismatch for {record.get('sample_id')} layer {layer_index}: "
                f"{len(evidence)} vs {len(visual_indices)}"
            )
        support = [slot for slot, value in enumerate(evidence) if value > 0.0]
        support.sort(key=evidence.__getitem__, reverse=True)
        if not support:
            support = sorted(range(len(evidence)), key=lambda slot: abs(evidence[slot]), reverse=True)
        contradiction = [slot for slot, value in enumerate(evidence) if value < 0.0]
        contradiction.sort(key=evidence.__getitem__)
        if not contradiction:
            contradiction = sorted(range(len(evidence)), key=evidence.__getitem__)
        excluded = set(support[:max_k]) | set(contradiction[:max_k])
        random_pool = [slot for slot in range(len(evidence)) if slot not in excluded]
        rows = {}
        for requested_k in k_values:
            k = min(int(requested_k), len(evidence), len(support), len(contradiction))
            support_slots = support[:k]
            contradiction_slots = contradiction[:k]
            support_logits = _value_patched_candidate_logits(
                model,
                inputs,
                candidate_ids,
                layers=layers,
                selected_indices=[visual_indices[slot] for slot in support_slots],
                all_visual_indices=visual_indices,
                layer_index=layer_index,
            )
            contradiction_logits = _value_patched_candidate_logits(
                model,
                inputs,
                candidate_ids,
                layers=layers,
                selected_indices=[visual_indices[slot] for slot in contradiction_slots],
                all_visual_indices=visual_indices,
                layer_index=layer_index,
            )
            support_margin = float(candidate_margins(support_logits)[predicted_index])
            contradiction_margin = float(candidate_margins(contradiction_logits)[predicted_index])
            pool = random_pool if len(random_pool) >= k else list(range(len(evidence)))
            random_slots_all, random_drops = [], []
            for _ in range(random_repeats):
                slots = rng.sample(pool, k)
                logits = _value_patched_candidate_logits(
                    model,
                    inputs,
                    candidate_ids,
                    layers=layers,
                    selected_indices=[visual_indices[slot] for slot in slots],
                    all_visual_indices=visual_indices,
                    layer_index=layer_index,
                )
                margin = float(candidate_margins(logits)[predicted_index])
                random_slots_all.append(slots)
                random_drops.append(baseline_margin - margin)
            gate = None
            if predicted_index < len(layer_gates) and position < len(layer_gates[predicted_index]):
                gate = float(layer_gates[predicted_index][position])
            rows[str(requested_k)] = {
                "effective_k": k,
                "layer_gate": gate,
                "positive_evidence_mass": sum(max(value, 0.0) for value in evidence),
                "negative_evidence_mass": sum(max(-value, 0.0) for value in evidence),
                "top_visual_slots": support_slots,
                "top_evidence": [evidence[slot] for slot in support_slots],
                "top_candidate_logits": support_logits.tolist(),
                "top_margin_drop": baseline_margin - support_margin,
                "contradiction_visual_slots": contradiction_slots,
                "contradiction_evidence": [evidence[slot] for slot in contradiction_slots],
                "contradiction_candidate_logits": contradiction_logits.tolist(),
                "contradiction_margin_drop": baseline_margin - contradiction_margin,
                "random_visual_slots": random_slots_all,
                "random_margin_drops": random_drops,
                "random_margin_drop_mean": sum(random_drops) / len(random_drops),
            }
        matched[str(layer_index)] = rows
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
        "intervention_mode": "value",
        "random_repeats": random_repeats,
        "patch_layer_indices": list(layer_indices),
        "matched_layer_patching": matched,
    }


def _candidate_ids(record, candidates, tokenizer, *, target_delimiter: str) -> list[int]:
    stored = record.get("candidate_token_ids") or []
    if len(stored) == len(candidates):
        return [int(value) for value in stored]
    ids = []
    for candidate in candidates:
        token_ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Candidate {candidate!r} maps to {len(token_ids)} tokens")
        ids.append(int(token_ids[0]))
    return ids


def _value_patched_candidate_logits(
    model,
    inputs,
    candidate_ids,
    *,
    layers: Sequence[Any],
    selected_indices: Sequence[int],
    all_visual_indices: Sequence[int],
    layer_index: int,
):
    """Replace selected V projections at one layer with the other-visual mean."""

    import torch

    selected = list(selected_indices)
    selected_set = set(selected)
    remaining = [index for index in all_visual_indices if index not in selected_set]
    if not selected:
        raise ValueError("Value patching requires at least one selected token")
    attention = getattr(layers[layer_index], "self_attn", None)
    value_projection = getattr(attention, "v_proj", None)
    if value_projection is None:
        raise TypeError(f"Layer {layer_index} has no self_attn.v_proj")

    def patch_value(_module, _args, output):
        patched = output.clone()
        selected_tensor = torch.tensor(selected, dtype=torch.long, device=output.device)
        if remaining:
            remaining_tensor = torch.tensor(remaining, dtype=torch.long, device=output.device)
            replacement = output.index_select(1, remaining_tensor).mean(dim=1, keepdim=True)
        else:
            replacement = torch.zeros_like(output[:, :1])
        patched[:, selected_tensor, :] = replacement.expand(-1, len(selected), -1)
        return patched

    handle = value_projection.register_forward_hook(patch_value)
    try:
        with torch.inference_mode():
            output = model(**inputs, use_cache=False)
        return output.logits[0, -1, candidate_ids].float().detach().cpu()
    finally:
        handle.remove()


def _language_layers(model) -> list[Any]:
    candidates = [
        getattr(model, "language_model", None),
        getattr(getattr(model, "model", model), "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
        getattr(getattr(getattr(model, "model", model), "language_model", None), "model", None),
    ]
    for candidate in candidates:
        if candidate is not None and hasattr(candidate, "layers"):
            return list(candidate.layers)
    raise TypeError("Could not locate language model layers")
