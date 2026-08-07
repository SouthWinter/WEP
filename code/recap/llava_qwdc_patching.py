"""Activation-patching faithfulness runner for LLaVA QWDC evidence."""

from __future__ import annotations

import random
from typing import Any, Sequence

from PIL import Image
from tqdm import tqdm

from recap.llava_direct_backend import (
    _format_llava_prompt,
    _load_llava_direct,
    _move_inputs,
    _probe_visuals,
)
from recap.llava_qwdc_backend import _disable_tqdm, _model_dtype
from recap.qwdc import candidate_margins


def run_llava_qwdc_patching(
    score_records: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    k_values: Sequence[int] = (1, 3, 5),
    random_repeats: int = 3,
    seed: int = 0,
    rank_mode: str = "absolute",
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "float16",
    trust_remote_code: bool = False,
    attn_implementation: str | None = None,
    chat_template: str | None = None,
    target_delimiter: str = " ",
    strict_images: bool = True,
) -> list[dict[str, Any]]:
    """Compare saved top-evidence token ablations with random visual-token ablations.

    If full visual evidence maps are stored, tokens are ranked from the complete
    predicted-candidate map.  Older LLaVA QWDC score files only store the top
    visual-token slots per candidate, in which case this runner supports k
    values up to the number of saved top tokens for the predicted candidate.
    ``rank_mode`` chooses absolute evidence magnitude, positive support only,
    or negative contradiction only.
    """

    import torch

    k_values = sorted({int(k) for k in k_values if int(k) > 0})
    if not k_values:
        raise ValueError("At least one positive k value is required")
    if random_repeats < 1:
        raise ValueError("random_repeats must be positive")
    if rank_mode not in {"absolute", "positive", "negative"}:
        raise ValueError("rank_mode must be 'absolute', 'positive', or 'negative'")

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
    cache: dict[str, Image.Image] = {}
    outputs = []
    skipped = 0
    for record_index, record in enumerate(
        tqdm(score_records, desc="QWDC-LLaVA activation patching", disable=_disable_tqdm())
    ):
        try:
            outputs.append(
                _patch_record(
                    record,
                    model=model,
                    processor=processor,
                    input_device=input_device,
                    k_values=k_values,
                    random_repeats=random_repeats,
                    rng=random.Random(seed + record_index * 1000003),
                    rank_mode=rank_mode,
                    chat_template=chat_template,
                    target_delimiter=target_delimiter,
                    strict_images=strict_images,
                    visual_cache=cache,
                    torch_module=torch,
                )
            )
        except ValueError as exc:
            if _is_insufficient_saved_evidence(exc):
                skipped += 1
                continue
            raise
    if skipped:
        print(f"QWDC-LLaVA patching skipped {skipped} records with insufficient saved evidence")
    return outputs


def _patch_record(
    record: dict[str, Any],
    *,
    model,
    processor,
    input_device,
    k_values: list[int],
    random_repeats: int,
    rng: random.Random,
    rank_mode: str,
    chat_template: str | None,
    target_delimiter: str,
    strict_images: bool,
    visual_cache: dict[str, Image.Image],
    torch_module,
) -> dict[str, Any]:
    cached_logits = [float(value) for value in record.get("candidate_logits", [])]
    candidates = [str(value) for value in record.get("candidate_labels", [])]
    if len(cached_logits) < 2 or len(candidates) != len(cached_logits):
        raise ValueError(
            f"Record {record.get('sample_id')} needs candidate logits and candidate labels"
        )
    predicted_index = max(range(len(cached_logits)), key=cached_logits.__getitem__)
    top_slots, evidence_source = _predicted_visual_slots(
        record, predicted_index, rank_mode=rank_mode
    )
    if not top_slots:
        raise ValueError(f"Record {record.get('sample_id')} has no saved top visual tokens")
    if max(k_values) > len(top_slots):
        raise ValueError(
            f"Requested k={max(k_values)} but record {record.get('sample_id')} only stores "
            f"{len(top_slots)} top visual tokens"
        )

    inputs, visual_indices = _build_inputs_and_visual_indices(
        record,
        model=model,
        processor=processor,
        input_device=input_device,
        chat_template=chat_template,
        strict_images=strict_images,
        visual_cache=visual_cache,
        torch_module=torch_module,
    )
    visual_token_count = int(record.get("qwdc_visual_token_count", len(visual_indices)) or len(visual_indices))
    if len(visual_indices) != visual_token_count:
        raise ValueError(
            f"Visual token count changed for {record.get('sample_id')}: "
            f"score={visual_token_count}, patch={len(visual_indices)}"
        )

    stored_candidate_ids = record.get("candidate_token_ids") or []
    if len(stored_candidate_ids) == len(candidates):
        candidate_ids = [int(value) for value in stored_candidate_ids]
    else:
        tokenizer = processor.tokenizer
        candidate_ids = []
        for candidate in candidates:
            ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Candidate {candidate!r} maps to {len(ids)} tokens, expected one")
            candidate_ids.append(int(ids[0]))

    baseline_margin = float(
        candidate_margins(torch_module.tensor(cached_logits, dtype=torch_module.float32))[predicted_index]
    )
    max_k = max(k_values)
    top_pool = set(top_slots[:max_k])
    random_pool = [slot for slot in range(len(visual_indices)) if slot not in top_pool]
    if len(random_pool) < max_k:
        random_pool = list(range(len(visual_indices)))

    patching = {}
    for requested_k in k_values:
        selected_slots = top_slots[:requested_k]
        top_logits = _patched_candidate_logits(
            model,
            inputs,
            candidate_ids,
            selected_indices=[visual_indices[slot] for slot in selected_slots],
            all_visual_indices=visual_indices,
        )
        top_margin = float(candidate_margins(top_logits)[predicted_index])
        random_drops = []
        random_slots_all = []
        for _ in range(random_repeats):
            random_slots = rng.sample(random_pool, requested_k)
            random_logits = _patched_candidate_logits(
                model,
                inputs,
                candidate_ids,
                selected_indices=[visual_indices[slot] for slot in random_slots],
                all_visual_indices=visual_indices,
            )
            random_margin = float(candidate_margins(random_logits)[predicted_index])
            random_drops.append(baseline_margin - random_margin)
            random_slots_all.append(random_slots)
        patching[str(requested_k)] = {
            "effective_k": requested_k,
            "top_visual_slots": selected_slots,
            "top_candidate_logits": top_logits.tolist(),
            "top_margin_drop": baseline_margin - top_margin,
            "random_visual_slots": random_slots_all,
            "random_margin_drops": random_drops,
            "random_margin_drop_mean": sum(random_drops) / len(random_drops),
        }

    return {
        "sample_id": str(record.get("sample_id", "")),
        "dataset": record.get("dataset", ""),
        "correct": bool(record.get("correct", False)),
        "target_answer": record.get("target_answer", ""),
        "pred_answer": record.get("pred_answer", candidates[predicted_index]),
        "candidate_labels": candidates,
        "baseline_candidate_logits": cached_logits,
        "baseline_margin": baseline_margin,
        "random_repeats": random_repeats,
        "rank_mode": rank_mode,
        "visual_token_count": len(visual_indices),
        "evidence_source": evidence_source,
        "patching": patching,
    }


def _predicted_visual_slots(
    record: dict[str, Any], predicted_index: int, *, rank_mode: str
) -> tuple[list[int], str]:
    evidence_maps = record.get("qwdc_normalized_visual_evidence") or []
    if predicted_index < len(evidence_maps):
        values = [float(value) for value in evidence_maps[predicted_index]]
        slots = list(range(len(values)))
        if rank_mode == "positive":
            slots = [slot for slot in slots if values[slot] > 0.0]
            slots.sort(key=lambda slot: values[slot], reverse=True)
        elif rank_mode == "negative":
            slots = [slot for slot in slots if values[slot] < 0.0]
            slots.sort(key=lambda slot: values[slot])
        else:
            slots.sort(key=lambda slot: abs(values[slot]), reverse=True)
        return slots, "qwdc_normalized_visual_evidence"

    top_by_candidate = record.get("qwdc_top_visual_tokens") or []
    if predicted_index >= len(top_by_candidate):
        return [], "qwdc_top_visual_tokens"
    tokens = top_by_candidate[predicted_index].get("tokens", [])
    parsed = [
        (int(token["visual_index"]), float(token.get("evidence", 0.0)))
        for token in tokens
        if "visual_index" in token
    ]
    if rank_mode == "positive":
        parsed = [(slot, value) for slot, value in parsed if value > 0.0]
        parsed.sort(key=lambda item: item[1], reverse=True)
    elif rank_mode == "negative":
        parsed = [(slot, value) for slot, value in parsed if value < 0.0]
        parsed.sort(key=lambda item: item[1])
    return [slot for slot, _value in parsed], "qwdc_top_visual_tokens"


def _is_insufficient_saved_evidence(exc: ValueError) -> bool:
    message = str(exc)
    return "has no saved top visual tokens" in message or "only stores" in message


def _build_inputs_and_visual_indices(
    record: dict[str, Any],
    *,
    model,
    processor,
    input_device,
    chat_template: str | None,
    strict_images: bool,
    visual_cache: dict[str, Image.Image],
    torch_module,
) -> tuple[Any, list[int]]:
    context = str(record["question"]).replace("<image>", "")
    visuals = _probe_visuals(record, strict=strict_images, cache=visual_cache)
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
    attention_mask = inputs.get("attention_mask", torch_module.ones_like(inputs["input_ids"]))
    active_length = int(attention_mask[0].sum().item())
    sequence_ids = inputs["input_ids"][0, :active_length].tolist()
    image_token_id = int(getattr(model.config, "image_token_index", 32000))
    visual_indices = [
        index for index, token_id in enumerate(sequence_ids) if int(token_id) == image_token_id
    ]
    if not visual_indices:
        raise ValueError(f"Record {record.get('sample_id')} has no LLaVA image tokens")
    return inputs, visual_indices


def _patched_candidate_logits(
    model,
    inputs,
    candidate_ids,
    *,
    selected_indices,
    all_visual_indices,
):
    import torch

    language_model = getattr(model, "language_model", None)
    if language_model is None:
        language_model = getattr(getattr(model, "model", model), "language_model", None)
    if language_model is None or not hasattr(language_model, "layers"):
        raise TypeError("Could not locate LLaVA language model layers for activation patching")
    selected = list(selected_indices)
    remaining = [index for index in all_visual_indices if index not in set(selected)]
    handles = []

    def patch_hook(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        patched = hidden.clone()
        selected_tensor = torch.tensor(selected, dtype=torch.long, device=hidden.device)
        if remaining:
            remaining_tensor = torch.tensor(remaining, dtype=torch.long, device=hidden.device)
            replacement = hidden.index_select(1, remaining_tensor).mean(dim=1, keepdim=True)
        else:
            replacement = torch.zeros_like(hidden[:, :1])
        patched[:, selected_tensor, :] = replacement.expand(-1, len(selected), -1)
        if args:
            return (patched, *args[1:]), kwargs
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = patched
        return args, kwargs

    try:
        for layer in language_model.layers:
            handles.append(layer.register_forward_pre_hook(patch_hook, with_kwargs=True))
        with torch.inference_mode():
            output = model(**inputs, use_cache=False)
        return output.logits[0, -1, candidate_ids].float().detach().cpu()
    finally:
        for handle in handles:
            handle.remove()
