"""Shared-visual-prefill WEP prototype for multi-token candidate spans."""

from __future__ import annotations

from typing import Any, Sequence

from tqdm import tqdm

from recap.images import validate_probe_images
from recap.qwdc import candidate_margins
from recap.qwen_qwdc_backend import (
    _QWDCQwenCollector,
    _build_messages,
    _visual_indices,
)
from recap.qwdc import find_subsequence


def score_probes_with_qwen_qwdc_span(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    probe_name: str = "orig",
    layer_start_fraction: float = 2.0 / 3.0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    attn_implementation: str | None = "sdpa",
    min_pixels: int = 50176,
    max_pixels: int = 50176,
    use_fast_processor: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    target_delimiter: str = " ",
    length_penalty: float = 1.0,
    strict_images: bool = True,
) -> list[dict[str, Any]]:
    import torch

    from recap.qwen_direct_backend import _load_qwen_direct

    selected = [row for row in probes if not probe_name or str(row.get("probe", "")) == probe_name]
    report = validate_probe_images(selected)
    if strict_images and report["missing_visual_count"]:
        raise FileNotFoundError(f"Missing images for WEP-Span probes: {report}")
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
    out = []
    for probe in tqdm(selected, desc="WEP-Span Qwen shared prefill"):
        out.append(
            _score_span_probe(
                probe,
                model=model,
                processor=processor,
                tokenizer=tokenizer,
                process_vision_info=process_vision_info,
                input_device=input_device,
                layer_start_fraction=layer_start_fraction,
                system_prompt=system_prompt,
                target_delimiter=target_delimiter,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                length_penalty=length_penalty,
                strict_images=strict_images,
                torch_module=torch,
            )
        )
    return out


def _score_span_probe(
    probe,
    *,
    model,
    processor,
    tokenizer,
    process_vision_info,
    input_device,
    layer_start_fraction,
    system_prompt,
    target_delimiter,
    min_pixels,
    max_pixels,
    length_penalty,
    strict_images,
    torch_module,
):
    candidates, target_index = span_candidates_from_probe(probe)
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
    inputs = processor(
        text=prompt_text,
        images=image_inputs,
        videos=video_inputs,
        return_tensors="pt",
    ).to(input_device)
    active_length = int(inputs.get("attention_mask", torch_module.ones_like(inputs["input_ids"]))[0].sum().item())
    sequence_ids = inputs["input_ids"][0, :active_length].tolist()
    question_ids = tokenizer.encode(context, add_special_tokens=False)
    question_start, question_end = find_subsequence(sequence_ids, question_ids)
    visual_indices = _visual_indices(model, sequence_ids)
    candidate_ids = [
        tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        for candidate in candidates
    ]
    if any(not ids for ids in candidate_ids):
        raise ValueError("Every WEP-Span candidate must contain at least one token")
    candidate_weights = torch_module.stack(
        [model.lm_head.weight[ids].float().mean(dim=0) for ids in candidate_ids]
    )
    collector = _QWDCQwenCollector(
        model=model,
        sequence_length=active_length,
        visual_indices=visual_indices,
        question_indices=list(range(question_start, question_end)),
        decision_index=active_length - 1,
        candidate_token_ids=[ids[0] for ids in candidate_ids],
        candidate_weights=candidate_weights,
        layer_start_fraction=layer_start_fraction,
    )
    try:
        collector.install()
        with torch_module.inference_mode():
            outputs = model(**inputs, use_cache=True, logits_to_keep=1)
    finally:
        collector.remove()
    sequence_scores, token_logprobs = cached_candidate_sequence_scores(
        model,
        outputs,
        candidate_ids,
        prefix_length=active_length,
        pad_token_id=int(tokenizer.pad_token_id),
        length_penalty=float(length_penalty),
    )
    trace = collector.finalize(sequence_scores.detach().cpu())
    prediction_index = int(sequence_scores.argmax().item())
    return {
        **probe,
        "span_candidate_labels": candidates,
        "span_candidate_token_ids": candidate_ids,
        "span_candidate_token_logprobs": token_logprobs,
        "span_candidate_scores": sequence_scores.detach().cpu().tolist(),
        "span_candidate_margins": candidate_margins(sequence_scores.detach().cpu()).tolist(),
        "span_target_index": int(target_index),
        "span_prediction_index": prediction_index,
        "span_correct": prediction_index == int(target_index),
        "span_confidence_risk": -float(candidate_margins(sequence_scores.detach().cpu())[prediction_index].item()),
        "span_groundedness": trace["groundedness"].tolist(),
        "span_pred_groundedness": float(trace["groundedness"][prediction_index].item()),
        "span_support": trace["support"].tolist(),
        "span_contradiction": trace["contradiction"].tolist(),
        "span_layer_indices": collector.layer_indices,
        "span_layer_risks": _predicted_layer_risks(trace, collector.layer_indices, prediction_index),
        "span_shared_visual_prefill": True,
        "span_suffix_forward_calls": 1 if max(map(len, candidate_ids)) > 1 else 0,
        "span_suffix_tokens": int(sum(max(0, len(ids) - 1) for ids in candidate_ids)),
        "span_length_penalty": float(length_penalty),
    }


def cached_candidate_sequence_scores(
    model,
    prefill_outputs,
    candidate_ids: Sequence[Sequence[int]],
    *,
    prefix_length: int,
    pad_token_id: int,
    length_penalty: float,
):
    """Score all candidate suffixes in one batched call after one prefill."""

    import torch

    device = prefill_outputs.logits.device
    first_logprobs = torch.log_softmax(prefill_outputs.logits[0, -1].float(), dim=-1)
    token_scores: list[list[float]] = [[float(first_logprobs[ids[0]].item())] for ids in candidate_ids]
    max_previous = max(len(ids) - 1 for ids in candidate_ids)
    if max_previous:
        batch = len(candidate_ids)
        suffix = torch.full((batch, max_previous), int(pad_token_id), dtype=torch.long, device=device)
        suffix_mask = torch.zeros((batch, max_previous), dtype=torch.long, device=device)
        for row, ids in enumerate(candidate_ids):
            previous = ids[:-1]
            if previous:
                suffix[row, : len(previous)] = torch.tensor(previous, dtype=torch.long, device=device)
                suffix_mask[row, : len(previous)] = 1
        cache = prefill_outputs.past_key_values
        cache.batch_repeat_interleave(batch)
        attention_mask = torch.cat(
            [torch.ones((batch, prefix_length), dtype=torch.long, device=device), suffix_mask], dim=1
        )
        with torch.inference_mode():
            suffix_outputs = model(
                input_ids=suffix,
                attention_mask=attention_mask,
                past_key_values=cache,
                use_cache=False,
            )
        suffix_logprobs = torch.log_softmax(suffix_outputs.logits.float(), dim=-1)
        for row, ids in enumerate(candidate_ids):
            for position, token_id in enumerate(ids[1:]):
                token_scores[row].append(float(suffix_logprobs[row, position, token_id].item()))
    scores = torch.tensor(
        [sum(values) / (len(values) ** max(0.0, float(length_penalty))) for values in token_scores],
        dtype=torch.float32,
        device=device,
    )
    return scores, token_scores


def span_candidates_from_probe(probe: dict[str, Any]) -> tuple[list[str], int]:
    explicit = probe.get("span_candidates")
    if explicit:
        candidates = [str(value) for value in explicit]
        target = probe.get("span_target_index")
        if target is None:
            target_label = str(probe.get("target_answer", "")).strip().lower()
            target = 0 if target_label in {"yes", "true", "1"} else 1
        return candidates, int(target)
    # Keep the two defaults token-aligned so sequence length and negation syntax
    # cannot masquerade as a multi-token risk signal.  The question supplies the
    # claim; these spans are the complete candidate answers scored after it.
    candidates = ["The visual answer is yes.", "The visual answer is no."]
    target_label = str(probe.get("target_answer", "")).strip().lower()
    return candidates, 0 if target_label in {"yes", "true", "1"} else 1


def _predicted_layer_risks(trace, layer_indices, prediction_index: int) -> dict[str, float]:
    per_layer = trace["per_layer_normalized_visual_evidence"][:, prediction_index, :]
    witness = trace["question_witness"]
    risks = {}
    for layer, evidence in zip(layer_indices, per_layer):
        positive = float((evidence.clamp_min(0) * witness).sum().item())
        negative = float(((-evidence).clamp_min(0) * witness).sum().item())
        risks[f"layer{layer}_positive"] = -positive
        risks[f"layer{layer}_negative"] = negative
    return risks
