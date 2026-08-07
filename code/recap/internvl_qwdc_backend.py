"""Single-prefill QWDC scorer for HF InternVL models."""

from __future__ import annotations

import math
from typing import Any, Sequence

from PIL import Image
from tqdm import tqdm

from recap.images import validate_probe_images
from recap.internvl_direct_backend import (
    _disable_tqdm,
    _internvl_inputs_with_cached_images,
    _load_internvl_direct,
    _model_dtype,
    _move_inputs,
    _probe_visuals,
    _skip_image_validation,
)
from recap.llava_qwdc_backend import _find_question_span, _question_signed_groundedness
from recap.llava_qwdc_backend import _entity_trace_from_question_binding
from recap.qwdc import calibrated_logits, candidate_margins
from recap.qwdc_evidence_concentration import (
    evidence_concentration_features,
    pack_concentration_features,
)
from recap.qwdc_formula_family import formula_family_layer_risks, full_wep_layer_risks
from recap.qwen_qwdc_backend import _QWDCQwenCollector
from recap.scoring import score_probe


def score_probes_with_internvl_qwdc(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    alpha: float = 0.0,
    layer_start_fraction: float = 2.0 / 3.0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    low_cpu_mem_usage: bool = False,
    attn_implementation: str | None = None,
    min_patches: int = 1,
    max_patches: int = 12,
    target_delimiter: str = " ",
    store_layer_risks: bool = False,
    store_formula_family_risks: bool = False,
    store_evidence_concentration: bool = False,
    store_token_maps: bool = False,
    store_per_layer_token_maps: bool = True,
    store_hidden_probe: bool = False,
    hidden_probe_all_layers: bool = False,
    hidden_probe_dim_per_layer: int = 16,
    hidden_probe_seed: int = 1729,
    store_readout_fidelity: bool = False,
    token_map_bins: int = 0,
    top_k_tokens: int = 10,
    debug_forward: bool = False,
    strict_images: bool = True,
) -> list[dict[str, Any]]:
    return list(
        iter_score_probes_with_internvl_qwdc(
            probes,
            pretrained=pretrained,
            revision=revision,
            candidates=candidates,
            probe_name=probe_name,
            alpha=alpha,
            layer_start_fraction=layer_start_fraction,
            device=device,
            device_map=device_map,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=low_cpu_mem_usage,
            attn_implementation=attn_implementation,
            min_patches=min_patches,
            max_patches=max_patches,
            target_delimiter=target_delimiter,
            store_layer_risks=store_layer_risks,
            store_formula_family_risks=store_formula_family_risks,
            store_evidence_concentration=store_evidence_concentration,
            store_token_maps=store_token_maps,
            store_per_layer_token_maps=store_per_layer_token_maps,
            store_hidden_probe=store_hidden_probe,
            hidden_probe_all_layers=hidden_probe_all_layers,
            hidden_probe_dim_per_layer=hidden_probe_dim_per_layer,
            hidden_probe_seed=hidden_probe_seed,
            store_readout_fidelity=store_readout_fidelity,
            token_map_bins=token_map_bins,
            top_k_tokens=top_k_tokens,
            debug_forward=debug_forward,
            strict_images=strict_images,
        )
    )


def iter_score_probes_with_internvl_qwdc(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    alpha: float = 0.0,
    layer_start_fraction: float = 2.0 / 3.0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    low_cpu_mem_usage: bool = False,
    attn_implementation: str | None = None,
    min_patches: int = 1,
    max_patches: int = 12,
    target_delimiter: str = " ",
    store_layer_risks: bool = False,
    store_formula_family_risks: bool = False,
    store_evidence_concentration: bool = False,
    store_token_maps: bool = False,
    store_per_layer_token_maps: bool = True,
    store_hidden_probe: bool = False,
    hidden_probe_all_layers: bool = False,
    hidden_probe_dim_per_layer: int = 16,
    hidden_probe_seed: int = 1729,
    store_readout_fidelity: bool = False,
    token_map_bins: int = 0,
    top_k_tokens: int = 10,
    debug_forward: bool = False,
    strict_images: bool = True,
):
    import torch

    selected = [probe for probe in probes if not probe_name or str(probe.get("probe", "")) == probe_name]
    if not _skip_image_validation():
        report = validate_probe_images(selected)
        if strict_images and report["missing_visual_count"]:
            raise FileNotFoundError(f"Missing images for InternVL-QWDC probes: {report}")
        if report["missing_visual_count"]:
            print(f"[RECAP-InternVLQWDC] WARNING missing images for visual probes: {report}", flush=True)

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
    for probe in tqdm(selected, desc="QWDC-InternVL prefill", disable=_disable_tqdm()):
        yield _score_internvl_qwdc_probe(
            probe,
            model=model,
            processor=processor,
            input_device=input_device,
            pretrained=pretrained,
            candidates=list(candidates),
            alpha=alpha,
            layer_start_fraction=layer_start_fraction,
            min_patches=min_patches,
            max_patches=max_patches,
            target_delimiter=target_delimiter,
            store_layer_risks=store_layer_risks,
            store_formula_family_risks=store_formula_family_risks,
            store_evidence_concentration=store_evidence_concentration,
            store_token_maps=store_token_maps,
            store_per_layer_token_maps=store_per_layer_token_maps,
            store_hidden_probe=store_hidden_probe,
            hidden_probe_all_layers=hidden_probe_all_layers,
            hidden_probe_dim_per_layer=hidden_probe_dim_per_layer,
            hidden_probe_seed=hidden_probe_seed,
            store_readout_fidelity=store_readout_fidelity,
            token_map_bins=token_map_bins,
            top_k_tokens=top_k_tokens,
            debug_forward=debug_forward,
            strict_images=strict_images,
            visual_cache=visual_cache,
            pixel_cache=pixel_cache,
            torch_module=torch,
        )


def _score_internvl_qwdc_probe(
    probe: dict[str, Any],
    *,
    model,
    processor,
    input_device,
    pretrained: str,
    candidates: list[str],
    alpha: float,
    layer_start_fraction: float,
    min_patches: int,
    max_patches: int,
    target_delimiter: str,
    store_layer_risks: bool,
    store_formula_family_risks: bool,
    store_evidence_concentration: bool,
    store_token_maps: bool,
    store_per_layer_token_maps: bool,
    store_hidden_probe: bool,
    hidden_probe_all_layers: bool,
    hidden_probe_dim_per_layer: int,
    hidden_probe_seed: int,
    store_readout_fidelity: bool,
    token_map_bins: int,
    top_k_tokens: int,
    debug_forward: bool,
    strict_images: bool,
    visual_cache: dict[str, Image.Image],
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]],
    torch_module,
) -> dict[str, Any]:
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
    sequence_ids = inputs["input_ids"][0, :active_length].tolist()
    question_start, question_end = _find_question_span(sequence_ids, context, processor.tokenizer)
    question_indices = list(range(question_start, question_end))
    visual_indices = _visual_indices(model, sequence_ids)
    if not visual_indices:
        raise ValueError(f"Probe {probe.get('sample_id')} has no InternVL image context tokens")

    candidate_token_ids = []
    for candidate in candidates:
        token_ids = processor.tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Candidate {candidate!r} maps to {len(token_ids)} tokens, expected one")
        candidate_token_ids.append(int(token_ids[0]))

    collector = _QWDCQwenCollector(
        model=model,
        sequence_length=active_length,
        visual_indices=visual_indices,
        question_indices=question_indices,
        decision_index=active_length - 1,
        candidate_token_ids=candidate_token_ids,
        layer_start_fraction=layer_start_fraction,
        store_hidden_probe=store_hidden_probe,
        hidden_probe_all_layers=hidden_probe_all_layers,
        hidden_probe_dim_per_layer=hidden_probe_dim_per_layer,
        hidden_probe_seed=hidden_probe_seed,
        store_readout_fidelity=store_readout_fidelity,
    )
    if debug_forward:
        print(
            f"[RECAP-InternVLQWDC] {probe.get('sample_id')} seq={active_length} "
            f"visual={len(visual_indices)} question={len(question_indices)} layers={collector.layer_indices}",
            flush=True,
        )
    try:
        collector.install()
        with torch_module.inference_mode():
            outputs = model(**inputs, use_cache=False)
    finally:
        collector.remove()

    candidate_logits = outputs.logits[0, active_length - 1, candidate_token_ids].float().detach().cpu()
    trace = collector.finalize(candidate_logits)
    entity_trace = _entity_trace_from_question_binding(
        probe,
        context=context,
        tokenizer=processor.tokenizer,
        question_token_ids=sequence_ids[question_start:question_end],
        trace=trace,
    )
    qwdc_logits = calibrated_logits(candidate_logits, trace["groundedness"], alpha=alpha)
    prediction_index = int(candidate_logits.argmax().item())
    calibrated_index = int(qwdc_logits.argmax().item())

    if candidates == ["yes", "no"]:
        record = score_probe(probe, yes_loss=-float(candidate_logits[0]), no_loss=-float(candidate_logits[1]))
    else:
        target = str(probe.get("target_answer", probe.get("answer", ""))).lower()
        record = {
            "sample_id": str(probe["sample_id"]),
            "probe": probe.get("probe", "orig"),
            "dataset": probe.get("dataset", ""),
            "question": probe.get("question", ""),
            "target_answer": target,
            "pred_answer": candidates[prediction_index],
            "correct": candidates[prediction_index].lower() == target,
        }
    target = str(record.get("target_answer", "")).lower()
    record.update(
        {
            "model": "internvl_qwdc_flow",
            "pretrained": pretrained,
            "candidate_labels": candidates,
            "candidate_token_ids": candidate_token_ids,
            "candidate_logits": candidate_logits.tolist(),
            "candidate_margins": candidate_margins(candidate_logits).tolist(),
            "qwdc_alpha": float(alpha),
            "qwdc_logits": qwdc_logits.tolist(),
            "qwdc_pred_answer": candidates[calibrated_index],
            "qwdc_correct": candidates[calibrated_index].lower() == target,
            "qwdc_groundedness": trace["groundedness"].tolist(),
            "qwdc_support": trace["support"].tolist(),
            "qwdc_contradiction": trace["contradiction"].tolist(),
            "qwdc_coverage": trace["coverage"].tolist(),
            "qwdc_alignment": trace["alignment"].tolist(),
            "qwdc_null_evidence": trace["null_evidence"].tolist(),
            "qwdc_pred_groundedness": float(trace["groundedness"][prediction_index].item()),
            "qwdc_layer_indices": collector.layer_indices,
            "qwdc_layer_gates": trace["layer_gates"].T.tolist(),
            "qwdc_visual_token_count": len(visual_indices),
            "qwdc_question_token_count": len(question_indices),
            "qwdc_single_prefill": True,
            "qwdc_entity_subject": entity_trace["subject"],
            "qwdc_entity_object": entity_trace["object"],
            "qwdc_entity_relation": entity_trace["relation"],
            "qwdc_entity_status": entity_trace["status"],
            "qwdc_subject_slots": entity_trace["subject_slots"],
            "qwdc_object_slots": entity_trace["object_slots"],
            "qwdc_relation_slots": entity_trace["relation_slots"],
            "qwdc_control_slots": entity_trace["control_slots"],
            "qwdc_entity_groundedness": entity_trace["groundedness"].tolist(),
            "qwdc_entity_support": entity_trace["support"].tolist(),
            "qwdc_entity_contradiction": entity_trace["contradiction"].tolist(),
            "qwdc_subject_overlap": entity_trace["subject_overlap"].tolist(),
            "qwdc_object_overlap": entity_trace["object_overlap"].tolist(),
            "qwdc_subject_negative_overlap": entity_trace["subject_negative_overlap"].tolist(),
            "qwdc_object_negative_overlap": entity_trace["object_negative_overlap"].tolist(),
        }
    )
    if store_layer_risks or store_formula_family_risks or store_evidence_concentration:
        per_layer_evidence = (
            trace["per_layer_normalized_visual_evidence"]
            * entity_trace["spatial_reliability"][None, None, :]
        )
        per_layer_evidence = per_layer_evidence / (
            per_layer_evidence.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        )
        direct_per_layer_evidence = trace.get("per_layer_direct_visual_evidence")
        if direct_per_layer_evidence is not None:
            direct_per_layer_evidence = (
                direct_per_layer_evidence
                * entity_trace["spatial_reliability"][None, None, :]
            )
            direct_per_layer_evidence = direct_per_layer_evidence / (
                direct_per_layer_evidence.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
            )
        family_risks = formula_family_layer_risks(
            per_layer_evidence,
            trace["layer_gates"].T,
            entity_trace["subject_witness"],
            entity_trace["object_witness"],
            coverage=float(trace["coverage"][prediction_index].item()),
            prediction_index=prediction_index,
            layer_indices=collector.layer_indices,
            per_layer_direct_visual_evidence=direct_per_layer_evidence,
        )
        concentration = evidence_concentration_features(
            per_layer_evidence,
            coverage=float(trace["coverage"][prediction_index].item()),
            prediction_index=prediction_index,
            layer_indices=collector.layer_indices,
        )
        if store_evidence_concentration:
            record["qwdc_evidence_concentration"] = pack_concentration_features(
                concentration,
                layer_indices=collector.layer_indices,
            )
        if store_layer_risks:
            record["qwdc_layer_risks"] = full_wep_layer_risks(
                family_risks,
                original=-float(entity_trace["groundedness"][prediction_index].item()),
            )
        if store_formula_family_risks:
            record["qwdc_formula_family_layer_risks"] = family_risks

    if store_token_maps:
        if store_per_layer_token_maps:
            record["qwdc_per_layer_normalized_visual_evidence"] = trace[
                "per_layer_normalized_visual_evidence"
            ].tolist()
        if token_map_bins and token_map_bins > 0:
            compressed = _compress_visual_maps(
                token_count=len(visual_indices),
                bins=int(token_map_bins),
                image_size=(visuals[0].height, visuals[0].width) if len(visuals) == 1 else None,
                min_patches=min_patches,
                max_patches=max_patches,
                question_witness=trace["question_witness"],
                subject_witness=entity_trace["subject_witness"],
                object_witness=entity_trace["object_witness"],
                sink_prior=entity_trace["sink_prior"],
                spatial_reliability=entity_trace["spatial_reliability"],
                visual_evidence=trace["visual_evidence"],
                normalized_visual_evidence=trace["normalized_visual_evidence"],
                entity_normalized_visual_evidence=entity_trace["normalized_visual_evidence"],
            )
            record.update(compressed)
        else:
            record["qwdc_visual_token_indices"] = [int(index) for index in visual_indices]
            record["qwdc_question_witness"] = trace["question_witness"].tolist()
            record["qwdc_subject_witness"] = entity_trace["subject_witness"].tolist()
            record["qwdc_object_witness"] = entity_trace["object_witness"].tolist()
            record["qwdc_sink_prior"] = entity_trace["sink_prior"].tolist()
            record["qwdc_spatial_reliability"] = entity_trace["spatial_reliability"].tolist()
            record["qwdc_visual_evidence"] = trace["visual_evidence"].tolist()
            record["qwdc_normalized_visual_evidence"] = trace["normalized_visual_evidence"].tolist()
            record["qwdc_entity_normalized_visual_evidence"] = entity_trace["normalized_visual_evidence"].tolist()
    if store_hidden_probe:
        record.update(collector.hidden_probe_record())
    if store_readout_fidelity:
        record["qwdc_readout_fidelity"] = trace["readout_fidelity"]

    top_k = max(0, min(int(top_k_tokens), len(visual_indices)))
    record["qwdc_top_visual_tokens"] = []
    for candidate_index, candidate in enumerate(candidates):
        evidence = trace["normalized_visual_evidence"][candidate_index]
        ranked = evidence.abs().argsort(descending=True)[:top_k].tolist()
        record["qwdc_top_visual_tokens"].append(
            {
                "candidate": candidate,
                "tokens": [
                    {
                        "visual_index": int(slot),
                        "sequence_index": int(visual_indices[slot]),
                        "evidence": float(evidence[slot].item()),
                        "question_weight": float(trace["question_witness"][slot].item()),
                    }
                    for slot in ranked
                ],
            }
        )
    return record


def _compress_visual_maps(
    *,
    token_count: int,
    bins: int,
    image_size,
    min_patches: int,
    max_patches: int,
    question_witness,
    subject_witness,
    object_witness,
    sink_prior,
    spatial_reliability,
    visual_evidence,
    normalized_visual_evidence,
    entity_normalized_visual_evidence,
) -> dict[str, Any]:
    import torch

    from recap.qwdc_visual_grid import project_internvl_token_maps

    bins = max(1, int(bins))
    out_size = bins * bins
    projection = "internvl_tiled_thumbnail"

    def project(values):
        nonlocal projection
        if image_size is not None:
            try:
                return project_internvl_token_maps(
                    values,
                    image_size=image_size,
                    min_patches=min_patches,
                    max_patches=max_patches,
                    output_bins=bins,
                ).to(values.device)
            except ValueError:
                projection = "linear_fallback"
        h = max(1, int(round(math.sqrt(max(token_count, 1)))))
        w = max(1, math.ceil(max(token_count, 1) / h))
        slots = [
            min(bins - 1, int((slot // w) * bins / h)) * bins
            + min(bins - 1, int((slot % w) * bins / w))
            for slot in range(token_count)
        ]
        slot_tensor = torch.tensor(slots, dtype=torch.long, device=values.device)
        rows = values.float().reshape(-1, token_count)
        compressed_rows = []
        for row in rows:
            compressed = torch.zeros(out_size, dtype=row.dtype, device=row.device)
            compressed.scatter_add_(0, slot_tensor, row)
            compressed_rows.append(compressed)
        result = torch.stack(compressed_rows)
        return result[0] if values.ndim == 1 else result

    def compress_1d(values, *, nonnegative: bool = False, renorm: bool = False):
        values = project(values.float())
        if nonnegative:
            values = values.clamp_min(0)
        if renorm:
            values = values / values.sum().abs().clamp_min(1e-12)
        return values.detach().cpu().tolist()

    def compress_2d(values, *, renorm_abs: bool = False):
        compressed = project(values.float())
        if renorm_abs:
            compressed = compressed / compressed.abs().sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return compressed.detach().cpu().tolist()

    return {
        "qwdc_original_visual_token_count": int(token_count),
        "qwdc_visual_map_bins": int(bins),
        "qwdc_visual_projection": projection,
        "qwdc_image_grid_thw": [[1, bins, bins]],
        "qwdc_visual_token_indices": list(range(out_size)),
        "qwdc_question_witness": compress_1d(question_witness, nonnegative=True, renorm=True),
        "qwdc_subject_witness": compress_1d(subject_witness, nonnegative=True, renorm=True),
        "qwdc_object_witness": compress_1d(object_witness, nonnegative=True, renorm=True),
        "qwdc_sink_prior": compress_1d(sink_prior, nonnegative=True, renorm=True),
        "qwdc_spatial_reliability": compress_1d(spatial_reliability, nonnegative=True, renorm=True),
        "qwdc_visual_evidence": compress_2d(visual_evidence),
        "qwdc_normalized_visual_evidence": compress_2d(normalized_visual_evidence, renorm_abs=True),
        "qwdc_entity_normalized_visual_evidence": compress_2d(
            entity_normalized_visual_evidence, renorm_abs=True
        ),
    }


def _build_prefill_inputs(
    processor,
    *,
    prompt_text: str,
    visuals: list[Image.Image],
    pixel_cache: dict[tuple[int, int, int], tuple[Any, int]],
    min_patches: int,
    max_patches: int,
    torch_module,
):
    if len(visuals) == 1:
        return _internvl_inputs_with_cached_images(
            processor,
            [prompt_text],
            [visuals[0]],
            pixel_cache=pixel_cache,
            min_patches=min_patches,
            max_patches=max_patches,
            torch_module=torch_module,
            padding=False,
        )
    processor_kwargs = {"min_patches": min_patches, "max_patches": max_patches}
    image_inputs = visuals or None
    tokenizer = getattr(processor, "tokenizer", None)
    old_padding_side = getattr(tokenizer, "padding_side", None)
    if tokenizer is not None:
        tokenizer.padding_side = "right"
    try:
        return processor(images=image_inputs, text=prompt_text, return_tensors="pt", **processor_kwargs)
    finally:
        if tokenizer is not None and old_padding_side is not None:
            tokenizer.padding_side = old_padding_side


def _visual_indices(model, sequence_ids: Sequence[int]) -> list[int]:
    image_token_id = getattr(model.config, "image_token_id", None)
    token_ids = {int(token_id) for token_id in (image_token_id,) if token_id is not None}
    return [index for index, token_id in enumerate(sequence_ids) if int(token_id) in token_ids]
