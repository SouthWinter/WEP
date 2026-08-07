"""Qwen3-VL backend for entity-factored QWDC-Flow v2."""

from __future__ import annotations

from typing import Any, Sequence

from tqdm import tqdm

from recap.images import validate_probe_images
from recap.qwdc import calibrated_logits, candidate_margins, find_subsequence
from recap.qwdc_entity import (
    aggregate_entity_grounding,
    build_entity_witness,
    extract_relation_entities,
    locate_entity_slots,
    relation_phrase,
)
from recap.qwdc_evidence_concentration import (
    evidence_concentration_features,
    pack_concentration_features,
)
from recap.qwdc_formula_family import formula_family_layer_risks, full_wep_layer_risks
from recap.qwen_qwdc_backend import _QWDCQwenCollector, _build_messages, _visual_indices
from recap.scoring import score_probe


def score_probes_with_qwen_qwdc_entity(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    alpha: float = 0.0,
    layer_start_fraction: float = 2.0 / 3.0,
    sink_strength: float = 1.0,
    contradiction_weight: float = 1.0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    attn_implementation: str | None = None,
    min_pixels: int = 50176,
    max_pixels: int = 50176,
    use_fast_processor: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    target_delimiter: str = " ",
    store_layer_risks: bool = False,
    store_candidate_layer_risks: bool = False,
    store_formula_family_risks: bool = False,
    store_evidence_concentration: bool = False,
    store_token_maps: bool = False,
    store_hidden_probe: bool = False,
    hidden_probe_all_layers: bool = False,
    hidden_probe_dim_per_layer: int = 16,
    hidden_probe_seed: int = 1729,
    store_readout_fidelity: bool = False,
    top_k_tokens: int = 10,
    debug_forward: bool = False,
    strict_images: bool = True,
) -> list[dict[str, Any]]:
    return list(
        iter_score_probes_with_qwen_qwdc_entity(
            probes,
            pretrained=pretrained,
            candidates=candidates,
            probe_name=probe_name,
            alpha=alpha,
            layer_start_fraction=layer_start_fraction,
            sink_strength=sink_strength,
            contradiction_weight=contradiction_weight,
            device=device,
            device_map=device_map,
            dtype=dtype,
            attn_implementation=attn_implementation,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            use_fast_processor=use_fast_processor,
            system_prompt=system_prompt,
            target_delimiter=target_delimiter,
            store_layer_risks=store_layer_risks,
            store_candidate_layer_risks=store_candidate_layer_risks,
            store_formula_family_risks=store_formula_family_risks,
            store_evidence_concentration=store_evidence_concentration,
            store_token_maps=store_token_maps,
            store_hidden_probe=store_hidden_probe,
            hidden_probe_all_layers=hidden_probe_all_layers,
            hidden_probe_dim_per_layer=hidden_probe_dim_per_layer,
            hidden_probe_seed=hidden_probe_seed,
            store_readout_fidelity=store_readout_fidelity,
            top_k_tokens=top_k_tokens,
            debug_forward=debug_forward,
            strict_images=strict_images,
        )
    )


def iter_score_probes_with_qwen_qwdc_entity(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    alpha: float = 0.0,
    layer_start_fraction: float = 2.0 / 3.0,
    sink_strength: float = 1.0,
    contradiction_weight: float = 1.0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    attn_implementation: str | None = None,
    min_pixels: int = 50176,
    max_pixels: int = 50176,
    use_fast_processor: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    target_delimiter: str = " ",
    store_layer_risks: bool = False,
    store_candidate_layer_risks: bool = False,
    store_formula_family_risks: bool = False,
    store_evidence_concentration: bool = False,
    store_token_maps: bool = False,
    store_hidden_probe: bool = False,
    hidden_probe_all_layers: bool = False,
    hidden_probe_dim_per_layer: int = 16,
    hidden_probe_seed: int = 1729,
    store_readout_fidelity: bool = False,
    top_k_tokens: int = 10,
    debug_forward: bool = False,
    strict_images: bool = True,
):
    import torch

    from recap.qwen_direct_backend import _load_qwen_direct

    selected = [probe for probe in probes if not probe_name or str(probe.get("probe", "")) == probe_name]
    report = validate_probe_images(selected)
    if strict_images and report["missing_visual_count"]:
        raise FileNotFoundError(f"Missing images for QWDC-Entity probes: {report}")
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
    for probe in tqdm(selected, desc="QWDC-Entity Qwen prefill"):
        yield _score_entity_probe(
            probe,
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            process_vision_info=process_vision_info,
            input_device=input_device,
            candidates=list(candidates),
            alpha=alpha,
            layer_start_fraction=layer_start_fraction,
            sink_strength=sink_strength,
            contradiction_weight=contradiction_weight,
            system_prompt=system_prompt,
            target_delimiter=target_delimiter,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            store_layer_risks=store_layer_risks,
            store_candidate_layer_risks=store_candidate_layer_risks,
            store_formula_family_risks=store_formula_family_risks,
            store_evidence_concentration=store_evidence_concentration,
            store_token_maps=store_token_maps,
            store_hidden_probe=store_hidden_probe,
            hidden_probe_all_layers=hidden_probe_all_layers,
            hidden_probe_dim_per_layer=hidden_probe_dim_per_layer,
            hidden_probe_seed=hidden_probe_seed,
            store_readout_fidelity=store_readout_fidelity,
            top_k_tokens=top_k_tokens,
            debug_forward=debug_forward,
            strict_images=strict_images,
        )


def _score_entity_probe(
    probe: dict[str, Any],
    *,
    model,
    processor,
    tokenizer,
    process_vision_info,
    input_device,
    candidates: list[str],
    alpha: float,
    layer_start_fraction: float,
    sink_strength: float,
    contradiction_weight: float,
    system_prompt: str,
    target_delimiter: str,
    min_pixels: int,
    max_pixels: int,
    store_layer_risks: bool,
    store_candidate_layer_risks: bool,
    store_formula_family_risks: bool,
    store_evidence_concentration: bool,
    store_token_maps: bool,
    store_hidden_probe: bool,
    hidden_probe_all_layers: bool,
    hidden_probe_dim_per_layer: int,
    hidden_probe_seed: int,
    store_readout_fidelity: bool,
    top_k_tokens: int,
    debug_forward: bool,
    strict_images: bool,
) -> dict[str, Any]:
    import torch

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
    active_length = int(inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))[0].sum().item())
    sequence_ids = inputs["input_ids"][0, :active_length].tolist()
    question_ids = tokenizer.encode(context, add_special_tokens=False)
    question_start, question_end = find_subsequence(sequence_ids, question_ids)
    question_indices = list(range(question_start, question_end))
    visual_indices = _visual_indices(model, sequence_ids)
    if not visual_indices:
        raise ValueError(f"Probe {probe.get('sample_id')} has no visual tokens")

    subject, obj, relation = extract_relation_entities(probe)
    subject_slots = locate_entity_slots(context, subject, tokenizer, question_ids)
    object_slots = locate_entity_slots(context, obj, tokenizer, question_ids)
    relation_slots = locate_entity_slots(context, relation_phrase(relation), tokenizer, question_ids)
    excluded = set(subject_slots) | set(object_slots) | set(relation_slots)
    control_slots = [index for index in range(len(question_indices)) if index not in excluded]
    entity_status = "ok" if subject_slots and object_slots else "fallback_question"

    candidate_ids = []
    for candidate in candidates:
        token_ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Candidate {candidate!r} must map to one token, got {len(token_ids)}")
        candidate_ids.append(int(token_ids[0]))

    collector = _QWDCQwenCollector(
        model=model,
        sequence_length=active_length,
        visual_indices=visual_indices,
        question_indices=question_indices,
        decision_index=active_length - 1,
        candidate_token_ids=candidate_ids,
        layer_start_fraction=layer_start_fraction,
        store_hidden_probe=store_hidden_probe,
        hidden_probe_all_layers=hidden_probe_all_layers,
        hidden_probe_dim_per_layer=hidden_probe_dim_per_layer,
        hidden_probe_seed=hidden_probe_seed,
        store_readout_fidelity=store_readout_fidelity,
    )
    if debug_forward:
        print(
            f"[QWDC-Entity] {probe.get('sample_id')} subject={subject!r}:{subject_slots} "
            f"object={obj!r}:{object_slots} relation={relation!r}:{relation_slots} control={control_slots}",
            flush=True,
        )
    try:
        collector.install()
        with torch.inference_mode():
            outputs = model(**inputs, use_cache=False, logits_to_keep=1)
    finally:
        collector.remove()

    logits = outputs.logits[0, -1, candidate_ids].float().detach().cpu()
    v1 = collector.finalize(logits)
    token_binding = v1["token_binding"]
    if entity_status == "ok":
        subject_result = build_entity_witness(
            token_binding, subject_slots, control_slots, sink_strength=sink_strength
        )
        object_result = build_entity_witness(token_binding, object_slots, control_slots, sink_strength=sink_strength)
        sink_prior = 0.5 * (subject_result["sink_prior"] + object_result["sink_prior"])
        subject_witness = subject_result["debiased"]
        object_witness = object_result["debiased"]
    else:
        subject_witness = v1["question_witness"]
        object_witness = v1["question_witness"]
        sink_prior = torch.zeros_like(subject_witness)

    entity = aggregate_entity_grounding(
        v1["visual_evidence"],
        v1["coverage"],
        subject_witness,
        object_witness,
        sink_prior,
        contradiction_weight=contradiction_weight,
    )
    adjusted = calibrated_logits(logits, entity["groundedness"], alpha=alpha)
    raw_index = int(logits.argmax().item())
    adjusted_index = int(adjusted.argmax().item())

    if candidates == ["yes", "no"]:
        record = score_probe(probe, yes_loss=-float(logits[0]), no_loss=-float(logits[1]))
    else:
        target = str(probe.get("target_answer", probe.get("answer", ""))).lower()
        record = {
            "sample_id": str(probe["sample_id"]),
            "probe": probe.get("probe", "orig"),
            "dataset": probe.get("dataset", ""),
            "image": probe.get("image", probe.get("image_path", "")),
            "image_id": probe.get("image_id", probe.get("image_group", "")),
            "question": probe.get("question", ""),
            "target_answer": target,
            "pred_answer": candidates[raw_index],
            "correct": candidates[raw_index].lower() == target,
        }
        for key in ("category", "l2_category", "relation", "base_relation"):
            if key in probe:
                record[key] = probe[key]
    target = str(record.get("target_answer", "")).lower()
    record.update(
        {
            "model": "qwen3_vl_qwdc_entity_v2",
            "candidate_labels": candidates,
            "candidate_token_ids": candidate_ids,
            "candidate_logits": logits.tolist(),
            "candidate_margins": candidate_margins(logits).tolist(),
            "qwdc_alpha": float(alpha),
            "qwdc_logits": adjusted.tolist(),
            "qwdc_pred_answer": candidates[adjusted_index],
            "qwdc_correct": candidates[adjusted_index].lower() == target,
            "qwdc_groundedness": entity["groundedness"].tolist(),
            "qwdc_support": entity["support"].tolist(),
            "qwdc_contradiction": entity["contradiction"].tolist(),
            "qwdc_coverage": v1["coverage"].tolist(),
            "qwdc_pred_groundedness": float(entity["groundedness"][raw_index]),
            "qwdc_v1_groundedness": v1["groundedness"].tolist(),
            "qwdc_v1_alignment": v1["alignment"].tolist(),
            "qwdc_entity_subject": subject,
            "qwdc_entity_object": obj,
            "qwdc_entity_relation": relation,
            "qwdc_entity_status": entity_status,
            "qwdc_subject_slots": subject_slots,
            "qwdc_object_slots": object_slots,
            "qwdc_relation_slots": relation_slots,
            "qwdc_control_slots": control_slots,
            "qwdc_subject_overlap": entity["subject_overlap"].tolist(),
            "qwdc_object_overlap": entity["object_overlap"].tolist(),
            "qwdc_subject_negative_overlap": entity["subject_negative_overlap"].tolist(),
            "qwdc_object_negative_overlap": entity["object_negative_overlap"].tolist(),
            "qwdc_layer_indices": collector.layer_indices,
            "qwdc_layer_gates": v1["layer_gates"].T.tolist(),
            "qwdc_single_prefill": True,
        }
    )

    evidence_maps = entity["normalized_visual_evidence"]
    top_k = min(max(0, int(top_k_tokens)), len(visual_indices))
    record["qwdc_top_visual_tokens"] = []
    for candidate_index, candidate in enumerate(candidates):
        evidence = evidence_maps[candidate_index]
        ranked = evidence.abs().argsort(descending=True)[:top_k].tolist()
        record["qwdc_top_visual_tokens"].append(
            {
                "candidate": candidate,
                "tokens": [
                    {
                        "visual_index": int(slot),
                        "sequence_index": int(visual_indices[slot]),
                        "evidence": float(evidence[slot]),
                        "subject_weight": float(subject_witness[slot]),
                        "object_weight": float(object_witness[slot]),
                        "sink_weight": float(sink_prior[slot]),
                    }
                    for slot in ranked
                ],
            }
        )
    if (
        store_layer_risks
        or store_candidate_layer_risks
        or store_formula_family_risks
        or store_evidence_concentration
        or store_token_maps
    ):
        per_layer_evidence = (
            v1["per_layer_visual_evidence"]
            * entity["spatial_reliability"][None, None, :]
        )
        per_layer_evidence = per_layer_evidence / (
            per_layer_evidence.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        )
        direct_per_layer_evidence = v1.get("per_layer_direct_visual_evidence")
        if direct_per_layer_evidence is not None:
            direct_per_layer_evidence = (
                direct_per_layer_evidence
                * entity["spatial_reliability"][None, None, :]
            )
            direct_per_layer_evidence = direct_per_layer_evidence / (
                direct_per_layer_evidence.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
            )
        family_risks = formula_family_layer_risks(
            per_layer_evidence,
            v1["layer_gates"].T,
            subject_witness,
            object_witness,
            coverage=float(v1["coverage"][raw_index]),
            prediction_index=raw_index,
            layer_indices=collector.layer_indices,
            per_layer_direct_visual_evidence=direct_per_layer_evidence,
        )
        concentration = evidence_concentration_features(
            per_layer_evidence,
            coverage=float(v1["coverage"][raw_index]),
            prediction_index=raw_index,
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
                original=-float(entity["groundedness"][raw_index]),
            )
        if store_candidate_layer_risks:
            candidate_layer_groundedness = {"original": entity["groundedness"].tolist()}
            layer_gates = v1["layer_gates"].T
            for candidate_index in range(len(candidates)):
                visual = per_layer_evidence[:, candidate_index, :] * layer_gates[candidate_index, :, None]
                positive = _signed_groundedness(
                    visual,
                    coverage=float(v1["coverage"][candidate_index]),
                    subject=subject_witness,
                    obj=object_witness,
                    contradiction_weight=contradiction_weight,
                )
                negative = _signed_groundedness(
                    -visual,
                    coverage=float(v1["coverage"][candidate_index]),
                    subject=subject_witness,
                    obj=object_witness,
                    contradiction_weight=contradiction_weight,
                )
                for layer, pos_score, neg_score in zip(collector.layer_indices, positive.tolist(), negative.tolist()):
                    candidate_layer_groundedness.setdefault(f"layer{layer}_positive", [0.0] * len(candidates))[
                        candidate_index
                    ] = float(pos_score)
                    candidate_layer_groundedness.setdefault(f"layer{layer}_negative", [0.0] * len(candidates))[
                        candidate_index
                    ] = float(neg_score)
            record["qwdc_candidate_layer_groundedness"] = candidate_layer_groundedness
        if store_formula_family_risks:
            record["qwdc_formula_family_layer_risks"] = family_risks
        if store_token_maps:
            record.update(
                {
                    "qwdc_visual_token_indices": visual_indices,
                    "qwdc_subject_witness": subject_witness.tolist(),
                    "qwdc_object_witness": object_witness.tolist(),
                    "qwdc_sink_prior": sink_prior.tolist(),
                    "qwdc_spatial_reliability": entity["spatial_reliability"].tolist(),
                    "qwdc_normalized_visual_evidence": evidence_maps.tolist(),
                    "qwdc_per_layer_normalized_visual_evidence": per_layer_evidence.tolist(),
                }
            )
    if "image_grid_thw" in inputs:
        record["qwdc_image_grid_thw"] = inputs["image_grid_thw"].detach().cpu().tolist()
    if store_hidden_probe:
        record.update(collector.hidden_probe_record())
    if store_readout_fidelity:
        record["qwdc_readout_fidelity"] = v1["readout_fidelity"]
    return record


def _signed_groundedness(visual, *, coverage: float, subject, obj, contradiction_weight: float):
    import torch

    visual = visual / visual.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
    positive = visual.clamp_min(0.0)
    positive = positive / positive.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    negative = (-visual).clamp_min(0.0)
    negative = negative / negative.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    subject = subject.float().clamp_min(0.0)
    subject = subject / subject.sum().clamp_min(1e-8)
    obj = obj.float().clamp_min(0.0)
    obj = obj / obj.sum().clamp_min(1e-8)
    subject_overlap = torch.minimum(positive, subject[None, :]).sum(dim=-1)
    object_overlap = torch.minimum(positive, obj[None, :]).sum(dim=-1)
    subject_negative = torch.minimum(negative, subject[None, :]).sum(dim=-1)
    object_negative = torch.minimum(negative, obj[None, :]).sum(dim=-1)
    support = torch.minimum(subject_overlap, object_overlap)
    contradiction = torch.maximum(subject_negative, object_negative)
    return float(coverage) * (support - float(contradiction_weight) * contradiction)
