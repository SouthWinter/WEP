"""Single-prefill QWDC scorer for HF LLaVA models."""

from __future__ import annotations

import math
from typing import Any, Sequence

from PIL import Image
from tqdm import tqdm

from recap.images import validate_probe_images
from recap.llava_direct_backend import _format_llava_prompt, _load_llava_direct, _move_inputs, _probe_visuals
from recap.qwdc import (
    aggregate_signed_evidence,
    build_question_witness,
    build_source_provenance,
    calibrated_logits,
    candidate_margins,
    contrastive_directions,
    find_subsequence,
    rmsnorm_readout_direction,
)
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
from recap.qwdc_hidden_probe import project_hidden_state, select_hidden_probe_layers
from recap.qwen_qwdc_backend import _rotate_half
from recap.scoring import score_probe


def score_probes_with_llava_qwdc(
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
    dtype: str = "float16",
    trust_remote_code: bool = False,
    attn_implementation: str | None = "eager",
    chat_template: str | None = None,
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
    top_k_tokens: int = 10,
    debug_forward: bool = False,
    strict_images: bool = True,
) -> list[dict[str, Any]]:
    return list(
        iter_score_probes_with_llava_qwdc(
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
            attn_implementation=attn_implementation,
            chat_template=chat_template,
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
            top_k_tokens=top_k_tokens,
            debug_forward=debug_forward,
            strict_images=strict_images,
        )
    )


def iter_score_probes_with_llava_qwdc(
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
    dtype: str = "float16",
    trust_remote_code: bool = False,
    attn_implementation: str | None = "eager",
    chat_template: str | None = None,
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
    top_k_tokens: int = 10,
    debug_forward: bool = False,
    strict_images: bool = True,
):
    import torch

    selected = [probe for probe in probes if not probe_name or str(probe.get("probe", "")) == probe_name]
    if not _skip_image_validation():
        report = validate_probe_images(selected)
        if strict_images and report["missing_visual_count"]:
            raise FileNotFoundError(f"Missing images for LLaVA-QWDC probes: {report}")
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
    for probe in tqdm(selected, desc="QWDC-LLaVA prefill", disable=_disable_tqdm()):
        yield _score_llava_qwdc_probe(
            probe,
            model=model,
            processor=processor,
            input_device=input_device,
            candidates=list(candidates),
            alpha=alpha,
            layer_start_fraction=layer_start_fraction,
            pretrained=pretrained,
            chat_template=chat_template,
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
            top_k_tokens=top_k_tokens,
            debug_forward=debug_forward,
            strict_images=strict_images,
            visual_cache=cache,
            torch_module=torch,
        )


def _score_llava_qwdc_probe(
    probe: dict[str, Any],
    *,
    model,
    processor,
    input_device,
    candidates: list[str],
    alpha: float,
    layer_start_fraction: float,
    pretrained: str,
    chat_template: str | None,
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
    top_k_tokens: int,
    debug_forward: bool,
    strict_images: bool,
    visual_cache: dict[str, Image.Image],
    torch_module,
) -> dict[str, Any]:
    context = str(probe["question"]).replace("<image>", "")
    visuals = _probe_visuals(probe, strict=strict_images, cache=visual_cache)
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
    tokenizer = processor.tokenizer
    question_start, question_end = _find_question_span(sequence_ids, context, tokenizer)
    question_indices = list(range(question_start, question_end))
    image_token_id = int(getattr(model.config, "image_token_index", 32000))
    visual_indices = [index for index, token_id in enumerate(sequence_ids) if int(token_id) == image_token_id]
    if not visual_indices:
        raise ValueError(f"Probe {probe.get('sample_id')} has no LLaVA image tokens")

    candidate_token_ids = []
    for candidate in candidates:
        token_ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Candidate {candidate!r} maps to {len(token_ids)} tokens, expected one")
        candidate_token_ids.append(int(token_ids[0]))

    collector = _LLaVAQWDCCollector(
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
            f"[QWDC-LLaVA] {probe.get('sample_id')} seq={active_length} visual={len(visual_indices)} "
            f"question={len(question_indices)} layers={collector.layer_indices}",
            flush=True,
        )
    try:
        collector.install()
        with torch_module.inference_mode():
            outputs = model(**inputs, use_cache=False)
    finally:
        collector.remove()

    candidate_logits = outputs.logits[0, -1, candidate_token_ids].float().detach().cpu()
    trace = collector.finalize(candidate_logits)
    entity_trace = _entity_trace_from_question_binding(
        probe,
        context=context,
        tokenizer=tokenizer,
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
            "model": "llava_qwdc_flow",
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
        record["qwdc_visual_token_indices"] = visual_indices
        record["qwdc_question_witness"] = trace["question_witness"].tolist()
        record["qwdc_subject_witness"] = entity_trace["subject_witness"].tolist()
        record["qwdc_object_witness"] = entity_trace["object_witness"].tolist()
        record["qwdc_sink_prior"] = entity_trace["sink_prior"].tolist()
        record["qwdc_spatial_reliability"] = entity_trace["spatial_reliability"].tolist()
        record["qwdc_visual_evidence"] = trace["visual_evidence"].tolist()
        record["qwdc_normalized_visual_evidence"] = trace["normalized_visual_evidence"].tolist()
        record["qwdc_entity_normalized_visual_evidence"] = entity_trace["normalized_visual_evidence"].tolist()
        side = math.isqrt(len(visual_indices))
        if side * side == len(visual_indices):
            record["qwdc_image_grid_thw"] = [[1, side, side]]
            record["qwdc_visual_projection"] = "native_square_grid"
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


def _entity_trace_from_question_binding(
    probe: dict[str, Any],
    *,
    context: str,
    tokenizer,
    question_token_ids: Sequence[int],
    trace: dict[str, Any],
) -> dict[str, Any]:
    import torch

    subject, obj, relation = extract_relation_entities(probe)
    subject_slots = locate_entity_slots(context, subject, tokenizer, question_token_ids)
    object_slots = locate_entity_slots(context, obj, tokenizer, question_token_ids)
    relation_slots = locate_entity_slots(context, relation_phrase(relation), tokenizer, question_token_ids)
    excluded = set(subject_slots) | set(object_slots) | set(relation_slots)
    control_slots = [index for index in range(len(question_token_ids)) if index not in excluded]
    if subject_slots and object_slots:
        subject_result = build_entity_witness(trace["token_binding"], subject_slots, control_slots)
        object_result = build_entity_witness(trace["token_binding"], object_slots, control_slots)
        sink_prior = 0.5 * (subject_result["sink_prior"] + object_result["sink_prior"])
        subject_witness = subject_result["debiased"]
        object_witness = object_result["debiased"]
        status = "ok"
    else:
        subject_witness = trace["question_witness"]
        object_witness = trace["question_witness"]
        sink_prior = torch.zeros_like(subject_witness)
        status = "fallback_question"
    entity = aggregate_entity_grounding(
        trace["visual_evidence"],
        trace["coverage"],
        subject_witness,
        object_witness,
        sink_prior,
    )
    entity.update(
        {
            "subject": subject,
            "object": obj,
            "relation": relation,
            "status": status,
            "subject_slots": subject_slots,
            "object_slots": object_slots,
            "relation_slots": relation_slots,
            "control_slots": control_slots,
            "subject_witness": subject_witness,
            "object_witness": object_witness,
            "sink_prior": sink_prior,
        }
    )
    return entity


class _LLaVAQWDCCollector:
    def __init__(
        self,
        *,
        model,
        sequence_length: int,
        visual_indices: Sequence[int],
        question_indices: Sequence[int],
        decision_index: int,
        candidate_token_ids: Sequence[int],
        layer_start_fraction: float,
        store_hidden_probe: bool = False,
        hidden_probe_all_layers: bool = False,
        hidden_probe_dim_per_layer: int = 16,
        hidden_probe_seed: int = 1729,
        store_readout_fidelity: bool = False,
    ) -> None:
        self.model = model
        self.language_model = model.language_model
        self.layers = list(self.language_model.layers)
        start = min(len(self.layers) - 1, int(math.floor(len(self.layers) * layer_start_fraction)))
        self.layer_indices = list(range(start, len(self.layers)))
        self.sequence_length = int(sequence_length)
        self.visual_indices = list(visual_indices)
        self.question_indices = list(question_indices)
        self.decision_index = int(decision_index)
        self.query_indices = self.question_indices + [self.decision_index]
        self.candidate_token_ids = list(candidate_token_ids)
        self.final_norm_weight = self.language_model.norm.weight.detach()
        self.final_norm_eps = float(getattr(self.language_model.norm, "variance_epsilon", 1e-6))
        self.candidate_weights = model.lm_head.weight[self.candidate_token_ids].detach()
        self.handles = []
        self.cache: dict[int, dict[str, Any]] = {index: {} for index in self.layer_indices}
        self.binding_mass: list[Any] = []
        self.question_read_mass: list[Any] = []
        self.visual_read_mass: list[Any] = []
        self.total_read_mass: list[Any] = []
        self.source_contributions: list[Any] = []
        self.store_readout_fidelity = bool(store_readout_fidelity)
        self.readout_fidelity: list[dict[str, Any]] = []
        self.pre_margins: dict[int, Any] = {}
        self.post_margins: dict[int, Any] = {}
        self.store_hidden_probe = bool(store_hidden_probe)
        self.hidden_probe_all_layers = bool(hidden_probe_all_layers)
        self.hidden_probe_dim_per_layer = int(hidden_probe_dim_per_layer)
        self.hidden_probe_seed = int(hidden_probe_seed)
        if self.store_hidden_probe and self.hidden_probe_dim_per_layer < 0:
            raise ValueError("hidden_probe_dim_per_layer must be nonnegative")
        self.hidden_probe_layers = (
            (
                list(range(len(self.layers)))
                if self.hidden_probe_all_layers
                else select_hidden_probe_layers(len(self.layers), range(len(self.layers)))
            )
            if self.store_hidden_probe
            else []
        )
        self.hidden_probe_features: dict[int, Any] = {}
        self.hidden_probe_context_features: dict[int, Any] = {}
        self.hidden_probe_margins: dict[int, Any] = {}

    def install(self) -> None:
        for layer_index in self.layer_indices:
            layer = self.layers[layer_index]
            attention = layer.self_attn
            self.handles.extend(
                [
                    layer.register_forward_pre_hook(self._layer_pre_hook(layer_index), with_kwargs=True),
                    layer.register_forward_hook(self._layer_post_hook(layer_index), with_kwargs=True),
                    attention.register_forward_pre_hook(self._attention_pre_hook(layer_index), with_kwargs=True),
                    attention.register_forward_hook(self._attention_post_hook(layer_index), with_kwargs=True),
                    attention.q_proj.register_forward_hook(self._store_projection_hook(layer_index, "query_proj", query_only=True)),
                    attention.k_proj.register_forward_hook(self._store_projection_hook(layer_index, "key_proj")),
                    attention.v_proj.register_forward_hook(self._store_projection_hook(layer_index, "value_proj")),
                ]
            )
        for layer_index in self.hidden_probe_layers:
            if layer_index not in self.layer_indices:
                self.handles.append(
                    self.layers[layer_index].register_forward_hook(self._hidden_only_post_hook(layer_index))
                )

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _store_projection_hook(self, layer_index: int, name: str, *, query_only: bool = False):
        def hook(_module, _args, output):
            if query_only:
                self.cache[layer_index][name] = output[:, self.query_indices].detach()
            else:
                self.cache[layer_index][name] = output[:, : self.sequence_length].detach()

        return hook

    def _layer_pre_hook(self, layer_index: int):
        def hook(_module, args, kwargs):
            hidden_states = args[0] if args else kwargs["hidden_states"]
            hidden = hidden_states[0, self.decision_index].detach()
            self.cache[layer_index]["pre_hidden"] = hidden
            self.pre_margins[layer_index] = self._margins_from_hidden(hidden).cpu()

        return hook

    def _layer_post_hook(self, layer_index: int):
        def hook(_module, _args, _kwargs, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            hidden = hidden_states[0, self.decision_index].detach()
            self.post_margins[layer_index] = self._margins_from_hidden(hidden).cpu()
            if self.store_hidden_probe and layer_index in self.hidden_probe_layers:
                self._capture_hidden_probe(layer_index, hidden_states)

        return hook

    def _hidden_only_post_hook(self, layer_index: int):
        def hook(_module, _args, output):
            hidden_states = output[0] if isinstance(output, tuple) else output
            self._capture_hidden_probe(layer_index, hidden_states)

        return hook

    def _capture_hidden_probe(self, layer_index: int, hidden_states) -> None:
        hidden = hidden_states[0, self.decision_index].detach()
        image_pool = hidden_states[0, self.visual_indices].detach().float().mean(dim=0)
        question_pool = hidden_states[0, self.question_indices].detach().float().mean(dim=0)
        if self.hidden_probe_dim_per_layer == 0:
            decision = hidden.detach().float().cpu()
            image = image_pool.cpu()
            question = question_pool.cpu()
        else:
            decision = project_hidden_state(
                hidden,
                output_dim=self.hidden_probe_dim_per_layer,
                seed=self.hidden_probe_seed,
                layer_index=layer_index,
                stream_index=0,
            ).cpu()
            image = project_hidden_state(
                image_pool,
                output_dim=self.hidden_probe_dim_per_layer,
                seed=self.hidden_probe_seed,
                layer_index=layer_index,
                stream_index=1,
            ).cpu()
            question = project_hidden_state(
                question_pool,
                output_dim=self.hidden_probe_dim_per_layer,
                seed=self.hidden_probe_seed,
                layer_index=layer_index,
                stream_index=2,
            ).cpu()
        self.hidden_probe_features[layer_index] = decision
        self.hidden_probe_context_features[layer_index] = (image, question)
        self.hidden_probe_margins[layer_index] = self._margins_from_hidden(hidden).cpu()

    def _attention_pre_hook(self, layer_index: int):
        def hook(_module, _args, kwargs):
            self.cache[layer_index]["position_embeddings"] = kwargs["position_embeddings"]

        return hook

    def _attention_post_hook(self, layer_index: int):
        def hook(module, _args, _kwargs, _output):
            import torch

            cache = self.cache[layer_index]
            query = cache["query_proj"]
            key = cache["key_proj"]
            value = cache["value_proj"]
            batch_size, query_length, _ = query.shape
            key_length = key.shape[1]
            num_heads = module.q_proj.out_features // module.head_dim
            num_key_value_heads = module.k_proj.out_features // module.head_dim
            query = query.view(batch_size, query_length, num_heads, module.head_dim).transpose(1, 2)
            key = key.view(batch_size, key_length, num_key_value_heads, module.head_dim).transpose(1, 2)
            value = value.view(batch_size, key_length, num_key_value_heads, module.head_dim).transpose(1, 2)
            cos, sin = cache["position_embeddings"]
            query_cos = cos[:, self.query_indices].unsqueeze(1)
            query_sin = sin[:, self.query_indices].unsqueeze(1)
            key_cos = cos[:, : self.sequence_length].unsqueeze(1)
            key_sin = sin[:, : self.sequence_length].unsqueeze(1)
            query = query * query_cos + _rotate_half(query) * query_sin
            key = key * key_cos + _rotate_half(key) * key_sin
            groups = num_heads // max(1, num_key_value_heads)
            if groups > 1:
                key = key.repeat_interleave(groups, dim=1)
                value = value.repeat_interleave(groups, dim=1)
            scores = torch.matmul(query.float(), key.float().transpose(-1, -2)) * float(module.scaling)
            key_positions = torch.arange(self.sequence_length, device=scores.device)
            query_positions = torch.tensor(self.query_indices, device=scores.device)
            causal = key_positions[None, :] <= query_positions[:, None]
            scores = scores.masked_fill(~causal[None, None, :, :], torch.finfo(scores.dtype).min)
            attention = torch.softmax(scores, dim=-1)

            output_blocks = module.o_proj.weight.detach().float().view(module.o_proj.weight.shape[0], num_heads, module.head_dim)
            head_scale = output_blocks.square().sum(dim=(0, 2)).sqrt() / math.sqrt(module.head_dim)
            value_strength = value[0].float().norm(dim=-1) * head_scale[:, None]
            weighted_strength = attention[0] * value_strength[:, None, :]
            question_rows = weighted_strength[:, : len(self.question_indices), :]
            self.binding_mass.append(question_rows[:, :, self.visual_indices].sum(dim=0).cpu())
            self.visual_read_mass.append(question_rows[:, :, self.visual_indices].sum(dim=(0, 2)).cpu())
            self.total_read_mass.append(question_rows.sum(dim=(0, 2)).cpu())
            decision_row = weighted_strength[:, -1, :]
            self.question_read_mass.append(decision_row[:, self.question_indices].sum(dim=0).cpu())

            pre_hidden = cache["pre_hidden"]
            candidate_weights = self.candidate_weights.to(pre_hidden.device, dtype=torch.float32)
            local_logits = self._candidate_logits_from_hidden(pre_hidden)
            directions = contrastive_directions(candidate_weights, local_logits)
            norm_weight = self.final_norm_weight.to(pre_hidden.device, dtype=torch.float32)
            readout = rmsnorm_readout_direction(pre_hidden, directions, norm_weight, self.final_norm_eps)
            head_readout = torch.einsum("cd,dhm->chm", readout, output_blocks)
            value_dot = torch.einsum("chm,hnm->chn", head_readout, value[0].float())
            contributions = (value_dot * attention[0, :, -1, :][None, :, :]).sum(dim=1)
            self.source_contributions.append(contributions.cpu())
            if self.store_readout_fidelity:
                from recap.qwdc_readout_fidelity import local_readout_fidelity

                attention_states = _output[0] if isinstance(_output, tuple) else _output
                attention_update = attention_states[0, self.decision_index].detach().float()
                if module.o_proj.bias is not None:
                    attention_update = attention_update - module.o_proj.bias.detach().float()
                self.readout_fidelity.append(
                    local_readout_fidelity(
                        pre_hidden=pre_hidden,
                        attention_output=attention_update,
                        source_contributions=contributions,
                        readout=readout,
                        candidate_logits_before=local_logits,
                        candidate_logits_after=self._candidate_logits_from_hidden(
                            pre_hidden.float() + attention_update
                        ),
                    )
                )
            self.cache[layer_index] = {}

        return hook

    def _candidate_logits_from_hidden(self, hidden):
        import torch

        hidden_f = hidden.float()
        norm_weight = self.final_norm_weight.to(hidden.device, dtype=torch.float32)
        normalized = hidden_f * torch.rsqrt(hidden_f.square().mean() + self.final_norm_eps) * norm_weight
        weights = self.candidate_weights.to(hidden.device, dtype=torch.float32)
        return torch.mv(weights, normalized)

    def _margins_from_hidden(self, hidden):
        return candidate_margins(self._candidate_logits_from_hidden(hidden))

    def hidden_probe_record(self) -> dict[str, Any]:
        if not self.store_hidden_probe:
            return {}
        missing = [layer for layer in self.hidden_probe_layers if layer not in self.hidden_probe_features]
        if missing:
            raise RuntimeError(f"Missing hidden-probe features for layers {missing}")
        missing_margins = [layer for layer in self.hidden_probe_layers if layer not in self.hidden_probe_margins]
        if missing_margins:
            raise RuntimeError(f"Missing hidden-probe candidate margins for layers {missing_margins}")
        missing_context = [
            layer for layer in self.hidden_probe_layers
            if layer not in self.hidden_probe_context_features
        ]
        if missing_context:
            raise RuntimeError(f"Missing hidden-probe context features for layers {missing_context}")
        if self.hidden_probe_dim_per_layer == 0:
            return {
                "qwdc_hidden_probe_layers": list(self.hidden_probe_layers),
                "qwdc_hidden_probe_dim_per_layer": int(
                    self.hidden_probe_features[self.hidden_probe_layers[0]].numel()
                ),
                "_qwdc_raw_hidden_probe": {
                    "layers": list(self.hidden_probe_layers),
                    "states": [
                        [
                            self.hidden_probe_features[layer].tolist(),
                            self.hidden_probe_context_features[layer][0].tolist(),
                            self.hidden_probe_context_features[layer][1].tolist(),
                        ]
                        for layer in self.hidden_probe_layers
                    ],
                },
            }
        features = []
        context_features = []
        for layer in self.hidden_probe_layers:
            features.extend(float(value) for value in self.hidden_probe_features[layer].tolist())
            image, question = self.hidden_probe_context_features[layer]
            context_features.extend(float(value) for value in image.tolist())
            context_features.extend(float(value) for value in question.tolist())
        return {
            "qwdc_hidden_probe_layers": list(self.hidden_probe_layers),
            "qwdc_hidden_probe_dim_per_layer": self.hidden_probe_dim_per_layer,
            "qwdc_hidden_probe_seed": self.hidden_probe_seed,
            "qwdc_hidden_probe_features": features,
            "qwdc_hidden_probe_context_streams": ["image", "question"],
            "qwdc_hidden_probe_context_features": context_features,
            "qwdc_hidden_probe_candidate_margins": [
                [float(value) for value in self.hidden_probe_margins[layer].tolist()]
                for layer in self.hidden_probe_layers
            ],
        }

    def finalize(self, final_candidate_logits):
        import torch

        expected_layers = len(self.layer_indices)
        for name, values in (
            ("binding_mass", self.binding_mass),
            ("question_read_mass", self.question_read_mass),
            ("source_contributions", self.source_contributions),
        ):
            if len(values) != expected_layers:
                raise RuntimeError(f"QWDC-LLaVA expected {expected_layers} {name} tensors, got {len(values)}")
        witness = build_question_witness(
            torch.stack(self.binding_mass),
            torch.stack(self.question_read_mass),
            torch.stack(self.visual_read_mass),
            torch.stack(self.total_read_mass),
        )
        provenance = build_source_provenance(
            sequence_length=self.sequence_length,
            visual_indices=self.visual_indices,
            question_indices=self.question_indices,
            token_binding=witness["token_binding"],
            visual_fraction=witness["visual_fraction"],
        )
        first_layer = self.layer_indices[0]
        margin_rows = [self.pre_margins[first_layer]]
        margin_rows.extend(self.post_margins[index] for index in self.layer_indices)
        layer_margins = torch.stack(margin_rows)
        layer_margins[-1] = candidate_margins(final_candidate_logits)
        result = aggregate_signed_evidence(
            torch.stack(self.source_contributions),
            provenance,
            layer_margins,
            witness["question_witness"],
            visual_indices=self.visual_indices,
        )
        result.update(witness)
        result["source_provenance"] = provenance
        if self.store_readout_fidelity:
            from recap.qwdc_readout_fidelity import pack_readout_fidelity

            result["readout_fidelity"] = pack_readout_fidelity(
                self.layer_indices,
                self.readout_fidelity,
            )
        return result


def _model_dtype(model):
    dtype = getattr(model, "dtype", None)
    if dtype is not None:
        return dtype
    for parameter in model.parameters():
        return parameter.dtype
    return None


def _question_signed_groundedness(visual, *, coverage: float, witness):
    import torch

    visual = visual / visual.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
    positive = visual.clamp_min(0.0)
    positive = positive / positive.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    negative = (-visual).clamp_min(0.0)
    negative = negative / negative.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    q = witness.float().clamp_min(0.0)
    q = q / q.sum().clamp_min(1e-8)
    support = torch.einsum("v,lv->l", q, positive)
    contradiction = torch.einsum("v,lv->l", q, negative)
    return float(coverage) * (support - contradiction)


def _find_question_span(sequence_ids: Sequence[int], context: str, tokenizer) -> tuple[int, int]:
    variants = [
        context,
        context.strip(),
        " " + context.strip(),
        "\n" + context.strip(),
        context.strip() + " ",
    ]
    last_error: Exception | None = None
    for variant in variants:
        token_ids = tokenizer.encode(variant, add_special_tokens=False)
        if not token_ids:
            continue
        try:
            return find_subsequence(sequence_ids, token_ids)
        except ValueError as exc:
            last_error = exc
    raise ValueError(f"Could not locate question span for context={context!r}") from last_error


def _disable_tqdm() -> bool:
    import os

    return str(os.environ.get("TQDM_DISABLE", "")).lower() in {"1", "true", "yes"}


def _skip_image_validation() -> bool:
    import os

    return str(os.environ.get("RECAP_SKIP_IMAGE_VALIDATION", "")).lower() in {"1", "true", "yes"}
