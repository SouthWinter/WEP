"""Single-prefill QWDC-Flow backend for Hugging Face Qwen3-VL.

The backend hooks the language self-attention projections and recomputes only
the question and decision query rows.  It does not materialize full attention
maps and it never calls backward.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from PIL import Image
from tqdm import tqdm

from recap.images import encode_image_data_url, probe_to_visual, validate_probe_images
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
from recap.qwdc_hidden_probe import project_hidden_state, select_hidden_probe_layers
from recap.scoring import score_probe


def score_probes_with_qwen_qwdc(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    alpha: float = 0.0,
    layer_start_fraction: float = 2.0 / 3.0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    attn_implementation: str | None = None,
    min_pixels: int = 50176,
    max_pixels: int = 50176,
    use_fast_processor: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    target_delimiter: str = " ",
    store_token_maps: bool = False,
    store_hidden_probe: bool = False,
    hidden_probe_all_layers: bool = False,
    hidden_probe_dim_per_layer: int = 16,
    hidden_probe_seed: int = 1729,
    top_k_tokens: int = 10,
    debug_forward: bool = False,
    strict_images: bool = True,
) -> list[dict[str, Any]]:
    """Score visual probes with one prefill each and collect QWDC evidence."""

    import torch

    from recap.qwen_direct_backend import _load_qwen_direct

    selected = [probe for probe in probes if not probe_name or str(probe.get("probe", "")) == probe_name]
    image_report = validate_probe_images(selected)
    if strict_images and image_report["missing_visual_count"]:
        raise FileNotFoundError(f"Missing images for QWDC visual probes: {image_report}")
    if not 0.0 <= layer_start_fraction < 1.0:
        raise ValueError("layer_start_fraction must be in [0, 1)")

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

    scored: list[dict[str, Any]] = []
    for probe in tqdm(selected, desc="QWDC-Qwen prefill"):
        record = _score_qwdc_probe(
            probe,
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            process_vision_info=process_vision_info,
            input_device=input_device,
            candidates=list(candidates),
            alpha=alpha,
            layer_start_fraction=layer_start_fraction,
            system_prompt=system_prompt,
            target_delimiter=target_delimiter,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            store_token_maps=store_token_maps,
            store_hidden_probe=store_hidden_probe,
            hidden_probe_all_layers=hidden_probe_all_layers,
            hidden_probe_dim_per_layer=hidden_probe_dim_per_layer,
            hidden_probe_seed=hidden_probe_seed,
            top_k_tokens=top_k_tokens,
            debug_forward=debug_forward,
            strict_images=strict_images,
        )
        record["model"] = "qwen3_vl_qwdc_flow"
        record["pretrained"] = pretrained
        scored.append(record)
    return scored


def _score_qwdc_probe(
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
    system_prompt: str,
    target_delimiter: str,
    min_pixels: int,
    max_pixels: int,
    store_token_maps: bool,
    store_hidden_probe: bool,
    hidden_probe_all_layers: bool,
    hidden_probe_dim_per_layer: int,
    hidden_probe_seed: int,
    top_k_tokens: int,
    debug_forward: bool,
    strict_images: bool,
) -> dict[str, Any]:
    import torch

    if len(candidates) < 2:
        raise ValueError("QWDC requires at least two candidate labels")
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

    input_ids = inputs["input_ids"][0]
    active_length = int(inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))[0].sum().item())
    sequence_ids = input_ids[:active_length].tolist()
    question_ids = tokenizer.encode(context, add_special_tokens=False)
    question_start, question_end = find_subsequence(sequence_ids, question_ids)
    question_indices = list(range(question_start, question_end))
    visual_indices = _visual_indices(model, sequence_ids)
    if not visual_indices:
        raise ValueError(f"Probe {probe.get('sample_id')} has no image tokens after processing")

    candidate_token_ids = []
    for candidate in candidates:
        token_ids = tokenizer.encode(f"{target_delimiter}{candidate}", add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(
                f"Candidate {candidate!r} maps to {len(token_ids)} tokens. "
                "QWDC single-prefill scoring requires one token per candidate."
            )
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
    )
    if debug_forward:
        print(
            f"[QWDC-Qwen] {probe.get('sample_id')} seq={active_length} visual={len(visual_indices)} "
            f"question={len(question_indices)} layers={collector.layer_indices}",
            flush=True,
        )
    try:
        collector.install()
        with torch.inference_mode():
            outputs = model(**inputs, use_cache=False, logits_to_keep=1)
    finally:
        collector.remove()

    candidate_logits = outputs.logits[0, -1, candidate_token_ids].float().detach().cpu()
    trace = collector.finalize(candidate_logits)
    qwdc_logits = calibrated_logits(candidate_logits, trace["groundedness"], alpha=alpha)
    prediction_index = int(candidate_logits.argmax().item())
    calibrated_index = int(qwdc_logits.argmax().item())

    if candidates == ["yes", "no"]:
        base = score_probe(
            probe,
            yes_loss=-float(candidate_logits[0].item()),
            no_loss=-float(candidate_logits[1].item()),
        )
    else:
        base = {
            "sample_id": str(probe["sample_id"]),
            "probe": probe.get("probe", "orig"),
            "dataset": probe.get("dataset", ""),
            "question": probe.get("question", ""),
            "target_answer": str(probe.get("target_answer", probe.get("answer", ""))),
            "pred_answer": candidates[prediction_index],
        }
        base["correct"] = base["pred_answer"].lower() == base["target_answer"].lower()

    base.update(
        {
            "candidate_labels": candidates,
            "candidate_token_ids": candidate_token_ids,
            "candidate_logits": candidate_logits.tolist(),
            "candidate_margins": candidate_margins(candidate_logits).tolist(),
            "qwdc_alpha": float(alpha),
            "qwdc_logits": qwdc_logits.tolist(),
            "qwdc_pred_answer": candidates[calibrated_index],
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
        }
    )
    target = str(base.get("target_answer", "")).lower()
    base["qwdc_correct"] = candidates[calibrated_index].lower() == target

    top_k = max(0, min(int(top_k_tokens), len(visual_indices)))
    base["qwdc_top_visual_tokens"] = []
    for candidate_index, candidate in enumerate(candidates):
        evidence = trace["normalized_visual_evidence"][candidate_index]
        ranked = evidence.abs().argsort(descending=True)[:top_k].tolist()
        base["qwdc_top_visual_tokens"].append(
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
    if store_token_maps:
        base["qwdc_per_layer_normalized_visual_evidence"] = trace[
            "per_layer_normalized_visual_evidence"
        ].tolist()
        base["qwdc_visual_token_indices"] = visual_indices
        base["qwdc_question_witness"] = trace["question_witness"].tolist()
        base["qwdc_visual_evidence"] = trace["visual_evidence"].tolist()
        base["qwdc_normalized_visual_evidence"] = trace["normalized_visual_evidence"].tolist()
    if store_hidden_probe:
        base.update(collector.hidden_probe_record())
    if "image_grid_thw" in inputs:
        base["qwdc_image_grid_thw"] = inputs["image_grid_thw"].detach().cpu().tolist()
    return base


def _build_messages(
    probe: dict[str, Any],
    *,
    context: str,
    system_prompt: str,
    min_pixels: int,
    max_pixels: int,
    strict_images: bool,
) -> list[dict[str, Any]]:
    visuals = probe_to_visual(probe, strict=strict_images)
    if not isinstance(visuals, list):
        visuals = [visuals]
    content: list[dict[str, Any]] = []
    for visual in visuals:
        if isinstance(visual, Image.Image):
            content.append(
                {
                    "type": "image",
                    "image": encode_image_data_url(visual),
                    "max_pixels": max_pixels,
                    "min_pixels": min_pixels,
                }
            )
    content.append({"type": "text", "text": context})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def _visual_indices(model, sequence_ids: Sequence[int]) -> list[int]:
    token_ids = {
        int(token_id)
        for token_id in (
            getattr(model.config, "image_token_id", None),
            getattr(model.config, "video_token_id", None),
        )
        if token_id is not None
    }
    return [index for index, token_id in enumerate(sequence_ids) if int(token_id) in token_ids]


def _rotate_half(tensor):
    first, second = tensor.chunk(2, dim=-1)
    import torch

    return torch.cat((-second, first), dim=-1)


class _QWDCQwenCollector:
    """Per-example sparse-row collector for Qwen3-VL text attention."""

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
        candidate_weights=None,
        store_hidden_probe: bool = False,
        hidden_probe_all_layers: bool = False,
        hidden_probe_dim_per_layer: int = 16,
        hidden_probe_seed: int = 1729,
        store_readout_fidelity: bool = False,
    ) -> None:
        self.model = model
        self.language_model = getattr(getattr(model, "model", model), "language_model", None)
        if self.language_model is None:
            self.language_model = getattr(model, "language_model", None)
        if self.language_model is None or not hasattr(self.language_model, "layers"):
            raise TypeError("QWDC currently requires a Qwen3-VL language model with decoder layers")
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
        if candidate_weights is None:
            self.candidate_weights = model.lm_head.weight[self.candidate_token_ids].detach()
        else:
            if len(candidate_weights) != len(self.candidate_token_ids):
                raise ValueError("candidate_weights and candidate_token_ids must have the same length")
            self.candidate_weights = candidate_weights.detach()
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
                    attention.q_norm.register_forward_hook(self._store_output_hook(layer_index, "q_norm")),
                    attention.k_norm.register_forward_hook(self._store_output_hook(layer_index, "k_norm")),
                    attention.v_proj.register_forward_hook(self._store_output_hook(layer_index, "value_proj")),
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

    def _store_output_hook(self, layer_index: int, name: str):
        def hook(_module, _args, output):
            if name == "q_norm":
                self.cache[layer_index][name] = output[:, self.query_indices].detach()
            else:
                self.cache[layer_index][name] = output[:, : self.sequence_length].detach()

        return hook

    def _layer_pre_hook(self, layer_index: int):
        def hook(_module, args, _kwargs):
            hidden = args[0][0, self.decision_index].detach()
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
            project = {
                "decision": hidden.detach().float().cpu(),
                "image": image_pool.cpu(),
                "question": question_pool.cpu(),
            }
        else:
            project = {
                "decision": project_hidden_state(
                    hidden,
                    output_dim=self.hidden_probe_dim_per_layer,
                    seed=self.hidden_probe_seed,
                    layer_index=layer_index,
                    stream_index=0,
                ).cpu(),
                "image": project_hidden_state(
                    image_pool,
                    output_dim=self.hidden_probe_dim_per_layer,
                    seed=self.hidden_probe_seed,
                    layer_index=layer_index,
                    stream_index=1,
                ).cpu(),
                "question": project_hidden_state(
                    question_pool,
                    output_dim=self.hidden_probe_dim_per_layer,
                    seed=self.hidden_probe_seed,
                    layer_index=layer_index,
                    stream_index=2,
                ).cpu(),
            }
        self.hidden_probe_features[layer_index] = project["decision"]
        self.hidden_probe_context_features[layer_index] = (
            project["image"],
            project["question"],
        )
        self.hidden_probe_margins[layer_index] = self._margins_from_hidden(hidden).cpu()

    def _attention_pre_hook(self, layer_index: int):
        def hook(_module, _args, kwargs):
            self.cache[layer_index]["position_embeddings"] = kwargs["position_embeddings"]

        return hook

    def _attention_post_hook(self, layer_index: int):
        def hook(module, _args, _kwargs, _output):
            import torch

            cache = self.cache[layer_index]
            q = cache["q_norm"].transpose(1, 2)
            k = cache["k_norm"].transpose(1, 2)
            value = cache["value_proj"]
            batch_size, key_length, _ = value.shape
            value = value.view(batch_size, key_length, -1, module.head_dim).transpose(1, 2)
            cos, sin = cache["position_embeddings"]
            query_cos = cos[:, self.query_indices].unsqueeze(1)
            query_sin = sin[:, self.query_indices].unsqueeze(1)
            key_cos = cos[:, : self.sequence_length].unsqueeze(1)
            key_sin = sin[:, : self.sequence_length].unsqueeze(1)
            q = q * query_cos + _rotate_half(q) * query_sin
            k = k * key_cos + _rotate_half(k) * key_sin

            if module.num_key_value_groups > 1:
                k = k.repeat_interleave(module.num_key_value_groups, dim=1)
                value = value.repeat_interleave(module.num_key_value_groups, dim=1)
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * float(module.scaling)
            key_positions = torch.arange(self.sequence_length, device=scores.device)
            query_positions = torch.tensor(self.query_indices, device=scores.device)
            causal = key_positions[None, :] <= query_positions[:, None]
            scores = scores.masked_fill(~causal[None, None, :, :], torch.finfo(scores.dtype).min)
            attention = torch.softmax(scores, dim=-1)

            head_scale = module.o_proj.weight.detach().float().view(
                module.o_proj.weight.shape[0], -1, module.head_dim
            ).square().sum(dim=(0, 2)).sqrt() / math.sqrt(module.head_dim)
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
            readout = rmsnorm_readout_direction(
                pre_hidden,
                directions,
                norm_weight,
                self.final_norm_eps,
            )
            output_blocks = module.o_proj.weight.detach().float().view(
                module.o_proj.weight.shape[0], -1, module.head_dim
            )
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
                raise RuntimeError(f"QWDC collector expected {expected_layers} {name} tensors, got {len(values)}")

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
        # Anchor the last gate to the model's actual post-norm candidate margin.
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
