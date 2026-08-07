"""Entity-factored, sink-corrected QWDC-Flow scoring."""

from __future__ import annotations

import re
from typing import Any, Sequence

from recap.caption_parse import parse_spatial_caption
from recap.qwdc import find_subsequence, normalized_nonnegative
from recap.relations import normalize_relation


def extract_relation_entities(probe: dict[str, Any]) -> tuple[str, str, str]:
    """Recover subject, object, and relation from canonical or caption fields."""

    dataset = str(probe.get("dataset", probe.get("source_dataset", ""))).lower()
    if "vsr" in dataset:
        question = str(probe.get("question", "")).strip().rstrip("?. ")
        contains = re.fullmatch(
            r"Does\s+(.+?)\s+contain\s+(.+)",
            question,
            flags=re.IGNORECASE,
        )
        if contains:
            question = f"{contains.group(1)} contains {contains.group(2)}"
        else:
            question = re.sub(
                r"^(?:Is|Are)\s+",
                "",
                question,
                flags=re.IGNORECASE,
            )
        parsed = parse_spatial_caption(question)
        if parsed is not None and parsed.subject and parsed.object:
            return parsed.subject, parsed.object, parsed.relation

    subject = str(probe.get("subject", "")).strip()
    obj = str(probe.get("object", probe.get("obj", ""))).strip()
    relation = normalize_relation(probe.get("base_relation", probe.get("relation", "")))
    if subject and obj:
        return subject, obj, relation

    for text in (
        probe.get("source_caption", ""),
        probe.get("caption", ""),
        probe.get("question", ""),
    ):
        parsed = parse_spatial_caption(str(text), relation_hint=relation)
        if parsed is None:
            continue
        subject = subject or parsed.subject
        obj = obj or parsed.object
        relation = relation or parsed.relation
        if subject and obj:
            break
    return subject, obj, relation


def locate_entity_slots(context: str, phrase: str, tokenizer, question_token_ids: Sequence[int]) -> list[int]:
    """Locate phrase tokens relative to the already located question span."""

    phrase = str(phrase).strip()
    if not phrase:
        return []
    match = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", context, flags=re.IGNORECASE)
    try:
        encoded = tokenizer(context, add_special_tokens=False, return_offsets_mapping=True)
        token_ids = list(encoded["input_ids"])
        offsets = list(encoded["offset_mapping"])
        if token_ids == list(question_token_ids) and match is not None:
            start, end = match.span()
            slots = [index for index, (left, right) in enumerate(offsets) if right > start and left < end]
            if slots:
                return slots
    except (KeyError, TypeError, NotImplementedError, ValueError):
        pass

    variants = [phrase, f" {phrase}"]
    for variant in variants:
        token_ids = tokenizer.encode(variant, add_special_tokens=False)
        try:
            start, end = find_subsequence(question_token_ids, token_ids)
            return list(range(start, end))
        except ValueError:
            continue
    return []


def relation_phrase(relation: str) -> str:
    return normalize_relation(relation).replace("_", " ")


def build_entity_witness(
    token_binding,
    entity_slots: Sequence[int],
    control_slots: Sequence[int],
    *,
    sink_strength: float = 1.0,
    eps: float = 1e-8,
):
    """Subtract a question-internal positional prior from an entity witness."""

    import torch

    entity_slots = list(entity_slots)
    control_slots = list(control_slots)
    if not entity_slots:
        raise ValueError("entity_slots cannot be empty")
    raw = normalized_nonnegative(token_binding[entity_slots].float().mean(dim=0), dim=0, eps=eps)
    if control_slots:
        sink = normalized_nonnegative(token_binding[control_slots].float().mean(dim=0), dim=0, eps=eps)
    else:
        sink = torch.zeros_like(raw)
    debiased = (raw - float(sink_strength) * sink).clamp_min(0.0)
    if float(debiased.sum().item()) <= eps:
        debiased = raw
    return {
        "raw": raw,
        "debiased": normalized_nonnegative(debiased, dim=0, eps=eps),
        "sink_prior": sink,
    }


def aggregate_entity_grounding(
    visual_evidence,
    coverage,
    subject_witness,
    object_witness,
    sink_prior,
    *,
    contradiction_weight: float = 1.0,
    sink_floor: float = 0.05,
    eps: float = 1e-8,
):
    """Score whether positive evidence covers both entities and avoids contradiction."""

    import torch

    sink_peak = sink_prior.float().max().clamp_min(eps)
    reliability = (1.0 - sink_prior.float() / sink_peak).clamp(float(sink_floor), 1.0)
    debiased_evidence = visual_evidence.float() * reliability[None, :]
    positive = normalized_nonnegative(debiased_evidence.clamp_min(0.0), dim=-1, eps=eps)
    negative = normalized_nonnegative((-debiased_evidence).clamp_min(0.0), dim=-1, eps=eps)
    subject = normalized_nonnegative(subject_witness.float(), dim=0, eps=eps)
    obj = normalized_nonnegative(object_witness.float(), dim=0, eps=eps)

    subject_overlap = torch.minimum(positive, subject[None, :]).sum(dim=-1)
    object_overlap = torch.minimum(positive, obj[None, :]).sum(dim=-1)
    subject_negative = torch.minimum(negative, subject[None, :]).sum(dim=-1)
    object_negative = torch.minimum(negative, obj[None, :]).sum(dim=-1)
    joint_support = torch.minimum(subject_overlap, object_overlap)
    joint_contradiction = torch.maximum(subject_negative, object_negative)
    groundedness = coverage.float() * (joint_support - float(contradiction_weight) * joint_contradiction)

    signed = debiased_evidence / debiased_evidence.abs().sum(dim=-1, keepdim=True).clamp_min(eps)
    return {
        "groundedness": groundedness,
        "support": coverage.float() * joint_support,
        "contradiction": coverage.float() * joint_contradiction,
        "subject_overlap": subject_overlap,
        "object_overlap": object_overlap,
        "subject_negative_overlap": subject_negative,
        "object_negative_overlap": object_negative,
        "spatial_reliability": reliability,
        "normalized_visual_evidence": signed,
    }
