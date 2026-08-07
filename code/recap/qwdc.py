"""Core tensor operations for QWDC-Flow evidence scoring.

The functions in this module are model-agnostic.  They deliberately separate
the single-forward estimator from causal validation such as activation
patching, which may use additional forwards offline.
"""

from __future__ import annotations

from typing import Sequence


def find_subsequence(sequence: Sequence[int], subsequence: Sequence[int]) -> tuple[int, int]:
    """Return the last matching half-open span, or raise a useful error."""

    needle = list(subsequence)
    haystack = list(sequence)
    if not needle:
        raise ValueError("Cannot locate an empty token subsequence")
    for start in range(len(haystack) - len(needle), -1, -1):
        if haystack[start : start + len(needle)] == needle:
            return start, start + len(needle)
    raise ValueError(f"Token subsequence of length {len(needle)} was not found in prompt of length {len(haystack)}")


def rmsnorm_readout_direction(hidden, direction, weight, eps: float):
    """Analytic gradient of ``direction @ RMSNorm(hidden)``.

    This is a local readout vector, not a gradient through later transformer
    blocks.  Computing it explicitly keeps the inference path backward-free.
    """

    import torch

    hidden_f = hidden.float()
    scaled_direction = direction.float() * weight.float()
    rms = torch.sqrt(hidden_f.square().mean(dim=-1, keepdim=True) + float(eps))
    dot = (scaled_direction * hidden_f).sum(dim=-1, keepdim=True)
    return scaled_direction / rms - hidden_f * dot / (hidden_f.shape[-1] * rms.pow(3))


def contrastive_directions(candidate_weights, candidate_logits):
    """Return one-vs-soft-competitor unembedding directions for K candidates."""

    import torch

    if candidate_weights.ndim != 2:
        raise ValueError("candidate_weights must have shape [candidates, hidden]")
    if candidate_logits.ndim != 1 or candidate_logits.shape[0] != candidate_weights.shape[0]:
        raise ValueError("candidate_logits must have shape [candidates]")
    if candidate_weights.shape[0] < 2:
        raise ValueError("QWDC requires at least two candidates")

    rows = []
    for index in range(candidate_weights.shape[0]):
        mask = torch.ones(candidate_weights.shape[0], dtype=torch.bool, device=candidate_logits.device)
        mask[index] = False
        probabilities = torch.softmax(candidate_logits[mask].float(), dim=0)
        competitor = (probabilities[:, None] * candidate_weights[mask].float()).sum(dim=0)
        rows.append(candidate_weights[index].float() - competitor)
    return torch.stack(rows, dim=0)


def candidate_margins(candidate_logits):
    """Compute logit minus log-sum-exp of all competing candidates."""

    import torch

    if candidate_logits.ndim != 1 or candidate_logits.numel() < 2:
        raise ValueError("candidate_logits must be a vector with at least two values")
    margins = []
    for index in range(candidate_logits.numel()):
        mask = torch.ones(candidate_logits.numel(), dtype=torch.bool, device=candidate_logits.device)
        mask[index] = False
        margins.append(candidate_logits[index].float() - torch.logsumexp(candidate_logits[mask].float(), dim=0))
    return torch.stack(margins)


def normalized_nonnegative(values, dim: int = -1, eps: float = 1e-8):
    """Normalize non-negative values, preserving an all-zero row as zero."""

    positive = values.float().clamp_min(0.0)
    return positive / positive.sum(dim=dim, keepdim=True).clamp_min(eps)


def build_question_witness(
    binding_mass,
    question_read_mass,
    visual_read_mass,
    total_read_mass,
    *,
    eps: float = 1e-8,
):
    """Aggregate candidate-independent question-to-visual provenance.

    Args:
        binding_mass: ``[layers, question_tokens, visual_tokens]``.
        question_read_mass: ``[layers, question_tokens]`` from decision to question.
        visual_read_mass: ``[layers, question_tokens]``.
        total_read_mass: ``[layers, question_tokens]``.
    """

    if binding_mass.ndim != 3:
        raise ValueError("binding_mass must have shape [layers, question_tokens, visual_tokens]")
    layers, question_tokens, visual_tokens = binding_mass.shape
    expected = (layers, question_tokens)
    for name, tensor in (
        ("question_read_mass", question_read_mass),
        ("visual_read_mass", visual_read_mass),
        ("total_read_mass", total_read_mass),
    ):
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} must have shape {expected}")

    per_layer_binding = normalized_nonnegative(binding_mass, dim=-1, eps=eps)
    token_binding = per_layer_binding.mean(dim=0)
    token_binding = normalized_nonnegative(token_binding, dim=-1, eps=eps)

    token_importance = normalized_nonnegative(question_read_mass.sum(dim=0), dim=0, eps=eps)
    if float(token_importance.sum().item()) == 0.0 and question_tokens:
        token_importance = token_importance.new_full((question_tokens,), 1.0 / question_tokens)
    question_witness = (token_importance[:, None] * token_binding).sum(dim=0)
    question_witness = normalized_nonnegative(question_witness, dim=0, eps=eps)

    visual_fraction = visual_read_mass.sum(dim=0) / total_read_mass.sum(dim=0).clamp_min(eps)
    visual_fraction = visual_fraction.clamp(0.0, 1.0)
    return {
        "question_witness": question_witness,
        "token_binding": token_binding,
        "token_importance": token_importance,
        "visual_fraction": visual_fraction,
        "visual_token_count": visual_tokens,
    }


def build_source_provenance(
    *,
    sequence_length: int,
    visual_indices: Sequence[int],
    question_indices: Sequence[int],
    token_binding,
    visual_fraction,
):
    """Map source tokens to visual witnesses plus one null bucket."""

    import torch

    visual_indices = list(visual_indices)
    question_indices = list(question_indices)
    if token_binding.shape != (len(question_indices), len(visual_indices)):
        raise ValueError("token_binding shape does not match question/visual index counts")
    if visual_fraction.shape != (len(question_indices),):
        raise ValueError("visual_fraction shape does not match question index count")

    provenance = token_binding.new_zeros((sequence_length, len(visual_indices) + 1), dtype=torch.float32)
    provenance[:, -1] = 1.0
    for visual_slot, sequence_index in enumerate(visual_indices):
        provenance[sequence_index].zero_()
        provenance[sequence_index, visual_slot] = 1.0
    for question_slot, sequence_index in enumerate(question_indices):
        fraction = visual_fraction[question_slot].float()
        provenance[sequence_index, :-1] = token_binding[question_slot].float() * fraction
        provenance[sequence_index, -1] = 1.0 - fraction
    return provenance


def aggregate_signed_evidence(
    source_contributions,
    source_provenance,
    layer_margins,
    question_witness,
    *,
    visual_indices: Sequence[int] | None = None,
    eps: float = 1e-8,
):
    """Transport signed source contributions back to question-bound witnesses.

    ``source_contributions`` has shape ``[layers, candidates, sequence]`` and
    ``layer_margins`` has shape ``[layers + 1, candidates]``.
    """

    import torch

    if source_contributions.ndim != 3:
        raise ValueError("source_contributions must have shape [layers, candidates, sequence]")
    layers, candidates, sequence_length = source_contributions.shape
    if source_provenance.shape[0] != sequence_length:
        raise ValueError("source_provenance sequence dimension does not match contributions")
    if layer_margins.shape != (layers + 1, candidates):
        raise ValueError("layer_margins must have shape [layers + 1, candidates]")
    if question_witness.shape != (source_provenance.shape[1] - 1,):
        raise ValueError("question_witness must match the real visual provenance columns")

    contribution_scale = source_contributions.abs().sum(dim=-1, keepdim=True).clamp_min(eps)
    normalized_contributions = source_contributions.float() / contribution_scale

    margin_change = (layer_margins[1:].float() - layer_margins[:-1].float()).abs()
    layer_gates = margin_change / margin_change.sum(dim=0, keepdim=True).clamp_min(eps)
    zero_gate = margin_change.sum(dim=0) <= eps
    if bool(zero_gate.any().item()) and layers:
        layer_gates[:, zero_gate] = 1.0 / layers

    per_layer_evidence = torch.einsum("lcs,sv->lcv", normalized_contributions, source_provenance.float())
    per_layer_visual_evidence = per_layer_evidence[:, :, :-1]
    per_layer_normalized_visual_evidence = per_layer_visual_evidence / (
        per_layer_visual_evidence.abs().sum(dim=-1, keepdim=True).clamp_min(eps)
    )
    per_layer_direct_visual_evidence = None
    if visual_indices is not None:
        direct = normalized_contributions[:, :, list(visual_indices)]
        per_layer_direct_visual_evidence = direct / direct.abs().sum(
            dim=-1, keepdim=True
        ).clamp_min(eps)
    evidence = torch.einsum("lc,lcv->cv", layer_gates, per_layer_evidence)
    visual_evidence = evidence[:, :-1]
    null_evidence = evidence[:, -1]

    visual_mass_by_source = source_provenance[:, :-1].sum(dim=-1)
    per_layer_coverage = torch.einsum(
        "lcs,s->lc", normalized_contributions.abs(), visual_mass_by_source.float()
    )
    coverage = torch.einsum("lc,lc->c", layer_gates, per_layer_coverage).clamp(0.0, 1.0)

    normalized_visual_evidence = visual_evidence / visual_evidence.abs().sum(dim=-1, keepdim=True).clamp_min(eps)
    positive = normalized_visual_evidence.clamp_min(0.0)
    negative = (-normalized_visual_evidence).clamp_min(0.0)
    support = coverage * torch.einsum("v,cv->c", question_witness.float(), positive)
    contradiction = coverage * torch.einsum("v,cv->c", question_witness.float(), negative)
    groundedness = support - contradiction

    positive_distribution = normalized_nonnegative(positive, dim=-1, eps=eps)
    q = question_witness.float().clamp_min(0.0)
    q = q / q.sum().clamp_min(eps)
    midpoint = 0.5 * (positive_distribution + q[None, :])
    kl_q = (q[None, :] * (q[None, :].clamp_min(eps).log() - midpoint.clamp_min(eps).log())).sum(dim=-1)
    kl_p = (
        positive_distribution
        * (positive_distribution.clamp_min(eps).log() - midpoint.clamp_min(eps).log())
    ).sum(dim=-1)
    alignment = 1.0 - 0.5 * (kl_q + kl_p) / float(torch.log(torch.tensor(2.0)))
    alignment = torch.where(positive.sum(dim=-1) > eps, alignment.clamp(0.0, 1.0), torch.zeros_like(alignment))

    return {
        "groundedness": groundedness,
        "support": support,
        "contradiction": contradiction,
        "coverage": coverage,
        "alignment": alignment,
        "visual_evidence": visual_evidence,
        "normalized_visual_evidence": normalized_visual_evidence,
        "per_layer_visual_evidence": per_layer_visual_evidence,
        "per_layer_normalized_visual_evidence": per_layer_normalized_visual_evidence,
        "per_layer_direct_visual_evidence": per_layer_direct_visual_evidence,
        "null_evidence": null_evidence,
        "layer_gates": layer_gates,
        "margin_change": margin_change,
    }


def calibrated_logits(candidate_logits, groundedness, alpha: float):
    """Apply centered one-scalar QWDC post-hoc calibration."""

    centered = groundedness.float() - groundedness.float().mean()
    return candidate_logits.float() + float(alpha) * centered
