"""Compact, deterministic hidden-state signatures for fair risk probes."""

from __future__ import annotations

import math
from typing import Iterable


DEFAULT_HIDDEN_PROBE_FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def select_hidden_probe_layers(
    total_layers: int,
    available_layers: Iterable[int],
    *,
    fractions: Iterable[float] = DEFAULT_HIDDEN_PROBE_FRACTIONS,
) -> list[int]:
    """Choose stable normalized-depth layers from the collector's layer set."""

    available = sorted({int(layer) for layer in available_layers})
    if total_layers <= 0 or not available:
        return []
    selected: list[int] = []
    for fraction in fractions:
        value = min(1.0, max(0.0, float(fraction)))
        target = int(round(value * (total_layers - 1)))
        layer = min(available, key=lambda candidate: (abs(candidate - target), candidate))
        if layer not in selected:
            selected.append(layer)
    return selected


def project_hidden_state(
    hidden,
    *,
    output_dim: int,
    seed: int,
    layer_index: int,
    stream_index: int = 0,
):
    """RMS-normalize and apply a fixed Rademacher projection.

    The projection is independent of labels and cached per model shape/device.
    It keeps stored JSON features compact while giving a generic hidden-state
    probe the same single-prefill information path as WEP.
    """

    import torch

    if hidden.ndim != 1:
        raise ValueError("hidden must be a one-dimensional state vector")
    if int(output_dim) <= 0:
        raise ValueError("output_dim must be positive")
    hidden_f = hidden.detach().float()
    hidden_f = hidden_f / torch.sqrt(hidden_f.square().mean().clamp_min(1e-12))
    projector = _projector(
        hidden_f.shape[0],
        int(output_dim),
        seed=int(seed),
        layer_index=int(layer_index),
        stream_index=int(stream_index),
        device=hidden_f.device,
    )
    return torch.matmul(hidden_f, projector)


_PROJECTOR_CACHE: dict[tuple[int, int, int, int, int, str], object] = {}


def _projector(
    hidden_dim: int,
    output_dim: int,
    *,
    seed: int,
    layer_index: int,
    stream_index: int,
    device,
):
    import torch

    key = (
        int(hidden_dim),
        int(output_dim),
        int(seed),
        int(layer_index),
        int(stream_index),
        str(device),
    )
    cached = _PROJECTOR_CACHE.get(key)
    if cached is not None:
        return cached
    generator = torch.Generator(device="cpu")
    mixed_seed = (
        int(seed)
        + 1_000_003 * (int(layer_index) + 1)
        + 97_000_003 * int(stream_index)
    ) % (2**63 - 1)
    generator.manual_seed(mixed_seed)
    signs = torch.randint(
        0,
        2,
        (int(hidden_dim), int(output_dim)),
        generator=generator,
        dtype=torch.int8,
    )
    matrix = signs.float().mul_(2.0).sub_(1.0).mul_(1.0 / math.sqrt(hidden_dim)).to(device)
    _PROJECTOR_CACHE[key] = matrix
    return matrix
