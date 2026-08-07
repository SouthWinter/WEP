from types import SimpleNamespace
import pytest


import torch
from torch import nn

from recap.qwen_qwdc_patching import _patched_candidate_logits, _rank_evidence_slots
from recap.qwen_qwdc_matched_patching import (
    _value_patched_candidate_logits,
    run_qwen_qwdc_matched_layer_patching,
)
from recap.qwdc_cross_backbone_matched_patching import (
    _validate_records,
    _value_patched_candidate_logits as _cross_backbone_value_patch,
)


class MixingLayer(nn.Module):
    def forward(self, hidden_states):
        output = hidden_states.clone()
        output[:, -1, :] = output[:, -1, :] + hidden_states[:, :2, :].mean(dim=1)
        return output


class FakeLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([MixingLayer()])

    def forward(self, hidden_states):
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class FakeCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = FakeLanguageModel()

class ValueMixingAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.v_proj = nn.Identity()


class ValueMixingLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = ValueMixingAttention()

    def forward(self, hidden_states):
        value = self.self_attn.v_proj(hidden_states)
        output = hidden_states.clone()
        output[:, -1, :] = output[:, -1, :] + value[:, :2, :].mean(dim=1)
        return output


class FakeValueLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([ValueMixingLayer()])

    def forward(self, hidden_states):
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states



class FakePatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FakeCore()
        self.lm_head = nn.Linear(2, 2, bias=False)
        self.lm_head.weight.data.copy_(torch.eye(2))

    def forward(self, inputs_embeds, use_cache=False, logits_to_keep=1):
        hidden = self.model.language_model(inputs_embeds)

        return SimpleNamespace(logits=self.lm_head(hidden[:, -logits_to_keep:, :]))

class FakeValuePatchModel(FakePatchModel):
    def __init__(self):
        super().__init__()
        self.model.language_model = FakeValueLanguageModel()


def test_activation_patching_replaces_selected_visual_state_with_visual_mean():
    model = FakePatchModel().eval()
    hidden = torch.tensor([[[4.0, 0.0], [0.0, 2.0], [0.0, 0.0]]])
    logits = _patched_candidate_logits(
        model,
        {"inputs_embeds": hidden},
        [0, 1],
        selected_indices=[0],
        all_visual_indices=[0, 1],
    )
    assert torch.allclose(logits, torch.tensor([0.0, 2.0]))


def test_rank_evidence_slots_supports_negative_mode():
    evidence = [0.4, -0.8, -0.2, 0.9]
    assert _rank_evidence_slots(evidence, "negative") == [1, 2, 0, 3]
    assert _rank_evidence_slots(evidence, "positive") == [3, 0, 2, 1]
    assert _rank_evidence_slots([0.1, 0.3], "negative") == [1, 0]



def test_value_patching_replaces_selected_value_projection_only():
    model = FakeValuePatchModel().eval()
    hidden = torch.tensor([[[4.0, 0.0], [0.0, 2.0], [0.0, 0.0]]])
    logits = _value_patched_candidate_logits(
        model,
        {"inputs_embeds": hidden},
        [0, 1],
        selected_indices=[0],
        all_visual_indices=[0, 1],
        layer_index=0,
    )
    assert torch.allclose(logits, torch.tensor([0.0, 2.0]))


def test_cross_backbone_value_patching_is_layer_matched():
    model = FakeValuePatchModel().eval()
    hidden = torch.tensor([[[4.0, 0.0], [0.0, 2.0], [0.0, 0.0]]])
    logits = _cross_backbone_value_patch(
        model,
        {"inputs_embeds": hidden},
        [0, 1],
        layers=list(model.model.language_model.layers),
        selected_indices=[0],
        all_visual_indices=[0, 1],
        layer_index=0,
    )
    assert torch.allclose(logits, torch.tensor([0.0, 2.0]))


def test_cross_backbone_matched_patching_checks_maps_before_loading():
    with pytest.raises(ValueError, match="per-layer visual evidence maps"):
        _validate_records(
            [{"sample_id": "missing", "qwdc_layer_indices": [1]}],
            layer_indices=[1],
            k_values=[3],
        )


def test_activation_patching_rejects_invalid_layer_index():
    model = FakePatchModel().eval()
    hidden = torch.tensor([[[4.0, 0.0], [0.0, 2.0], [0.0, 0.0]]])
    with pytest.raises(ValueError, match="Invalid patch layer indices"):
        _patched_candidate_logits(
            model,
            {"inputs_embeds": hidden},
            [0, 1],
            selected_indices=[0],
            all_visual_indices=[0, 1],
            layer_indices=[1],
        )


def test_matched_layer_patching_requires_per_layer_maps_before_model_load():
    with pytest.raises(ValueError, match="newly generated scores"):
        run_qwen_qwdc_matched_layer_patching(
            [
                {
                    "sample_id": "old-score",
                    "qwdc_layer_indices": [24],
                }
            ],
            pretrained="unused",
        )


def test_matched_layer_patching_rejects_empty_scores_before_model_load():
    with pytest.raises(ValueError, match="zero score records"):
        run_qwen_qwdc_matched_layer_patching(
            [],
            pretrained="unused",
        )
