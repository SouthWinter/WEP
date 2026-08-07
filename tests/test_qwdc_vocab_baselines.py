import math

import torch

from recap.qwdc_vocab_baselines import (
    _last_active_indices,
    _trim_internvl_caches,
    vocabulary_risk_summary,
)


def test_vocabulary_risk_summary_matches_manual_values():
    logits = torch.tensor([0.0, 2.0, 1.0, -1.0])
    report = vocabulary_risk_summary(logits, [1, 2])
    probabilities = torch.softmax(logits, dim=0)

    assert report["predicted_candidate_index"] == 0
    assert report["predicted_candidate_token_id"] == 1
    assert report["candidate_logits"] == [2.0, 1.0]
    assert math.isclose(report["vocab_nll_risk"], -math.log(float(probabilities[1])), rel_tol=1e-6)
    assert math.isclose(report["vocab_margin_risk"], -2.0, rel_tol=1e-6)
    assert math.isclose(report["vocab_top1_risk"], 1.0 - float(probabilities.max()), rel_tol=1e-6)


def test_vocabulary_risk_summary_rejects_invalid_candidate():
    try:
        vocabulary_risk_summary(torch.tensor([0.0, 1.0]), [3])
    except ValueError as error:
        assert "outside the vocabulary" in str(error)
    else:
        raise AssertionError("Expected invalid candidate id to fail")


def test_last_active_indices_supports_both_padding_sides():
    mask = torch.tensor(
        [
            [1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ]
    )
    assert _last_active_indices(mask).tolist() == [2, 4, 4]


def test_trim_internvl_caches_bounds_visuals_and_patches():
    images = [object() for _ in range(4)]
    visual_cache = {str(index): image for index, image in enumerate(images)}
    pixel_cache = {
        (id(image), 1, 12): (f"pixels-{index}", index)
        for index, image in enumerate(images)
    }

    _trim_internvl_caches(visual_cache, pixel_cache, max_images=2)

    assert list(visual_cache) == ["2", "3"]
    assert {key[0] for key in pixel_cache} == {
        id(visual_cache["2"]),
        id(visual_cache["3"]),
    }
