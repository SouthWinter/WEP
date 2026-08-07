import pytest

from scripts.build_wep_concentration_controls import (
    _stats,
    _summary_features,
    combined_route_rows,
    route_rows,
    select_wep_route_risks,
)


def test_summary_features_have_fixed_dimension():
    features = {
        "layer1_positive_tv_coverage": 0.1,
        "layer2_positive_tv_coverage": 0.3,
        "layer1_negative_tv_coverage": 0.2,
        "layer2_negative_tv_coverage": 0.4,
        "layer1_positive_mass_coverage": 0.6,
        "layer2_positive_mass_coverage": 0.8,
        "layer1_negative_mass_coverage": 0.4,
        "layer2_negative_mass_coverage": 0.2,
    }

    vector = _summary_features(features, ("tv",))

    assert len(vector) == 16
    assert vector[:4] == pytest.approx([0.2, 0.1, 0.3, 0.1])


def test_route_rows_preserve_group_and_signed_orientation():
    rows = [
        {
            "sample_id": "s1",
            "image_group": "image-a",
            "error": 1.0,
            "confidence_risk": -2.0,
            "concentration": {
                "layer1_positive_uniform_overlap_coverage": 0.7,
                "layer1_negative_uniform_overlap_coverage": 0.8,
                "layer1_positive_tv_coverage": 0.3,
                "layer1_negative_tv_coverage": 0.2,
            },
            "witness_risks": {
                "layer1_positive": -0.9,
                "layer1_negative": 0.6,
            },
            "question_residual_risks": {},
            "wep_risks": {},
        }
    ]

    output = route_rows(rows, "tv")

    assert output[0]["image_group"] == "image-a"
    assert output[0]["layer_risks"] == {
        "layer1_positive": 0.3,
        "layer1_negative": -0.2,
    }

    combined = combined_route_rows(rows, ("tv",), include_question_residual=True)
    assert combined[0]["layer_risks"]["question_residual_layer1_positive"] == pytest.approx(-0.2)
    assert combined[0]["layer_risks"]["question_residual_layer1_negative"] == pytest.approx(-0.2)


def test_stats_empty_is_zero():
    assert _stats([]) == [0.0, 0.0, 0.0, 0.0]


def test_select_wep_route_risks_can_remove_question_residuals():
    row = {
        "wep_risks": {
            "global_layer1_positive": -0.3,
            "global_layer1_negative": 0.2,
            "contrast_layer1_positive": -0.1,
            "contrast_layer1_negative": 0.4,
        }
    }

    assert select_wep_route_risks(row, ("global_",)) == {
        "global_layer1_positive": -0.3,
        "global_layer1_negative": 0.2,
    }
    assert select_wep_route_risks(row) == row["wep_risks"]
