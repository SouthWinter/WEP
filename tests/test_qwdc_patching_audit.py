from recap.qwdc_patching_audit import (
    audit_bbox_patching,
    audit_patching,
    audit_spatial_patching,
    audit_layerwise_spatial_patching,
)
from recap.qwdc_matched_layer_audit import audit_matched_layer_patching
import math



def test_patching_audit_reports_paired_effect_and_flip():
    records = [
        {
            "sample_id": "one",
            "correct": False,
            "pred_answer": "yes",
            "candidate_labels": ["yes", "no"],
            "patching": {
                "3": {
                    "top_margin_drop": 2.0,
                    "random_margin_drop_mean": 0.5,
                    "top_candidate_logits": [0.0, 1.0],
                }
            },
        }
    ]
    report = audit_patching(records, bootstrap_repeats=20)
    row = report["by_k"][0]
    assert row["paired_gap_mean"] == 1.5
    assert row["prediction_flip_rate"] == 1.0
    assert row["paired_gap_bootstrap_ci95"] == [1.5, 1.5]



def test_bbox_patching_audit_reports_rank_and_location_gaps():
    records = [
        {
            "sample_id": "one",
            "correct": True,
            "pred_answer": "yes",
            "candidate_labels": ["yes", "no"],
            "bbox_patching": {
                "5": {
                    "global_top_entity_fraction": 0.8,
                    "entity_top_margin_drop": 3.0,
                    "entity_random_margin_drop_mean": 1.0,
                    "background_top_margin_drop": 2.0,
                    "background_random_margin_drop_mean": 0.5,
                    "entity_top_candidate_logits": [0.0, 1.0],
                    "background_top_candidate_logits": [1.0, 0.0],
                }
            },
        },
        {
            "sample_id": "two",
            "correct": False,
            "pred_answer": "no",
            "candidate_labels": ["yes", "no"],
            "bbox_patching": {
                "5": {
                    "global_top_entity_fraction": 0.4,
                    "entity_top_margin_drop": 2.0,
                    "entity_random_margin_drop_mean": 1.0,
                    "background_top_margin_drop": 3.0,
                    "background_random_margin_drop_mean": 1.0,
                    "entity_top_candidate_logits": [0.0, 1.0],
                    "background_top_candidate_logits": [1.0, 0.0],
                }
            },
        },
    ]
    report = audit_bbox_patching(records, bootstrap_repeats=20)
    row = report["by_k"][0]
    assert row["entity_rank_gap"] == 1.5
    assert row["background_rank_gap"] == 1.75
    assert row["entity_vs_background_top_gap"] == 0.0
    assert math.isclose(row["global_top_entity_fraction"], 0.6)
    assert row["entity_top_flip_rate"] == 0.5
    assert row["background_top_flip_rate"] == 0.5



def test_spatial_patching_audit_reports_zone_and_relation_effects():
    records = []
    for sample_id, correct, pred_answer, tops in (
        ("one", True, "yes", (3.0, 4.0, 1.0)),
        ("two", False, "no", (2.0, 1.0, 3.0)),
    ):
        patch = {"effective_k": 5}
        for name, top, random_drop, fraction in zip(
            ("entity", "context", "far_background"),
            tops,
            (1.0, 1.0 if correct else 0.5, 0.5 if correct else 1.0),
            (0.4, 0.4, 0.2),
        ):
            patch.update(
                {
                    f"global_top_{name}_fraction": fraction,
                    f"{name}_top_margin_drop": top,
                    f"{name}_random_margin_drop_mean": random_drop,
                    f"{name}_top_candidate_logits": [0.0, 1.0],
                }
            )
        records.append(
            {
                "sample_id": sample_id,
                "relation": "left_of",
                "correct": correct,
                "pred_answer": pred_answer,
                "candidate_labels": ["yes", "no"],
                "entity_pool_size": 20,
                "context_pool_size": 17,
                "far_background_pool_size": 17,
                "spatial_patching": {"5": patch},
            }
        )

    report = audit_spatial_patching(records, bootstrap_repeats=20)
    row = report["by_k"][0]
    assert row["num_samples"] == 2
    assert row["context_rank_gap"] == 1.75
    assert row["context_vs_far_top_gap"] == 0.5
    assert row["entity_vs_context_top_gap"] == 0.0
    assert len(report["by_relation"]) == 1
    assert report["by_relation"][0]["relation"] == "left_of"



def test_layerwise_spatial_audit_preserves_layer_axis():
    def patch(entity: float, context: float, far: float):
        row = {"effective_k": 5}
        for name, top in (
            ("entity", entity),
            ("context", context),
            ("far_background", far),
        ):
            row.update(
                {
                    f"global_top_{name}_fraction": 1.0 / 3.0,
                    f"{name}_top_margin_drop": top,
                    f"{name}_random_margin_drop_mean": 0.0,
                    f"{name}_top_candidate_logits": [0.0, 1.0],
                }
            )
        return {"5": row}

    records = [
        {
            "sample_id": "one",
            "relation": "inside",
            "correct": True,
            "pred_answer": "yes",
            "candidate_labels": ["yes", "no"],
            "entity_pool_size": 18,
            "context_pool_size": 18,
            "far_background_pool_size": 18,
            "layerwise_spatial_patching": {
                "0": patch(2.0, 1.0, 0.0),
                "12": patch(1.0, 2.0, 0.0),
            },
        }
    ]
    report = audit_layerwise_spatial_patching(
        records, bootstrap_repeats=5
    )
    assert report["layers"] == [0, 12]
    assert [row["layer"] for row in report["by_layer"]] == [0, 12]
    assert report["by_layer"][0]["entity_vs_context_top_gap"] == 1.0
    assert report["by_layer"][1]["entity_vs_context_top_gap"] == -1.0



def test_matched_layer_audit_reports_layer_gate_and_paired_gap():
    records = [
        {
            "sample_id": "one",
            "relation": "inside",
            "correct": True,
            "pred_answer": "yes",
            "candidate_labels": ["yes", "no"],
            "matched_layer_patching": {
                "24": {
                    "5": {
                        "layer_gate": 0.25,
                        "positive_evidence_mass": 0.7,
                        "negative_evidence_mass": 0.3,
                        "top_margin_drop": 1.5,
                        "contradiction_margin_drop": -0.5,
                        "random_margin_drop_mean": 0.5,
                        "top_candidate_logits": [1.0, 0.0],
                    }
                },
                "30": {
                    "5": {
                        "layer_gate": 0.1,
                        "positive_evidence_mass": 0.6,
                        "negative_evidence_mass": 0.4,
                        "top_margin_drop": 0.0,
                        "contradiction_margin_drop": 0.5,
                        "random_margin_drop_mean": 0.25,
                        "top_candidate_logits": [1.0, 0.0],
                    }
                },
            },
        }
    ]
    report = audit_matched_layer_patching(records, bootstrap_repeats=5)
    assert report["layers"] == [24, 30]
    assert report["by_layer"][0]["paired_gap_mean"] == 1.0
    assert report["by_layer"][0]["mean_layer_gate"] == 0.25
    assert report["by_layer"][0]["signed_support_minus_contradiction_gap"] == 2.0
    assert report["by_layer"][1]["paired_gap_mean"] == -0.25
    assert report["by_layer"][1]["signed_support_minus_contradiction_gap"] == -0.5
