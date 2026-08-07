import torch

from recap.qwdc_entity import (
    aggregate_entity_grounding,
    build_entity_witness,
    extract_relation_entities,
)


def test_extract_relation_entities_from_vsr_caption():
    subject, obj, relation = extract_relation_entities(
        {
            "source_caption": "The person is inside the refrigerator.",
            "base_relation": "inside",
            "question": "Is person inside refrigerator?",
        }
    )
    assert subject == "person"
    assert obj == "refrigerator"
    assert relation == "inside"


def test_vsr_entities_prefer_visible_question_over_probe_metadata():
    subject, obj, relation = extract_relation_entities(
        {
            "dataset": "VSR",
            "question": "Does bowl contain apple?",
            "source_caption": "The truck is behind the bus.",
            "base_relation": "behind",
        }
    )
    assert (subject, obj, relation) == ("bowl", "apple", "contains")


def test_entity_witness_subtracts_control_token_sink():
    binding = torch.tensor(
        [
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [1.0, 0.0, 0.0],
        ]
    )
    subject = build_entity_witness(binding, [0], [2], sink_strength=1.0)
    obj = build_entity_witness(binding, [1], [2], sink_strength=1.0)
    assert subject["debiased"].argmax().item() == 1
    assert obj["debiased"].argmax().item() == 2
    assert subject["sink_prior"].argmax().item() == 0


def test_entity_grounding_requires_both_entity_regions():
    subject = torch.tensor([0.0, 1.0, 0.0])
    obj = torch.tensor([0.0, 0.0, 1.0])
    sink = torch.tensor([1.0, 0.0, 0.0])
    result = aggregate_entity_grounding(
        visual_evidence=torch.tensor([[10.0, 2.0, 2.0], [-10.0, -2.0, -2.0]]),
        coverage=torch.tensor([1.0, 1.0]),
        subject_witness=subject,
        object_witness=obj,
        sink_prior=sink,
    )
    assert result["groundedness"][0] > 0.0
    assert result["groundedness"][1] < 0.0
    assert torch.allclose(result["subject_overlap"][0], result["object_overlap"][0])
