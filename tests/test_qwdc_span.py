from recap.qwen_qwdc_span_backend import span_candidates_from_probe


def test_span_candidates_use_equal_template_default():
    candidates, target = span_candidates_from_probe(
        {
            "source_caption": "The person is inside the refrigerator.",
            "target_answer": "no",
        }
    )
    assert candidates == ["The visual answer is yes.", "The visual answer is no."]
    assert len(candidates[0].split()) == len(candidates[1].split())
    assert target == 1


def test_explicit_span_candidates_override_default():
    candidates, target = span_candidates_from_probe(
        {"span_candidates": ["red automobile", "blue automobile"], "span_target_index": 1}
    )
    assert candidates == ["red automobile", "blue automobile"]
    assert target == 1
