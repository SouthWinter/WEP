from recap.qwdc_localization_audit import audit_localization


def test_localization_audit_reports_lift_and_correctness_split():
    score = {
        "sample_id": "one",
        "correct": True,
        "image": "",
        "qwdc_subject_witness": [1.0, 0.0, 0.0, 0.0],
        "qwdc_object_witness": [0.0, 0.0, 0.0, 1.0],
        "qwdc_sink_prior": [0.25, 0.25, 0.25, 0.25],
        "qwdc_image_grid_thw": [[1, 4, 4]],
    }
    annotation = {
        "sample_id": "one",
        "subject_bbox": [0.0, 0.0, 0.5, 0.5],
        "object_bbox": [0.5, 0.5, 1.0, 1.0],
    }
    report = audit_localization([score], [annotation])
    assert report["num_evaluated"] == 1
    assert report["subject_bbox_mass"] == 1.0
    assert report["subject_mass_lift_over_uniform"] == 0.75
    assert report["joint_mass_correct"] == 1.0
