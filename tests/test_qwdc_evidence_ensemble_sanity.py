from recap.qwdc_evidence_ensemble_sanity import evidence_ensemble_portfolio_sanity


def test_ensemble_evidence_shuffle_sanity_collapses_sample_matched_signal():
    rows = []
    for index in range(120):
        error = index % 2 == 0
        rows.append(
            {
                "sample_id": f"s-{index}",
                "error": 1.0 if error else 0.0,
                "confidence_risk": 0.0,
                "layer_risks": {
                    "original": 0.0,
                    "layer1_positive": 1.0 if error else 0.0,
                    "layer2_positive": 0.8 if error else 0.1,
                },
            }
        )

    report = evidence_ensemble_portfolio_sanity(
        rows,
        modes=["evidence_shuffle"],
        repeats=8,
        top_k=2,
        betas=[0.0, 1.0],
        folds=2,
        seed=7,
    )

    assert report["real"]["ap_delta"] > 0.4
    assert report["sanity"][0]["ap_delta"]["mean"] < report["real"]["ap_delta"]


def test_ensemble_sanity_propagates_image_group_fold_key():
    rows = []
    for index in range(80):
        error = index % 2 == 0
        rows.append(
            {
                "sample_id": f"s-{index}",
                "image_group": f"image-{index // 2}",
                "error": float(error),
                "confidence_risk": 0.0,
                "layer_risks": {"layer1_positive": float(error)},
            }
        )
    report = evidence_ensemble_portfolio_sanity(
        rows,
        modes=["label_shuffle"],
        repeats=2,
        top_k=1,
        betas=[0.0, 1.0],
        folds=2,
        seed=3,
        fold_key="image_group",
    )
    assert report["fold_key"] == "image_group"
