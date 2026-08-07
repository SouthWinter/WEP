import json

from recap.qwdc_evidence_ensemble_portfolio import (
    evidence_ensemble_portfolio_analysis,
    evidence_ensemble_portfolio_bootstrap_ci,
    replay_evidence_ensemble_portfolio,
    write_evidence_ensemble_bootstrap_summary,
    write_evidence_ensemble_summary,
)


def _rows(n=80):
    rows = []
    for index in range(n):
        error = index % 4 == 0
        rows.append(
            {
                "sample_id": f"sample-{index}",
                "error": 1.0 if error else 0.0,
                "confidence_risk": 0.1 if error and index % 8 == 0 else 0.0,
                "layer_risks": {
                    "original": 0.0,
                    "layer1_positive": 1.0 if error else 0.0,
                    "layer2_positive": 0.8 if error else 0.1,
                    "layer3_negative": -0.2 if error else 0.0,
                },
            }
        )
    return rows


def test_evidence_ensemble_select_records_top_k():
    report = evidence_ensemble_portfolio_analysis(_rows(), top_k_rule="select", folds=4, seed=0)
    methods = {row["name"]: row for row in report["methods"]}

    assert report["num_samples"] == 80
    assert report["top_k"] is None
    assert report["top_k_counts"]
    assert methods["ensemble_fused"]["error_average_precision"] >= methods["confidence"]["error_average_precision"]


def test_replay_frozen_portfolio_matches_original_scores():
    rows = _rows()
    report = evidence_ensemble_portfolio_analysis(
        rows, top_k_rule="select", folds=4, seed=0, include_scores=True
    )
    replayed = replay_evidence_ensemble_portfolio(rows, report, seed=0)
    for expected, actual in zip(report["score_rows"], replayed, strict=True):
        assert actual["selected_configs"] == expected["selected_configs"]
        assert actual["selected_k"] == expected["selected_k"]
        assert abs(actual["ensemble_fused"] - expected["ensemble_fused"]) < 1e-12


def test_write_evidence_ensemble_summary(tmp_path):
    path = tmp_path / "report.json"
    report = evidence_ensemble_portfolio_analysis(_rows(), top_k=2, folds=4, seed=0)
    path.write_text(json.dumps(report), encoding="utf-8")
    output = tmp_path / "summary.md"

    result = write_evidence_ensemble_summary([("toy", path)], output)

    assert result["summary"] == str(output)
    assert output.exists()
    assert output.with_suffix(".json").exists()
    assert "Top-k Evidence Ensemble" in output.read_text(encoding="utf-8")


def test_evidence_ensemble_bootstrap_summary(tmp_path):
    report = evidence_ensemble_portfolio_bootstrap_ci(_rows(), top_k_rule="select", folds=4, seed=0, num_bootstrap=8)
    assert report["num_samples"] == 80
    assert {row["metric"] for row in report["metrics"]} == {"ap", "auroc"}

    path = tmp_path / "bootstrap.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    output = tmp_path / "bootstrap.md"
    result = write_evidence_ensemble_bootstrap_summary([("toy", path)], output)

    assert result["summary"] == str(output)
    assert output.exists()
    assert output.with_suffix(".json").exists()
    assert "Bootstrap CI" in output.read_text(encoding="utf-8")
