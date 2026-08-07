"""Run a tiny offline WEP portfolio smoke test.

This script validates the closed-answer risk-ranking path without loading an
MLLM, image, or GPU:
compact witness-route feature rows -> held-out top-k route selection ->
confidence/evidence fusion -> risk metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from recap.qwdc_evidence_ensemble_portfolio import evidence_ensemble_portfolio_analysis
from recap.qwdc_witness_route import read_feature_rows


def main() -> None:
    args = _parse_args()
    features = Path(args.features)
    rows = read_feature_rows(features)
    report = evidence_ensemble_portfolio_analysis(
        rows,
        top_k=2,
        # Deliberately large for the synthetic smoke case: the goal is to test
        # that witness-route evidence flows through the fusion path.
        betas=(10.0,),
        folds=2,
        seed=0,
        review_budgets=(0.25, 0.5),
        include_scores=True,
    )
    summary = _summarize(report)
    _assert_smoke(summary)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(output)
    print(
        "WEP smoke test passed: "
        f"confidence AP={summary['confidence_ap']:.3f}, "
        f"WEP AP={summary['wep_ap']:.3f}, "
        f"top risk sample={summary['top_risk_sample_id']}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        default="data/smoke/wep_smoke_features.jsonl",
        help="Compact synthetic WEP feature rows.",
    )
    parser.add_argument(
        "--output",
        default="results/audits/smoke_test_wep_portfolio.json",
        help="Output JSON summary.",
    )
    return parser.parse_args()


def _summarize(report: dict[str, Any]) -> dict[str, Any]:
    methods = {row["name"]: row for row in report.get("methods", [])}
    confidence = methods.get("confidence", {})
    evidence = methods.get("evidence_ensemble", {})
    fused = methods.get("ensemble_fused", {})
    score_rows = report.get("score_rows", [])
    top = max(score_rows, key=lambda row: float(row["ensemble_fused"]))
    selected_configs = sorted(
        {config for fold in report.get("folds", []) for config in fold.get("selected_configs", [])}
    )
    return {
        "num_samples": int(report.get("num_samples", 0)),
        "fold_count": int(report.get("fold_count", 0)),
        "selected_configs": selected_configs,
        "confidence_ap": float(confidence.get("error_average_precision", 0.0)),
        "evidence_ap": float(evidence.get("error_average_precision", 0.0)),
        "wep_ap": float(fused.get("error_average_precision", 0.0)),
        "confidence_auroc": float(confidence.get("error_auroc", 0.0)),
        "wep_auroc": float(fused.get("error_auroc", 0.0)),
        "top_risk_sample_id": str(top.get("sample_id", "")),
        "top_risk_error": float(top.get("error", 0.0)),
        "top_risk_selected_k": int(top.get("selected_k", 0)),
        "top_risk_selected_beta": float(top.get("selected_beta", 0.0)),
    }


def _assert_smoke(summary: dict[str, Any]) -> None:
    checks = [
        ("num_samples", summary["num_samples"] == 8),
        ("fold_count", summary["fold_count"] == 2),
        ("selected_configs", bool(summary["selected_configs"])),
        ("wep_ap_beats_confidence", summary["wep_ap"] > summary["confidence_ap"]),
        ("top_risk_is_error", summary["top_risk_error"] == 1.0),
        ("selected_k", summary["top_risk_selected_k"] == 2),
        ("selected_beta", summary["top_risk_selected_beta"] == 10.0),
    ]
    failed = [name for name, passed in checks if not passed]
    if failed:
        raise AssertionError(f"WEP smoke test failed checks: {failed}; summary={summary}")


if __name__ == "__main__":
    main()
