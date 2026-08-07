"""CLI for direct yes/no risk reports."""

from __future__ import annotations

import argparse

from recap.direct_risk_report import run_direct_risk_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize direct yes/no likelihood scores as error-risk metrics.")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = run_direct_risk_report(scores_path=args.scores, output_path=args.output)
    confidence = next((method for method in report.get("methods", []) if method.get("name") == "confidence_risk"), {})
    print(
        {
            "output": args.output,
            "num_samples": report.get("num_samples", 0),
            "accuracy": report.get("accuracy", 0.0),
            "confidence_ap": confidence.get("error_average_precision", 0.0),
            "confidence_auroc": confidence.get("error_auroc", 0.0),
        }
    )


if __name__ == "__main__":
    main()
