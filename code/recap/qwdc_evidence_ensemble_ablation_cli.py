"""CLI for evidence-portfolio ablation summaries."""

from __future__ import annotations

import argparse

from recap.qwdc_evidence_ensemble_ablation import write_ensemble_ablation_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize single-route and ensemble evidence ablations.")
    parser.add_argument("--single-summary", required=True)
    parser.add_argument("--sqrt-summary", required=True)
    parser.add_argument("--select-summary", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report = write_ensemble_ablation_summary(
        single_summary=args.single_summary,
        sqrt_summary=args.sqrt_summary,
        select_summary=args.select_summary,
        output_path=args.output,
    )
    print(
        {
            "summary": report["summary_path"],
            "json": report["json_path"],
            "num_rows": len(report["rows"]),
            "aggregate": report["summary"],
        }
    )


if __name__ == "__main__":
    main()
