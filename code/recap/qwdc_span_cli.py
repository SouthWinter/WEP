"""CLI for the shared-prefill multi-token WEP-Span prototype."""

from __future__ import annotations

import argparse

from recap.io import read_jsonl, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    score = subparsers.add_parser("score-qwen")
    score.add_argument("--probes", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--pretrained", required=True)
    score.add_argument("--probe-name", default="orig")
    score.add_argument("--limit", type=int, default=None)
    score.add_argument("--layer-start-fraction", type=float, default=2.0 / 3.0)
    score.add_argument("--length-penalty", type=float, default=1.0)
    score.add_argument("--dtype", default="auto")
    score.add_argument("--attn-implementation", default="sdpa")
    score.add_argument("--min-pixels", type=int, default=50176)
    score.add_argument("--max-pixels", type=int, default=50176)
    score.add_argument("--target-delimiter", default=" ")
    score.add_argument("--allow-missing-images", action="store_true")

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--scores", required=True)
    analyze.add_argument("--output", required=True)
    analyze.add_argument("--features-output", default="")
    analyze.add_argument("--folds", type=int, default=5)
    analyze.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.command == "score-qwen":
        from recap.qwen_qwdc_span_backend import score_probes_with_qwen_qwdc_span

        probes = read_jsonl(args.probes)
        if args.limit is not None:
            probes = probes[: args.limit]
        records = score_probes_with_qwen_qwdc_span(
            probes,
            pretrained=args.pretrained,
            probe_name=args.probe_name,
            layer_start_fraction=args.layer_start_fraction,
            dtype=args.dtype,
            attn_implementation=args.attn_implementation or None,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            target_delimiter=args.target_delimiter,
            length_penalty=args.length_penalty,
            strict_images=not args.allow_missing_images,
        )
        write_jsonl(args.output, records)
        print(f"Wrote {len(records)} WEP-Span records to {args.output}")
        return

    from recap.qwdc_evidence_ensemble_portfolio import evidence_ensemble_portfolio_analysis

    features = []
    for row in read_jsonl(args.scores):
        features.append(
            {
                "sample_id": str(row.get("sample_id", "")),
                "error": 0.0 if row.get("span_correct", False) else 1.0,
                "confidence_risk": float(row.get("span_confidence_risk", 0.0)),
                "layer_risks": row.get("span_layer_risks", {}),
            }
        )
    if args.features_output:
        write_jsonl(args.features_output, features)
    report = evidence_ensemble_portfolio_analysis(
        features,
        top_k=None,
        top_k_rule="select",
        top_k_candidates=(1, 2, 3, 5, 8),
        folds=args.folds,
        seed=args.seed,
        include_scores=True,
    )
    write_json(args.output, report)
    print(report["methods"])


if __name__ == "__main__":
    main()
