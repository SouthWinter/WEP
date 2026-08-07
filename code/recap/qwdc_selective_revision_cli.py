"""CLI for witness-conditioned selective revision experiments."""

from __future__ import annotations

import argparse

from recap.io import read_jsonl, write_jsonl
from recap.qwdc_selective_revision import run_revision_evaluation, run_revision_plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QWDC selective revision experiments.")
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="Build selected second-pass revision probes.")
    plan.add_argument("--probes", required=True)
    plan.add_argument("--features", required=True)
    plan.add_argument("--route-report", default="")
    plan.add_argument("--output-probes", required=True)
    plan.add_argument("--output-report", required=True)
    plan.add_argument("--risk-source", default="strong_base", choices=["strong_base", "confidence", "feature_field"])
    plan.add_argument("--risk-field", default="")
    plan.add_argument("--budget", type=float, default=0.1)
    plan.add_argument("--max-samples", type=int, default=None)
    plan.add_argument("--policy", default="typed", choices=["typed", "generic"])

    score = sub.add_parser("score-qwen", help="Score revision probes with the direct Qwen yes/no backend.")
    score.add_argument("--probes", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--pretrained", required=True)
    score.add_argument("--device", default="cuda")
    score.add_argument("--device-map", default="auto")
    score.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    score.add_argument("--attn-implementation", default="")
    score.add_argument("--min-pixels", type=int, default=50176)
    score.add_argument("--max-pixels", type=int, default=50176)
    score.add_argument("--use-fast-processor", action="store_true")
    score.add_argument("--debug-forward", action="store_true")
    score.add_argument("--target-delimiter", default=" ")
    score.add_argument("--allow-missing-images", action="store_true")

    evaluate = sub.add_parser("evaluate", help="Evaluate selective replacement with scored revision probes.")
    evaluate.add_argument("--features", required=True)
    evaluate.add_argument("--revision-probes", required=True)
    evaluate.add_argument("--revision-scores", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--accept-mode", default="support", choices=["support", "directional"])
    evaluate.add_argument("--min-revision-support", type=float, default=0.0)
    evaluate.add_argument("--yes-to-no-support", type=float, default=None)
    evaluate.add_argument("--no-to-yes-support", type=float, default=None)

    args = parser.parse_args()

    if args.command == "plan":
        report = run_revision_plan(
            probes_path=args.probes,
            features_path=args.features,
            route_report_path=args.route_report or None,
            output_probes_path=args.output_probes,
            output_report_path=args.output_report,
            risk_source=args.risk_source,
            risk_field=args.risk_field,
            budget=args.budget,
            max_samples=args.max_samples,
            policy=args.policy,
        )
        print(
            {
                "revision_probes": report["revision_probes"],
                "num_samples": report["num_samples"],
                "num_selected": report["num_selected"],
                "selected_error_rate": report["selected_error_rate"],
                "policy": report["policy"],
                "risk_source": report["risk_source"],
            }
        )
        return

    if args.command == "score-qwen":
        from recap.qwen_direct_backend import score_probes_with_qwen_direct

        scores = score_probes_with_qwen_direct(
            read_jsonl(args.probes),
            pretrained=args.pretrained,
            device=args.device,
            device_map=args.device_map,
            dtype=args.dtype,
            attn_implementation=args.attn_implementation or None,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            use_fast_processor=args.use_fast_processor,
            target_delimiter=args.target_delimiter,
            debug_forward=args.debug_forward,
            strict_images=not args.allow_missing_images,
        )
        write_jsonl(args.output, scores)
        print(f"Wrote {len(scores)} selective revision scores to {args.output}")
        return

    if args.command == "evaluate":
        report = run_revision_evaluation(
            features_path=args.features,
            revision_probes_path=args.revision_probes,
            revision_scores_path=args.revision_scores,
            output_path=args.output,
            accept_mode=args.accept_mode,
            min_revision_support=args.min_revision_support,
            yes_to_no_support=args.yes_to_no_support,
            no_to_yes_support=args.no_to_yes_support,
        )
        print(
            {
                "output": args.output,
                "num_samples": report["num_samples"],
                "num_selected": report["num_selected"],
                "base_accuracy": report["base_accuracy"],
                "selective_accuracy": report["selective_accuracy"],
                "accuracy_delta": report["accuracy_delta"],
                "recoveries": report["recoveries"],
                "harms": report["harms"],
            }
        )
        return


if __name__ == "__main__":
    main()
