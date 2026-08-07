"""Command-line entry points for QWDC-Flow experiments."""

from __future__ import annotations

import argparse

from recap.io import read_jsonl, write_json, write_jsonl
from recap.qwdc_analysis import summarize_qwdc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-prefill QWDC-Flow experiments.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    score = subparsers.add_parser("score-qwen", help="Collect QWDC-Flow traces from Qwen3-VL.")
    score.add_argument("--probes", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--pretrained", required=True)
    score.add_argument("--candidates", default="yes,no")
    score.add_argument("--probe-name", default="orig", help="Empty string scores every visual probe.")
    score.add_argument("--alpha", type=float, default=0.0)
    score.add_argument("--layer-start-fraction", type=float, default=2.0 / 3.0)
    score.add_argument("--device", default="cuda")
    score.add_argument("--device-map", default="auto")
    score.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    score.add_argument("--attn-implementation", default="")
    score.add_argument("--min-pixels", type=int, default=50176)
    score.add_argument("--max-pixels", type=int, default=50176)
    score.add_argument("--use-fast-processor", action="store_true")
    score.add_argument("--target-delimiter", default=" ")
    score.add_argument("--store-token-maps", action="store_true")
    score.add_argument("--store-hidden-probe", action="store_true")
    score.add_argument("--hidden-probe-all-layers", action="store_true")
    score.add_argument("--hidden-probe-dim-per-layer", type=int, default=16)
    score.add_argument("--hidden-probe-seed", type=int, default=1729)
    score.add_argument("--top-k-tokens", type=int, default=10)
    score.add_argument("--limit", type=int, default=None)
    score.add_argument("--debug-forward", action="store_true")
    score.add_argument("--allow-missing-images", action="store_true")

    summarize = subparsers.add_parser("summarize", help="Compute detector metrics and an offline alpha sweep.")
    summarize.add_argument("--scores", required=True)
    summarize.add_argument("--output", required=True)
    summarize.add_argument("--alphas", default="0,0.25,0.5,1,2")

    args = parser.parse_args()
    if args.command == "score-qwen":
        from recap.qwen_qwdc_backend import score_probes_with_qwen_qwdc

        probes = read_jsonl(args.probes)
        if args.limit is not None:
            probes = probes[: args.limit]
        candidates = [value.strip() for value in args.candidates.split(",") if value.strip()]
        records = score_probes_with_qwen_qwdc(
            probes,
            pretrained=args.pretrained,
            candidates=candidates,
            probe_name=args.probe_name,
            alpha=args.alpha,
            layer_start_fraction=args.layer_start_fraction,
            device=args.device,
            device_map=args.device_map,
            dtype=args.dtype,
            attn_implementation=args.attn_implementation or None,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
            use_fast_processor=args.use_fast_processor,
            target_delimiter=args.target_delimiter,
            store_token_maps=args.store_token_maps,
            store_hidden_probe=args.store_hidden_probe,
            hidden_probe_all_layers=args.hidden_probe_all_layers,
            hidden_probe_dim_per_layer=args.hidden_probe_dim_per_layer,
            hidden_probe_seed=args.hidden_probe_seed,
            top_k_tokens=args.top_k_tokens,
            debug_forward=args.debug_forward,
            strict_images=not args.allow_missing_images,
        )
        write_jsonl(args.output, records)
        print(f"Wrote {len(records)} QWDC-Flow records to {args.output}")
        return

    if args.command == "summarize":
        alphas = [float(value) for value in args.alphas.split(",") if value.strip()]
        report = summarize_qwdc(read_jsonl(args.scores), alphas=alphas)
        write_json(args.output, report)
        print(report)
        return


if __name__ == "__main__":
    main()
