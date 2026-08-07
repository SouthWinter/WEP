"""CLI for QWDC-Entity v2 experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from recap.io import read_jsonl, write_json
from recap.qwdc_analysis import summarize_qwdc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run entity-factored QWDC-Flow v2.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    score = subparsers.add_parser("score-qwen")
    score.add_argument("--probes", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--pretrained", required=True)
    score.add_argument("--candidates", default="yes,no")
    score.add_argument("--probe-name", default="orig")
    score.add_argument("--alpha", type=float, default=0.0)
    score.add_argument("--layer-start-fraction", type=float, default=2.0 / 3.0)
    score.add_argument("--sink-strength", type=float, default=1.0)
    score.add_argument("--contradiction-weight", type=float, default=1.0)
    score.add_argument("--device", default="cuda")
    score.add_argument("--device-map", default="auto")
    score.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    score.add_argument("--attn-implementation", default="")
    score.add_argument("--min-pixels", type=int, default=50176)
    score.add_argument("--max-pixels", type=int, default=50176)
    score.add_argument("--use-fast-processor", action="store_true")
    score.add_argument("--target-delimiter", default=" ")
    score.add_argument("--store-layer-risks", action="store_true")
    score.add_argument("--store-candidate-layer-risks", action="store_true")
    score.add_argument("--store-formula-family-risks", action="store_true")
    score.add_argument("--store-evidence-concentration", action="store_true")
    score.add_argument("--store-token-maps", action="store_true")
    score.add_argument("--store-hidden-probe", action="store_true")
    score.add_argument("--hidden-probe-all-layers", action="store_true")
    score.add_argument("--hidden-probe-dim-per-layer", type=int, default=16)
    score.add_argument("--hidden-probe-seed", type=int, default=1729)
    score.add_argument("--store-readout-fidelity", action="store_true")
    score.add_argument("--readout-fidelity-only", action="store_true")
    score.add_argument("--raw-hidden-output", default="", help="Binary output prefix when hidden-probe dimension is 0.")
    score.add_argument("--feature-output", default="", help="Optional compact feature JSONL for evidence router analysis.")
    score.add_argument("--feature-only", action="store_true", help="Write compact feature rows to --output instead of full score records.")
    score.add_argument("--top-k-tokens", type=int, default=10)
    score.add_argument("--limit", type=int, default=None, help="Limit selected probe rows after probe-name filtering.")
    score.add_argument("--resume", action="store_true", help="Append after the number of complete JSONL rows already written.")
    score.add_argument("--debug-forward", action="store_true")
    score.add_argument("--allow-missing-images", action="store_true")
    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--scores", required=True)
    summarize.add_argument("--output", required=True)
    summarize.add_argument("--alphas", default="0")
    args = parser.parse_args()

    if args.command == "score-qwen":
        from recap.qwen_qwdc_entity_backend import iter_score_probes_with_qwen_qwdc_entity
        from recap.qwdc_witness_route import extract_feature_row

        probes = read_jsonl(args.probes)
        if args.probe_name:
            probes = [row for row in probes if str(row.get("probe", "")) == args.probe_name]
        if args.limit is not None:
            probes = probes[: args.limit]
        output = Path(args.output)
        resume_count = _jsonl_line_count(output) if args.resume and output.exists() else 0
        if resume_count > len(probes):
            raise ValueError(f"Resume output has {resume_count} rows but only {len(probes)} probes are selected")
        probes = probes[resume_count:]
        if not probes and resume_count:
            print(f"Output already complete with {resume_count} QWDC-Entity records: {output}")
            return
        if not probes:
            raise ValueError(
                "No probes remain after filtering. Check --probes and "
                f"--probe-name={args.probe_name!r}."
            )
        if args.raw_hidden_output and args.hidden_probe_dim_per_layer != 0:
            raise ValueError("--raw-hidden-output requires --hidden-probe-dim-per-layer 0")
        if args.hidden_probe_dim_per_layer == 0 and not args.raw_hidden_output:
            raise ValueError("Raw hidden probes require --raw-hidden-output")
        if args.readout_fidelity_only and (
            args.feature_output or args.feature_only or args.raw_hidden_output
        ):
            raise ValueError(
                "--readout-fidelity-only cannot be combined with feature or raw-hidden outputs"
            )
        from recap.qwdc_readout_fidelity import compact_readout_fidelity_record
        from recap.raw_hidden_store import RawHiddenWriter

        raw_writer = RawHiddenWriter(args.raw_hidden_output, len(probes)) if args.raw_hidden_output else None
        count = 0
        output.parent.mkdir(parents=True, exist_ok=True)
        feature_handle = None
        if args.feature_output:
            feature_path = Path(args.feature_output)
            feature_path.parent.mkdir(parents=True, exist_ok=True)
            feature_count = _jsonl_line_count(feature_path) if feature_path.exists() else 0
            if resume_count and feature_count != resume_count:
                raise ValueError(
                    f"Resume feature output has {feature_count} rows but score output has "
                    f"{resume_count}: {feature_path}"
                )
            feature_handle = feature_path.open("a" if resume_count else "w", encoding="utf-8")
        with output.open("a" if resume_count else "w", encoding="utf-8") as handle:
            for record in iter_score_probes_with_qwen_qwdc_entity(
                probes,
                pretrained=args.pretrained,
                candidates=[value.strip() for value in args.candidates.split(",") if value.strip()],
                probe_name="",
                alpha=args.alpha,
                layer_start_fraction=args.layer_start_fraction,
                sink_strength=args.sink_strength,
                contradiction_weight=args.contradiction_weight,
                device=args.device,
                device_map=args.device_map,
                dtype=args.dtype,
                attn_implementation=args.attn_implementation or None,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
                use_fast_processor=args.use_fast_processor,
                target_delimiter=args.target_delimiter,
                store_layer_risks=args.store_layer_risks or bool(args.feature_output) or bool(args.feature_only),
                store_candidate_layer_risks=args.store_candidate_layer_risks,
                store_formula_family_risks=args.store_formula_family_risks,
                store_evidence_concentration=args.store_evidence_concentration,
                store_token_maps=args.store_token_maps,
                store_hidden_probe=args.store_hidden_probe,
                hidden_probe_all_layers=args.hidden_probe_all_layers,
                hidden_probe_dim_per_layer=args.hidden_probe_dim_per_layer,
                hidden_probe_seed=args.hidden_probe_seed,
                store_readout_fidelity=(
                    args.store_readout_fidelity or args.readout_fidelity_only
                ),
                top_k_tokens=(
                    0
                    if args.feature_only or args.readout_fidelity_only
                    else args.top_k_tokens
                ),
                debug_forward=args.debug_forward,
                strict_images=not args.allow_missing_images,
            ):
                if raw_writer is not None:
                    raw_writer.add(record)
                if args.readout_fidelity_only:
                    handle.write(
                        json.dumps(
                            compact_readout_fidelity_record(record),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                elif args.feature_output or args.feature_only:
                    feature = extract_feature_row(record)
                    if feature_handle is not None:
                        feature_handle.write(json.dumps(feature, ensure_ascii=False) + "\n")
                        feature_handle.flush()
                    if args.feature_only:
                        handle.write(json.dumps(feature, ensure_ascii=False) + "\n")
                    else:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                else:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                count += 1
        if feature_handle is not None:
            feature_handle.close()
        if raw_writer is not None:
            raw_writer.finish()
        print(f"Wrote {resume_count + count} QWDC-Entity records to {args.output}")
        return

    alphas = [float(value) for value in args.alphas.split(",") if value.strip()]
    report = summarize_qwdc(read_jsonl(args.scores), alphas=alphas)
    write_json(args.output, report)
    print(report)


def _jsonl_line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


if __name__ == "__main__":
    main()
