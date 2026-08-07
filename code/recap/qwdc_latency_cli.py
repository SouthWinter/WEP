"""CLI for QWDC latency benchmarks."""

from __future__ import annotations

import argparse

from recap.qwdc_latency import run_latency_benchmark, write_latency_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark candidate-logit baseline vs QWDC witness features.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run")
    run.add_argument("--model", required=True, choices=["qwen", "llava", "internvl"])
    run.add_argument("--probes", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--pretrained", required=True)
    run.add_argument("--revision", default="main")
    run.add_argument("--device", default="cuda")
    run.add_argument("--device-map", default="auto")
    run.add_argument("--dtype", default="")
    run.add_argument("--attn-implementation", default="")
    run.add_argument("--candidates", default="yes,no")
    run.add_argument("--probe-name", default="orig")
    run.add_argument("--layer-start-fraction", type=float, default=2.0 / 3.0)
    run.add_argument("--warmup", type=int, default=2)
    run.add_argument("--target-delimiter", default=None)
    run.add_argument("--min-pixels", type=int, default=50176)
    run.add_argument("--max-pixels", type=int, default=50176)
    run.add_argument("--use-fast-processor", action="store_true")
    run.add_argument("--trust-remote-code", action="store_true")
    run.add_argument("--low-cpu-mem-usage", action="store_true")
    run.add_argument("--chat-template", default="")
    run.add_argument("--min-patches", type=int, default=1)
    run.add_argument("--max-patches", type=int, default=4)

    summary = sub.add_parser("summary")
    summary.add_argument("--report", action="append", required=True, help="NAME=PATH. Can be repeated.")
    summary.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.cmd == "run":
        candidates = [item.strip() for item in str(args.candidates).split(",") if item.strip()]
        kwargs = {
            "model": args.model,
            "probes_path": args.probes,
            "output_path": args.output,
            "pretrained": args.pretrained,
            "candidates": candidates,
            "probe_name": args.probe_name,
            "layer_start_fraction": args.layer_start_fraction,
            "device": args.device,
            "device_map": args.device_map,
            "attn_implementation": args.attn_implementation or None,
            "warmup": args.warmup,
        }
        if args.model == "qwen":
            kwargs.update(
                {
                    "dtype": args.dtype or "auto",
                    "min_pixels": args.min_pixels,
                    "max_pixels": args.max_pixels,
                    "use_fast_processor": args.use_fast_processor,
                    "target_delimiter": " " if args.target_delimiter is None else args.target_delimiter,
                }
            )
        elif args.model == "llava":
            kwargs.update(
                {
                    "revision": args.revision,
                    "dtype": args.dtype or "float16",
                    "trust_remote_code": args.trust_remote_code,
                    "chat_template": args.chat_template or None,
                    "target_delimiter": "" if args.target_delimiter is None else args.target_delimiter,
                }
            )
        elif args.model == "internvl":
            kwargs.update(
                {
                    "revision": args.revision,
                    "dtype": args.dtype or "bfloat16",
                    "trust_remote_code": args.trust_remote_code,
                    "low_cpu_mem_usage": args.low_cpu_mem_usage,
                    "min_patches": args.min_patches,
                    "max_patches": args.max_patches,
                    "target_delimiter": " " if args.target_delimiter is None else args.target_delimiter,
                }
            )
        report = run_latency_benchmark(**kwargs)
        print(
            {
                "output": args.output,
                "model": report["model"],
                "num_samples": report["num_samples"],
                "baseline_s_per_sample": report["baseline"]["seconds_per_sample"],
                "witness_s_per_sample": report["witness"]["seconds_per_sample"],
                "overhead_percent": report["overhead_percent"],
            }
        )
        return

    reports = []
    for item in args.report:
        if "=" not in item:
            raise ValueError(f"--report must use NAME=PATH form, got {item!r}")
        name, path = item.split("=", 1)
        reports.append((name, path))
    print(write_latency_summary(reports, args.output))


if __name__ == "__main__":
    main()
