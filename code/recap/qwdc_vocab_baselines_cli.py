"""CLI for compact full-vocabulary single-prefill baselines."""

from __future__ import annotations

import argparse
import json

from recap.io import read_jsonl
from recap.qwdc_vocab_baselines import run_vocab_baselines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, choices=["qwen", "llava", "internvl"])
    parser.add_argument("--probes", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--candidates", default="yes,no")
    parser.add_argument("--probe-name", default="orig")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--attn-implementation", default="")
    parser.add_argument("--target-delimiter", default=None)
    parser.add_argument("--min-pixels", type=int, default=50176)
    parser.add_argument("--max-pixels", type=int, default=50176)
    parser.add_argument("--min-patches", type=int, default=1)
    parser.add_argument("--max-patches", type=int, default=12)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--low-cpu-mem-usage", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-missing-images", action="store_true")
    args = parser.parse_args()

    report = run_vocab_baselines(
        read_jsonl(args.probes),
        backend=args.backend,
        pretrained=args.pretrained,
        output_path=args.output,
        candidates=[value.strip() for value in args.candidates.split(",") if value.strip()],
        probe_name=args.probe_name,
        limit=args.limit,
        device=args.device,
        device_map=args.device_map,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation or None,
        target_delimiter=args.target_delimiter,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        min_patches=args.min_patches,
        max_patches=args.max_patches,
        revision=args.revision,
        low_cpu_mem_usage=args.low_cpu_mem_usage,
        batch_size=args.batch_size,
        resume=args.resume,
        strict_images=not args.allow_missing_images,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
