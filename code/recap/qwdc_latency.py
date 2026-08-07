"""Latency benchmarks for candidate-logit and witness-feature scoring."""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from tqdm import tqdm

from recap.io import read_jsonl
from recap.qwdc_witness_route import write_report


def benchmark_qwen_latency(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    layer_start_fraction: float = 2.0 / 3.0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "auto",
    attn_implementation: str | None = None,
    min_pixels: int = 50176,
    max_pixels: int = 50176,
    use_fast_processor: bool = False,
    system_prompt: str = "You are a helpful assistant.",
    target_delimiter: str = " ",
    warmup: int = 2,
) -> dict[str, Any]:
    import torch

    from recap.qwen_direct_backend import _load_qwen_direct
    from recap.qwen_qwdc_entity_backend import _score_entity_probe
    from recap.qwen_qwdc_backend import _build_messages, _visual_indices
    from recap.qwdc import find_subsequence
    from recap.scoring import score_probe

    selected = _selected_probes(probes, probe_name)
    model, processor, tokenizer, process_vision_info, input_device = _load_qwen_direct(
        pretrained=pretrained,
        device=device,
        device_map=device_map,
        dtype=dtype,
        attn_implementation=attn_implementation,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        use_fast_processor=use_fast_processor,
        torch_module=torch,
    )

    def baseline(probe: dict[str, Any]) -> dict[str, Any]:
        context = str(probe["question"]).replace("<image>", "").strip()
        messages = _build_messages(
            probe,
            context=context,
            system_prompt=system_prompt,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            strict_images=True,
        )
        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=prompt_text, images=image_inputs, videos=video_inputs, return_tensors="pt").to(input_device)
        active_length = int(inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))[0].sum().item())
        sequence_ids = inputs["input_ids"][0, :active_length].tolist()
        question_ids = tokenizer.encode(context, add_special_tokens=False)
        question_start, question_end = find_subsequence(sequence_ids, question_ids)
        candidate_ids = _candidate_ids(tokenizer, candidates, target_delimiter)
        _sync(torch)
        start = time.perf_counter()
        with torch.inference_mode():
            outputs = model(**inputs, use_cache=False, logits_to_keep=1)
        _sync(torch)
        elapsed = time.perf_counter() - start
        logits = outputs.logits[0, -1, candidate_ids].float().detach().cpu()
        record = score_probe(probe, yes_loss=-float(logits[0]), no_loss=-float(logits[1])) if list(candidates) == ["yes", "no"] else {}
        return {
            "elapsed_s": elapsed,
            "seq_len": active_length,
            "visual_tokens": len(_visual_indices(model, sequence_ids)),
            "question_tokens": question_end - question_start,
            "correct": bool(record.get("correct", False)) if record else None,
        }

    def witness(probe: dict[str, Any]) -> dict[str, Any]:
        _sync(torch)
        start = time.perf_counter()
        record = _score_entity_probe(
            probe,
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            process_vision_info=process_vision_info,
            input_device=input_device,
            candidates=list(candidates),
            alpha=0.0,
            layer_start_fraction=layer_start_fraction,
            sink_strength=1.0,
            contradiction_weight=1.0,
            system_prompt=system_prompt,
            target_delimiter=target_delimiter,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            store_layer_risks=True,
            store_candidate_layer_risks=False,
            store_formula_family_risks=False,
            store_token_maps=False,
            store_hidden_probe=False,
            hidden_probe_all_layers=False,
            hidden_probe_dim_per_layer=16,
            hidden_probe_seed=1729,
            top_k_tokens=0,
            debug_forward=False,
            strict_images=True,
        )
        _sync(torch)
        return {
            "elapsed_s": time.perf_counter() - start,
            "seq_len": None,
            "visual_tokens": int(record.get("qwdc_visual_token_count", 0)),
            "question_tokens": int(record.get("qwdc_question_token_count", 0)),
            "correct": bool(record.get("correct", False)),
        }

    return _run_latency_pair(
        selected,
        model_name="Qwen3-VL-8B",
        backend="qwen_entity",
        baseline_fn=baseline,
        witness_fn=witness,
        warmup=warmup,
        config={
            "pretrained": pretrained,
            "layer_start_fraction": layer_start_fraction,
            "dtype": dtype,
            "attn_implementation": attn_implementation or "",
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
        },
    )


def benchmark_llava_latency(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    layer_start_fraction: float = 2.0 / 3.0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "float16",
    trust_remote_code: bool = False,
    attn_implementation: str | None = "eager",
    chat_template: str | None = None,
    target_delimiter: str = "",
    warmup: int = 2,
) -> dict[str, Any]:
    import torch

    from recap.llava_direct_backend import _format_llava_prompt, _load_llava_direct, _move_inputs, _probe_visuals
    from recap.llava_qwdc_backend import _find_question_span, _model_dtype, _score_llava_qwdc_probe
    from recap.scoring import score_probe

    selected = _selected_probes(probes, probe_name)
    model, processor, input_device = _load_llava_direct(
        pretrained=pretrained,
        revision=revision,
        device=device,
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        attn_implementation=attn_implementation,
        torch_module=torch,
    )
    visual_cache = {}

    def baseline(probe: dict[str, Any]) -> dict[str, Any]:
        context = str(probe["question"]).replace("<image>", "")
        visuals = _probe_visuals(probe, strict=True, cache=visual_cache)
        prompt, _ = _format_llava_prompt(
            processor=processor,
            context=context,
            continuation="",
            num_images=len(visuals),
            chat_template=chat_template,
        )
        inputs = processor(text=[prompt], images=visuals, return_tensors="pt") if visuals else processor(text=[prompt], return_tensors="pt")
        inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch)
        attention_mask = inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))
        active_length = int(attention_mask[0].sum().item())
        sequence_ids = inputs["input_ids"][0, :active_length].tolist()
        question_start, question_end = _find_question_span(sequence_ids, context, processor.tokenizer)
        image_token_id = int(getattr(model.config, "image_token_index", 32000))
        candidate_ids = _candidate_ids(processor.tokenizer, candidates, target_delimiter)
        _sync(torch)
        start = time.perf_counter()
        with torch.inference_mode():
            outputs = model(**inputs, use_cache=False)
        _sync(torch)
        elapsed = time.perf_counter() - start
        logits = outputs.logits[0, -1, candidate_ids].float().detach().cpu()
        record = score_probe(probe, yes_loss=-float(logits[0]), no_loss=-float(logits[1])) if list(candidates) == ["yes", "no"] else {}
        return {
            "elapsed_s": elapsed,
            "seq_len": active_length,
            "visual_tokens": sum(1 for token_id in sequence_ids if int(token_id) == image_token_id),
            "question_tokens": question_end - question_start,
            "correct": bool(record.get("correct", False)) if record else None,
        }

    def witness(probe: dict[str, Any]) -> dict[str, Any]:
        _sync(torch)
        start = time.perf_counter()
        record = _score_llava_qwdc_probe(
            probe,
            model=model,
            processor=processor,
            input_device=input_device,
            candidates=list(candidates),
            alpha=0.0,
            layer_start_fraction=layer_start_fraction,
            pretrained=pretrained,
            chat_template=chat_template,
            target_delimiter=target_delimiter,
            store_layer_risks=True,
            store_formula_family_risks=False,
            store_token_maps=False,
            store_per_layer_token_maps=False,
            store_hidden_probe=False,
            hidden_probe_all_layers=False,
            hidden_probe_dim_per_layer=16,
            hidden_probe_seed=1729,
            top_k_tokens=0,
            debug_forward=False,
            strict_images=True,
            visual_cache=visual_cache,
            torch_module=torch,
        )
        _sync(torch)
        return {
            "elapsed_s": time.perf_counter() - start,
            "seq_len": None,
            "visual_tokens": int(record.get("qwdc_visual_token_count", 0)),
            "question_tokens": int(record.get("qwdc_question_token_count", 0)),
            "correct": bool(record.get("correct", False)),
        }

    return _run_latency_pair(
        selected,
        model_name="LLaVA-1.5-7B",
        backend="llava",
        baseline_fn=baseline,
        witness_fn=witness,
        warmup=warmup,
        config={
            "pretrained": pretrained,
            "revision": revision,
            "layer_start_fraction": layer_start_fraction,
            "dtype": dtype,
            "attn_implementation": attn_implementation or "",
        },
    )


def benchmark_internvl_latency(
    probes: list[dict[str, Any]],
    *,
    pretrained: str,
    revision: str = "main",
    candidates: Sequence[str] = ("yes", "no"),
    probe_name: str = "orig",
    layer_start_fraction: float = 2.0 / 3.0,
    device: str = "cuda",
    device_map: str = "auto",
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    low_cpu_mem_usage: bool = False,
    attn_implementation: str | None = None,
    min_patches: int = 1,
    max_patches: int = 4,
    target_delimiter: str = " ",
    warmup: int = 2,
) -> dict[str, Any]:
    import torch

    from recap.internvl_direct_backend import _load_internvl_direct, _model_dtype, _move_inputs, _probe_visuals
    from recap.internvl_qwdc_backend import _build_prefill_inputs, _score_internvl_qwdc_probe, _visual_indices
    from recap.llava_qwdc_backend import _find_question_span
    from recap.scoring import score_probe

    selected = _selected_probes(probes, probe_name)
    model, processor, input_device = _load_internvl_direct(
        pretrained=pretrained,
        revision=revision,
        device=device,
        device_map=device_map,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=low_cpu_mem_usage,
        attn_implementation=attn_implementation,
        torch_module=torch,
    )
    visual_cache = {}
    pixel_cache = {}

    def baseline(probe: dict[str, Any]) -> dict[str, Any]:
        context = str(probe["question"]).replace("<image>", "")
        visuals = _probe_visuals(probe, strict=True, cache=visual_cache)
        messages = [{"role": "user", "content": [{"type": "image"} for _ in visuals] + [{"type": "text", "text": context}]}]
        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = _build_prefill_inputs(
            processor,
            prompt_text=prompt_text,
            visuals=visuals,
            pixel_cache=pixel_cache,
            min_patches=min_patches,
            max_patches=max_patches,
            torch_module=torch,
        )
        inputs = _move_inputs(inputs, input_device, _model_dtype(model), torch)
        attention_mask = inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))
        active_length = int(attention_mask[0].sum().item())
        sequence_ids = inputs["input_ids"][0, :active_length].tolist()
        question_start, question_end = _find_question_span(sequence_ids, context, processor.tokenizer)
        candidate_ids = _candidate_ids(processor.tokenizer, candidates, target_delimiter)
        _sync(torch)
        start = time.perf_counter()
        with torch.inference_mode():
            outputs = model(**inputs, use_cache=False)
        _sync(torch)
        elapsed = time.perf_counter() - start
        logits = outputs.logits[0, active_length - 1, candidate_ids].float().detach().cpu()
        record = score_probe(probe, yes_loss=-float(logits[0]), no_loss=-float(logits[1])) if list(candidates) == ["yes", "no"] else {}
        return {
            "elapsed_s": elapsed,
            "seq_len": active_length,
            "visual_tokens": len(_visual_indices(model, sequence_ids)),
            "question_tokens": question_end - question_start,
            "correct": bool(record.get("correct", False)) if record else None,
        }

    def witness(probe: dict[str, Any]) -> dict[str, Any]:
        _sync(torch)
        start = time.perf_counter()
        record = _score_internvl_qwdc_probe(
            probe,
            model=model,
            processor=processor,
            input_device=input_device,
            pretrained=pretrained,
            candidates=list(candidates),
            alpha=0.0,
            layer_start_fraction=layer_start_fraction,
            min_patches=min_patches,
            max_patches=max_patches,
            target_delimiter=target_delimiter,
            store_layer_risks=True,
            store_formula_family_risks=False,
            store_token_maps=False,
            store_per_layer_token_maps=False,
            store_hidden_probe=False,
            hidden_probe_all_layers=False,
            hidden_probe_dim_per_layer=16,
            hidden_probe_seed=1729,
            token_map_bins=0,
            top_k_tokens=0,
            debug_forward=False,
            strict_images=True,
            visual_cache=visual_cache,
            pixel_cache=pixel_cache,
            torch_module=torch,
        )
        _sync(torch)
        return {
            "elapsed_s": time.perf_counter() - start,
            "seq_len": None,
            "visual_tokens": int(record.get("qwdc_visual_token_count", 0)),
            "question_tokens": int(record.get("qwdc_question_token_count", 0)),
            "correct": bool(record.get("correct", False)),
        }

    return _run_latency_pair(
        selected,
        model_name="InternVL3.5-8B",
        backend="internvl",
        baseline_fn=baseline,
        witness_fn=witness,
        warmup=warmup,
        config={
            "pretrained": pretrained,
            "revision": revision,
            "layer_start_fraction": layer_start_fraction,
            "dtype": dtype,
            "attn_implementation": attn_implementation or "",
            "min_patches": min_patches,
            "max_patches": max_patches,
        },
    )


def run_latency_benchmark(
    *,
    model: str,
    probes_path: str | Path,
    output_path: str | Path,
    pretrained: str,
    **kwargs: Any,
) -> dict[str, Any]:
    probes = read_jsonl(probes_path)
    if model == "qwen":
        report = benchmark_qwen_latency(probes, pretrained=pretrained, **kwargs)
    elif model == "llava":
        report = benchmark_llava_latency(probes, pretrained=pretrained, **kwargs)
    elif model == "internvl":
        report = benchmark_internvl_latency(probes, pretrained=pretrained, **kwargs)
    else:
        raise ValueError(f"Unknown latency model: {model}")
    report["probes"] = str(probes_path)
    write_report(output_path, report)
    return report


def write_latency_summary(report_paths: Sequence[tuple[str, str | Path]], output_path: str | Path) -> dict[str, Any]:
    rows = []
    for name, path in report_paths:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        rows.append(
            {
                "name": name,
                "model": report.get("model", ""),
                "backend": report.get("backend", ""),
                "num_samples": report.get("num_samples", 0),
                "baseline_s_per_sample": report.get("baseline", {}).get("seconds_per_sample", 0.0),
                "witness_s_per_sample": report.get("witness", {}).get("seconds_per_sample", 0.0),
                "overhead_percent": report.get("overhead_percent", 0.0),
                "throughput_baseline": report.get("baseline", {}).get("samples_per_second", 0.0),
                "throughput_witness": report.get("witness", {}).get("samples_per_second", 0.0),
                "baseline_peak_incremental_mb": report.get("baseline", {}).get(
                    "peak_incremental_memory_mb", 0.0
                ),
                "witness_peak_incremental_mb": report.get("witness", {}).get(
                    "peak_incremental_memory_mb", 0.0
                ),
                "visual_tokens_mean": _nonzero_or(
                    report.get("witness", {}).get("visual_tokens_mean", 0.0),
                    report.get("baseline", {}).get("visual_tokens_mean", 0.0),
                ),
                "report": str(path),
            }
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_latency_markdown(rows), encoding="utf-8")
    json_path = output.with_suffix(".json")
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"summary": str(output), "json": str(json_path), "rows": rows}


def _run_latency_pair(
    probes: list[dict[str, Any]],
    *,
    model_name: str,
    backend: str,
    baseline_fn: Callable[[dict[str, Any]], dict[str, Any]],
    witness_fn: Callable[[dict[str, Any]], dict[str, Any]],
    warmup: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    warmup_count = max(0, min(int(warmup), len(probes)))
    eval_probes = probes[warmup_count:] or probes
    for probe in probes[:warmup_count]:
        baseline_fn(probe)
        witness_fn(probe)
    baseline_rows = [
        _measure_memory(baseline_fn, probe)
        for probe in tqdm(eval_probes, desc=f"{backend} baseline")
    ]
    witness_rows = [
        _measure_memory(witness_fn, probe)
        for probe in tqdm(eval_probes, desc=f"{backend} witness")
    ]
    baseline = _timing_summary(baseline_rows)
    witness = _timing_summary(witness_rows)
    overhead_ratio = witness["seconds_per_sample"] / baseline["seconds_per_sample"] if baseline["seconds_per_sample"] > 0 else 0.0
    return {
        "model": model_name,
        "backend": backend,
        "num_samples": len(eval_probes),
        "warmup": warmup_count,
        "baseline": baseline,
        "witness": witness,
        "overhead_ratio": overhead_ratio,
        "overhead_percent": (overhead_ratio - 1.0) * 100.0,
        "config": config,
    }


def _timing_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    elapsed = [float(row["elapsed_s"]) for row in rows]
    total = sum(elapsed)
    return {
        "total_seconds": total,
        "seconds_per_sample": total / len(elapsed) if elapsed else 0.0,
        "samples_per_second": len(elapsed) / total if total > 0 else 0.0,
        "median_seconds": statistics.median(elapsed) if elapsed else 0.0,
        "p90_seconds": _percentile(elapsed, 0.9),
        "seq_len_mean": _mean_present(row.get("seq_len") for row in rows),
        "visual_tokens_mean": _mean_present(row.get("visual_tokens") for row in rows),
        "question_tokens_mean": _mean_present(row.get("question_tokens") for row in rows),
        "peak_allocated_memory_mb": max(
            [float(row.get("peak_allocated_memory_mb", 0.0)) for row in rows],
            default=0.0,
        ),
        "peak_incremental_memory_mb": max(
            [float(row.get("peak_incremental_memory_mb", 0.0)) for row in rows],
            default=0.0,
        ),
        "accuracy": _accuracy(rows),
    }


def _measure_memory(
    function: Callable[[dict[str, Any]], dict[str, Any]],
    probe: dict[str, Any],
) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return function(probe)
    if not torch.cuda.is_available():
        return function(probe)
    try:
        torch.cuda.synchronize()
        before = int(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
    except RuntimeError:
        return function(probe)
    row = function(probe)
    try:
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated())
        row["peak_allocated_memory_mb"] = peak / (1024.0**2)
        row["peak_incremental_memory_mb"] = max(0, peak - before) / (1024.0**2)
    except RuntimeError:
        row["peak_allocated_memory_mb"] = 0.0
        row["peak_incremental_memory_mb"] = 0.0
    return row


def _selected_probes(probes: list[dict[str, Any]], probe_name: str) -> list[dict[str, Any]]:
    return [probe for probe in probes if not probe_name or str(probe.get("probe", "")) == probe_name]


def _candidate_ids(tokenizer, candidates: Sequence[str], delimiter: str) -> list[int]:
    token_ids = []
    for candidate in candidates:
        ids = tokenizer.encode(f"{delimiter}{candidate}", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Candidate {candidate!r} maps to {len(ids)} tokens with delimiter {delimiter!r}")
        token_ids.append(int(ids[0]))
    return token_ids


def _sync(torch_module) -> None:
    if torch_module.cuda.is_available():
        torch_module.cuda.synchronize()


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(math.ceil(float(q) * len(ordered))) - 1)]


def _mean_present(values: Sequence[Any]) -> float:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else 0.0


def _accuracy(rows: list[dict[str, Any]]) -> float | None:
    values = [row.get("correct") for row in rows if row.get("correct") is not None]
    if not values:
        return None
    return sum(bool(value) for value in values) / len(values)


def _latency_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["# QWDC Latency Benchmark", ""]
    lines.append("| Run | n | Base s/ex | WEP s/ex | Overhead | Base ex/s | WEP ex/s | Base peak +MB | WEP peak +MB | Visual tokens |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| {row['name']} | {int(row['num_samples'])} | "
            f"{float(row['baseline_s_per_sample']):.4f} | {float(row['witness_s_per_sample']):.4f} | "
            f"{float(row['overhead_percent']):+.1f}% | {float(row['throughput_baseline']):.2f} | "
            f"{float(row['throughput_witness']):.2f} | "
            f"{float(row['baseline_peak_incremental_mb']):.1f} | "
            f"{float(row['witness_peak_incremental_mb']):.1f} | "
            f"{float(row['visual_tokens_mean']):.1f} |"
        )
    lines.append("")
    lines.append("Baseline is candidate-logit single-prefill scoring without witness hooks. Witness includes QWDC hooks and compact layer-risk feature extraction.")
    lines.append("")
    return "\n".join(lines)


def _nonzero_or(value: Any, fallback: Any) -> float:
    value = float(value or 0.0)
    return value if value > 0.0 else float(fallback or 0.0)
