import json

from recap.qwdc_latency import write_latency_summary


def test_write_latency_summary(tmp_path):
    report = {
        "model": "Toy",
        "backend": "toy",
        "num_samples": 4,
        "baseline": {
            "seconds_per_sample": 0.1,
            "samples_per_second": 10.0,
            "peak_incremental_memory_mb": 12.0,
        },
        "witness": {
            "seconds_per_sample": 0.125,
            "samples_per_second": 8.0,
            "visual_tokens_mean": 16.0,
            "peak_incremental_memory_mb": 24.0,
        },
        "overhead_percent": 25.0,
    }
    path = tmp_path / "latency.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    out = write_latency_summary([("Toy-AMBER64", path)], tmp_path / "summary.md")

    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Toy-AMBER64" in text
    assert "+25.0%" in text
    assert "24.0" in text
    assert out["rows"][0]["visual_tokens_mean"] == 16.0
