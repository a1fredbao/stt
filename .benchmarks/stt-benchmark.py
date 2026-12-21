import argparse
import json
import os
import re
import statistics
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import mlx.core as mx
from mlx_audio.stt import load
from mlx_audio.stt.utils import load_audio

HERE = Path(__file__).resolve().parent
CONFIGS = {
    "baseline": {},
    "sequential": {"batch_size": 1, "chunk_duration": 30.0},
    "batch4": {"batch_size": 4, "chunk_duration": 30.0},
    "batch8": {"batch_size": 8, "chunk_duration": 30.0},
}


def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def word_error_rate(expected, actual):
    reference, hypothesis = words(expected), words(actual)
    previous = list(range(len(hypothesis) + 1))
    for i, token in enumerate(reference, 1):
        current = [i]
        for j, candidate in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (token != candidate),
                )
            )
        previous = current
    return previous[-1] / len(reference)


parser = argparse.ArgumentParser()
parser.add_argument(
    "configs",
    nargs="*",
    choices=tuple(CONFIGS),
    default=["baseline", "sequential", "batch4"],
)
parser.add_argument("--repeat", type=int, default=1)
args = parser.parse_args()
if args.repeat < 1:
    parser.error("--repeat must be positive")
expected = (HERE / "stt-benchmark-text.txt").read_text()
audio = load_audio(str(HERE / "stt-benchmark.wav"))
print(
    json.dumps(
        {"audio_seconds": len(audio) / 16000, "device": str(mx.default_device())}
    ),
    flush=True,
)
started = time.perf_counter()
model = load("mlx-community/Qwen3-ASR-0.6B-8bit")
print(json.dumps({"load_seconds": time.perf_counter() - started}), flush=True)
model.generate(audio[: 16000 * 8], language="English", max_tokens=256)
print("warmup complete", flush=True)
results = []
for repeat in range(args.repeat):
    # Alternate ordering to reduce the influence of warm-up and thermal drift.
    order = args.configs if repeat % 2 == 0 else list(reversed(args.configs))
    for name in order:
        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.perf_counter()
        result = model.generate(audio, language="English", **CONFIGS[name])
        mx.synchronize()
        row = {
            "repeat": repeat + 1,
            "config": name,
            "kwargs": CONFIGS[name],
            "wall_seconds": time.perf_counter() - start,
            "reported_seconds": result.total_time,
            "peak_gpu_gib": mx.get_peak_memory() / 1024**3,
            "segments": len(result.segments),
            "generation_tokens": result.generation_tokens,
            "word_error_rate": word_error_rate(expected, result.text),
            "text": result.text,
        }
        results.append(row)
        print(
            json.dumps(
                {key: value for key, value in row.items() if key != "text"},
                ensure_ascii=False,
            ),
            flush=True,
        )
        (HERE / "stt-benchmark-results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2)
        )
for name in args.configs:
    runs = [row for row in results if row["config"] == name]
    print(
        json.dumps(
            {
                "config": name,
                "median_seconds": statistics.median(
                    row["wall_seconds"] for row in runs
                ),
                "runs": len(runs),
            }
        ),
        flush=True,
    )
