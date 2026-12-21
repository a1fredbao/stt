"""Compare complete local pipelines on the same machine; no third-party scores."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sttlib.pipeline import Session


def distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, token in enumerate(reference, 1):
        new = [i]
        for j, actual in enumerate(hypothesis, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (token != actual)))
        row = new
    return row[-1] / max(1, len(reference))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engines", nargs="+", default=["sensevoice", "qwen"])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--output", default=str(ROOT / ".benchmarks/backend-results.json")
    )
    args = parser.parse_args()
    if len(args.engines) > 1:
        # Isolate GPU model residency. Alternating two MLX models in one process
        # lets Qwen's clear_cache affect the other model's warm measurements.
        all_rows = []
        for engine in args.engines:
            output = ROOT / ".work" / f"benchmark-{engine}.json"
            output.parent.mkdir(exist_ok=True)
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--engines",
                    engine,
                    "--repeat",
                    str(args.repeat),
                    "--output",
                    str(output),
                ],
                check=True,
            )
            all_rows.extend(json.loads(output.read_text()))
        Path(args.output).write_text(
            json.dumps(all_rows, ensure_ascii=False, indent=2) + "\n"
        )
        return
    fixtures = [
        ("english", "stt-benchmark.wav", "stt-benchmark-text.txt", "en"),
        ("chinese", "zh-synth.wav", "zh-reference.txt", "zh"),
    ]
    measurements = []
    session = Session()
    try:
        for label, media, reference_file, language in fixtures:
            for round_number in range(args.repeat + 1):
                engines = args.engines if round_number % 2 == 0 else args.engines[::-1]
                for engine in engines:
                    result = session.transcribe(
                        ROOT / ".benchmarks" / media, engine=engine, language=language
                    )
                    reference = (ROOT / ".benchmarks" / reference_file).read_text()
                    if language == "en":
                        normalize = lambda text: re.findall(r"[a-z0-9']+", text.lower())
                    else:
                        normalize = lambda text: [
                            c for c in text.lower() if c.isalnum()
                        ]
                    row = {
                        "fixture": label,
                        "round": round_number,
                        "engine": engine,
                        "duration": result["duration"],
                        "timing_kind": result["timing_kind"],
                        "timings": result["timings"],
                        "text": result["text"],
                        "error_rate": distance(
                            normalize(reference), normalize(result["text"])
                        ),
                        "segment_count": len(result["segments"]),
                        "last_segment_end": result["segments"][-1]["end"]
                        if result["segments"]
                        else None,
                    }
                    measurements.append(row)
                    Path(args.output).write_text(
                        json.dumps(measurements, ensure_ascii=False, indent=2) + "\n"
                    )
                    print(
                        f"{label} {engine} round={round_number} "
                        f"inference={result['timings']['transcribe_seconds']:.3f}s total={result['timings']['total_seconds']:.3f}s "
                        f"error={row['error_rate']:.2%}",
                        flush=True,
                    )
        for label, *_ in fixtures:
            for engine in args.engines:
                rows = [
                    r
                    for r in measurements
                    if r["fixture"] == label
                    and r["engine"] == engine
                    and r["round"] > 0
                ]
                print(
                    label,
                    engine,
                    "median inference",
                    statistics.median(r["timings"]["transcribe_seconds"] for r in rows),
                )
    finally:
        session.close()


if __name__ == "__main__":
    main()
