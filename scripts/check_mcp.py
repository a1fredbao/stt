#!/usr/bin/env python3
"""Check a real stdio subprocess, optionally including local model inference."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import tempfile

from mcp import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]
TOOLS = {"stt_get_status", "stt_transcribe", "stt_get_transcript", "stt_export_transcript"}


def success(result):
    if result.is_error:
        raise AssertionError(result.content)
    if not isinstance(result.structured_content, dict):
        raise AssertionError("Missing structured output")
    return result.structured_content


async def check(samples: list[Path], engine: str = "sensevoice") -> dict:
    # No inherited shell, HOME, conda or project working directory.
    params = StdioServerParameters(command="/usr/bin/env",
                                   args=["-i", str(ROOT / "bin/stt-mcp")], cwd="/tmp")
    report = {"samples": []}
    async with Client(params, read_timeout_seconds=180) as client:
        tools = (await client.list_tools()).tools
        assert {tool.name for tool in tools} == TOOLS
        assert all(tool.input_schema and tool.output_schema and tool.annotations for tool in tools)
        status = success(await client.call_tool("stt_get_status"))
        assert status["loaded_engines"] == []
        report["default_engine"] = status["default_engine"]
        report["tools"] = sorted(TOOLS)
        invalid = await client.call_tool("stt_transcribe", {"params": {"input_path": "relative.wav"}})
        assert invalid.is_error
        for sample in samples:
            transcript = success(await client.call_tool("stt_transcribe", {
                "params": {"input_path": str(sample.resolve()), "engine": engine, "limit": 1},
            }))
            assert transcript["text"]
            assert len(transcript["segments"]) <= 1
            transcript_id = transcript["transcript_id"]
            offset, segments = 0, []
            while True:
                page = success(await client.call_tool("stt_get_transcript", {
                    "params": {"transcript_id": transcript_id, "offset": offset, "limit": 3},
                }))
                assert page["timings"] == transcript["timings"]
                segments.extend(page["segments"])
                if not page["has_more"]:
                    break
                offset = page["next_offset"]
            assert len(segments) == transcript["total_segments"]
            with tempfile.TemporaryDirectory(prefix="stt-mcp-check-") as directory:
                for output_format in ("json", "srt", "ass", "text"):
                    target = Path(directory) / f"字幕 ' output.{output_format}"
                    arguments = {"params": {"transcript_id": transcript_id,
                                             "output_path": str(target), "format": output_format}}
                    exported = success(await client.call_tool("stt_export_transcript", arguments))
                    assert exported["bytes_written"] == target.stat().st_size > 0
                    original = target.read_bytes()
                    assert (await client.call_tool("stt_export_transcript", arguments)).is_error
                    assert target.read_bytes() == original
                    if output_format == "json":
                        saved = json.loads(original)
                        assert saved["text"] == transcript["text"]
                        assert saved["segments"] == segments
            report["samples"].append({"path": str(sample.resolve()), "engine": transcript["engine"],
                                      "duration": transcript["duration"], "segments": len(segments),
                                      "preview": transcript["text"][:120], "timings": transcript["timings"]})
    async with Client(params, mode="legacy", read_timeout_seconds=30) as client:
        assert {tool.name for tool in (await client.list_tools()).tools} == TOOLS
        success(await client.call_tool("stt_get_status"))
    report["modern_and_legacy_stdio"] = "passed"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, action="append", default=[],
                        help="Local audio/video to transcribe; may be repeated.")
    parser.add_argument("--engine", choices=("auto", "sensevoice", "sensevoice-mlx", "qwen", "tinyasr"), default="sensevoice",
                        help="Engine for model inference checks (default: sensevoice).")
    options = parser.parse_args()
    print(json.dumps(asyncio.run(check(options.sample, options.engine)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
