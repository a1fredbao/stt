"""Exercise the MCP contract in memory without loading speech models."""
from __future__ import annotations

import asyncio
import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import anyio
from mcp import Client

from stt_mcp import create_server


class FakeSession:
    """Return deterministic full transcripts while recording model-session use."""

    def __init__(self):
        self.calls = []
        self.close_count = 0
        self.fail_next = False
        self.segments = [
            {"start": index * 2.0, "end": index * 2.0 + 1.5,
             "text": f"Sentence {index + 1}: a sufficiently detailed speech fragment."}
            for index in range(5)
        ]
        self.text = " ".join(segment["text"] for segment in self.segments)

    def transcribe(self, path, **kwargs):
        self.calls.append((Path(path), kwargs))
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("The test model failed; try the request again.")
        return {
            "schema_version": 1, "ok": True, "input": str(path),
            "engine": "sensevoice", "language": "en", "duration": 10.0,
            "text": self.text, "segments": copy.deepcopy(self.segments),
            "timing_kind": "ctc", "artifacts": {},
            "timings": {"decode_seconds": 0.01, "load_seconds": 0.1,
                        "transcribe_seconds": 0.02, "total_seconds": 0.13},
        }

    def close(self):
        self.close_count += 1


class BlockingSession(FakeSession):
    """Keep inference active until the test has submitted competing calls."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.counter_lock = threading.Lock()
        self.active = 0
        self.maximum_active = 0
        self.started = 0

    def transcribe(self, path, **kwargs):
        with self.counter_lock:
            self.active += 1
            self.started += 1
            self.maximum_active = max(self.maximum_active, self.active)
        self.entered.set()
        try:
            if not self.release.wait(timeout=3):
                raise RuntimeError("Test inference was not released")
            return super().transcribe(path, **kwargs)
        finally:
            with self.counter_lock:
                self.active -= 1


class MCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory_context = tempfile.TemporaryDirectory(prefix="stt-mcp-test-")
        self.addCleanup(self.directory_context.cleanup)
        self.directory = Path(self.directory_context.name).resolve()
        self.source = self.directory / "中文 ' audio.wav"
        self.source.write_bytes(b"original media bytes")
        self.session = FakeSession()
        self.factory_calls = 0

        def factory():
            self.factory_calls += 1
            return self.session

        self.server = create_server(session_factory=factory)

    async def call(self, client, name, params=None):
        arguments = {} if params is None else {"params": params}
        return await client.call_tool(name, arguments)

    def success(self, result):
        self.assertFalse(result.is_error, result.content)
        self.assertIsInstance(result.structured_content, dict)
        return result.structured_content

    def failure(self, result):
        self.assertTrue(result.is_error, result)
        self.assertTrue(result.content, "MCP errors must explain how the call failed")

    async def transcribe(self, client, **params):
        return self.success(await self.call(
            client, "stt_transcribe", {"input_path": str(self.source), **params}
        ))

    async def test_server_and_status_do_not_load_a_model(self):
        self.assertEqual(self.factory_calls, 0)
        async with Client(self.server) as client:
            status = self.success(await self.call(client, "stt_get_status"))
            self.assertTrue(status)
            self.assertEqual(self.factory_calls, 0)
        self.assertEqual(self.session.close_count, 0)

    async def test_cancelled_lifespan_closes_the_loaded_session(self):
        with anyio.CancelScope() as scope:
            async with self.server.settings.lifespan(self.server) as runtime:
                runtime.session = self.session
                scope.cancel()
                await anyio.sleep(0)
        self.assertEqual(self.session.close_count, 1)

    async def test_transcription_passes_options_and_reuses_session_until_close(self):
        async with Client(self.server) as client:
            first = await self.transcribe(
                client, engine="qwen", language="en", batch_size=2, chunk_duration=15
            )
            second = await self.transcribe(client)
            self.assertTrue(first["transcript_id"])
            self.assertTrue(second["transcript_id"])
            self.assertEqual(first["input"], str(self.source))
            self.assertEqual(first["timing_kind"], "ctc")
            self.assertEqual(first["duration"], 10.0)
            self.assertEqual(self.factory_calls, 1)
            self.assertEqual(len(self.session.calls), 2)
            self.assertEqual(self.session.calls[0], (self.source, {
                "engine": "qwen", "language": "en", "batch_size": 2,
                "chunk_duration": 15,
            }))
            self.assertEqual(self.session.close_count, 0)
        self.assertEqual(self.session.close_count, 1)

    async def test_tinyasr_engine_and_word_timing_survive_transcription_and_pagination(self):
        transcribe = self.session.transcribe

        def tinyasr_result(path, **kwargs):
            result = transcribe(path, **kwargs)
            result.update(engine="tinyasr", timing_kind="word")
            return result

        with patch.object(self.session, "transcribe", side_effect=tinyasr_result):
            async with Client(self.server) as client:
                first = await self.transcribe(client, engine="tinyasr", language="zh", limit=1)
                page = self.success(await self.call(client, "stt_get_transcript", {
                    "transcript_id": first["transcript_id"], "offset": 1, "limit": 2,
                }))
        self.assertEqual(first["engine"], "tinyasr")
        self.assertEqual(first["timing_kind"], "word")
        self.assertEqual(page["timing_kind"], "word")
        self.assertEqual(page["segments"], self.session.segments[1:3])
        self.assertEqual(len(self.session.calls), 1)
        self.assertEqual(self.session.calls[0][1]["engine"], "tinyasr")
        self.assertEqual(self.session.calls[0][1]["language"], "zh")

    async def test_concurrent_calls_never_enter_shared_session_together(self):
        self.session = BlockingSession()
        async with Client(self.server) as client:
            requests = [asyncio.create_task(self.call(
                client, "stt_transcribe", {"input_path": str(self.source)}
            )) for _ in range(4)]
            try:
                entered = await asyncio.to_thread(self.session.entered.wait, 2)
                # The first inference remains blocked while competing MCP
                # requests are dispatched to the server's worker threads.
                await asyncio.sleep(0.05)
                with self.session.counter_lock:
                    started_before_release = self.session.started
            finally:
                self.session.release.set()
            results = await asyncio.wait_for(asyncio.gather(*requests), timeout=5)
            self.assertTrue(entered, "The first inference never started")
            self.assertEqual(started_before_release, 1)
            self.assertEqual(self.session.maximum_active, 1)
            self.assertEqual(len(self.session.calls), 4)
            self.assertEqual(self.factory_calls, 1)
            ids = [self.success(result)["transcript_id"] for result in results]
            self.assertEqual(len(set(ids)), 4)
        self.assertEqual(self.session.close_count, 1)

    async def test_invalid_transcription_parameters_do_not_start_inference(self):
        invalid = [
            {"input_path": "relative.wav"},
            {"input_path": "https://example.com/audio.wav"},
            {"engine": "unknown"}, {"language": "de"},
            {"batch_size": 0}, {"batch_size": 33}, {"batch_size": True},
            {"chunk_duration": 0}, {"chunk_duration": 601},
            {"offset": -1}, {"limit": 0}, {"limit": 201},
            {"max_text_chars": 99}, {"max_text_chars": 100001},
        ]
        async with Client(self.server) as client:
            for change in invalid:
                with self.subTest(change=change):
                    self.failure(await self.call(client, "stt_transcribe", {
                        "input_path": str(self.source), **change,
                    }))
        self.assertEqual(self.session.calls, [])
        self.assertEqual(self.factory_calls, 0)

    async def test_pages_preserve_full_result_and_do_not_repeat_inference(self):
        async with Client(self.server) as client:
            first = await self.transcribe(client, offset=1, limit=2, max_text_chars=100)
            self.assertEqual(first["segments"], self.session.segments[1:3])
            self.assertEqual(first["total_segments"], 5)
            self.assertEqual(first["offset"], 1)
            self.assertTrue(first["has_more"])
            self.assertEqual(first["next_offset"], 3)
            self.assertTrue(first["text_truncated"])
            self.assertLessEqual(len(first["text"]), 100)
            self.assertTrue(self.session.text.startswith(first["text"]))

            last = self.success(await self.call(client, "stt_get_transcript", {
                "transcript_id": first["transcript_id"], "offset": 3, "limit": 2,
                "max_text_chars": 1000,
            }))
            self.assertEqual(last["segments"], self.session.segments[3:])
            self.assertEqual(last["transcript_id"], first["transcript_id"])
            self.assertEqual(last["text"], self.session.text)
            self.assertFalse(last["text_truncated"])
            self.assertFalse(last["has_more"])
            self.assertIsNone(last["next_offset"])
            self.assertEqual(len(self.session.calls), 1)

    async def test_offset_past_last_segment_returns_an_empty_final_page(self):
        async with Client(self.server) as client:
            transcript = await self.transcribe(client)
            page = self.success(await self.call(client, "stt_get_transcript", {
                "transcript_id": transcript["transcript_id"], "offset": 50,
            }))
            self.assertEqual(page["segments"], [])
            self.assertEqual(page["total_segments"], 5)
            self.assertFalse(page["has_more"])
            self.assertIsNone(page["next_offset"])

    async def test_missing_transcript_is_an_error_and_status_still_works(self):
        async with Client(self.server) as client:
            self.failure(await self.call(client, "stt_get_transcript", {
                "transcript_id": "no-such-transcript",
            }))
            self.failure(await self.call(client, "stt_export_transcript", {
                "transcript_id": "no-such-transcript",
                "output_path": str(self.directory / "missing.txt"), "format": "text",
            }))
            self.success(await self.call(client, "stt_get_status"))
        self.assertEqual(self.factory_calls, 0)
        self.assertFalse((self.directory / "missing.txt").exists())

    async def test_export_uses_full_cached_result_despite_preview_limits(self):
        async with Client(self.server) as client:
            transcript = await self.transcribe(client, limit=1, max_text_chars=100)
            for format_name in ("text", "json", "srt", "ass"):
                with self.subTest(format=format_name):
                    target = self.directory / f"字幕 ' export.{format_name}"
                    exported = self.success(await self.call(client, "stt_export_transcript", {
                        "transcript_id": transcript["transcript_id"],
                        "output_path": str(target), "format": format_name,
                    }))
                    self.assertEqual(exported["output_path"], str(target))
                    self.assertEqual(exported["format"], format_name)
                    self.assertEqual(exported["bytes_written"], len(target.read_bytes()))
                    content = target.read_text(encoding="utf-8")
                    if format_name == "text":
                        self.assertEqual(content.strip(), self.session.text)
                    elif format_name == "json":
                        data = json.loads(content)
                        self.assertEqual(data["text"], self.session.text)
                        self.assertEqual(data["segments"], self.session.segments)
                    else:
                        self.assertIn(self.session.segments[-1]["text"], content)
                        if format_name == "srt":
                            self.assertIn("00:00:08,000 --> 00:00:09,500", content)
                        else:
                            self.assertIn("[Events]", content)
                            self.assertIn("0:00:08.00,0:00:09.50", content)
            self.assertEqual(len(self.session.calls), 1)

    async def test_export_preserves_existing_file_until_overwrite_is_explicit(self):
        target = self.directory / "existing.txt"
        target.write_bytes(b"keep this previous transcript")
        async with Client(self.server) as client:
            transcript = await self.transcribe(client)
            params = {
                "transcript_id": transcript["transcript_id"],
                "output_path": str(target), "format": "text",
            }
            self.failure(await self.call(client, "stt_export_transcript", params))
            self.assertEqual(target.read_bytes(), b"keep this previous transcript")
            self.success(await self.call(client, "stt_export_transcript", {
                **params, "overwrite": True,
            }))
            self.assertEqual(target.read_text().strip(), self.session.text)

    async def test_export_cannot_replace_source_even_with_overwrite(self):
        async with Client(self.server) as client:
            transcript = await self.transcribe(client)
            self.failure(await self.call(client, "stt_export_transcript", {
                "transcript_id": transcript["transcript_id"],
                "output_path": str(self.source), "format": "text", "overwrite": True,
            }))
        self.assertEqual(self.source.read_bytes(), b"original media bytes")

    async def test_export_cannot_replace_source_symlink_or_hardlink(self):
        async with Client(self.server) as client:
            transcript = await self.transcribe(client)
            for kind in ("symlink", "hardlink"):
                with self.subTest(kind=kind):
                    target = self.directory / f"source-{kind}.txt"
                    if kind == "symlink":
                        target.symlink_to(self.source)
                    else:
                        target.hardlink_to(self.source)
                    self.failure(await self.call(client, "stt_export_transcript", {
                        "transcript_id": transcript["transcript_id"],
                        "output_path": str(target), "format": "text", "overwrite": True,
                    }))
                    self.assertTrue(target.samefile(self.source))
                    self.assertEqual(target.is_symlink(), kind == "symlink")
                    self.assertEqual(target.read_bytes(), b"original media bytes")
                    self.assertEqual(self.source.read_bytes(), b"original media bytes")

    async def test_export_rejects_relative_output_and_unsupported_format(self):
        async with Client(self.server) as client:
            transcript = await self.transcribe(client)
            for changes in ({"output_path": "relative.txt"}, {"format": "html"}):
                with self.subTest(changes=changes):
                    self.failure(await self.call(client, "stt_export_transcript", {
                        "transcript_id": transcript["transcript_id"],
                        "output_path": str(self.directory / "unused.txt"),
                        "format": "text", **changes,
                    }))
        self.assertFalse((self.directory / "unused.txt").exists())

    async def test_model_failure_allows_retry_and_closes_reused_session(self):
        self.session.fail_next = True
        async with Client(self.server) as client:
            self.failure(await self.call(client, "stt_transcribe", {
                "input_path": str(self.source),
            }))
            transcript = await self.transcribe(client)
            self.assertEqual(transcript["text"], self.session.text)
            self.assertEqual(self.factory_calls, 1)
            self.assertEqual(len(self.session.calls), 2)
        self.assertEqual(self.session.close_count, 1)

    async def test_cache_evicts_oldest_after_eight_complete_transcripts(self):
        async with Client(self.server) as client:
            ids = []
            for index in range(9):
                source = self.directory / f"recording-{index}.wav"
                source.write_bytes(b"test audio")
                transcript = await self.transcribe(client, input_path=str(source))
                ids.append(transcript["transcript_id"])
            self.failure(await self.call(client, "stt_get_transcript", {
                "transcript_id": ids[0],
            }))
            for transcript_id in ids[1:]:
                self.success(await self.call(client, "stt_get_transcript", {
                    "transcript_id": transcript_id,
                }))
            self.assertEqual(len(self.session.calls), 9)
            self.assertEqual(self.factory_calls, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
