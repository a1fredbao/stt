"""Exercise the installed Qwen3-ASR scheduler without Metal or model weights."""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib.metadata
import importlib.util
import io
import json
import tempfile
from pathlib import Path
import time
import types
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parent


def load_scheduler():
    # Execute the real installed scheduling and splitting code. Only expensive
    # decoding is faked, so changing the library's batch gate can fail this test.
    source = importlib.metadata.distribution("mlx-audio").locate_file(
        "mlx_audio/stt/models/qwen3_asr/qwen3_asr.py"
    )
    tree = ast.parse(source.read_text())
    split_audio = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "split_audio_into_chunks"
    )
    model = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(
            isinstance(method, ast.FunctionDef)
            and method.name == "_generate_one"
            for method in node.body
        )
    )
    methods = [
        node
        for node in model.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"generate", "_generate_one"}
    ]
    code = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            split_audio,
            ast.ClassDef(
                name="Scheduler",
                bases=[],
                keywords=[],
                body=methods,
                decorator_list=[],
            ),
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(code)
    namespace = {
        "np": np,
        "time": time,
        "mx": types.SimpleNamespace(
            array=type("UnusedMLXArray", (), {}), clear_cache=lambda: None
        ),
        "tqdm": lambda items, **kwargs: items,
        "STTOutput": lambda **kwargs: types.SimpleNamespace(**kwargs),
    }
    exec(compile(code, str(source), "exec"), namespace)
    return namespace["Scheduler"]


class FakeModel(load_scheduler()):
    sample_rate = 10
    _tokenizer = object()
    _feature_extractor = object()

    def __init__(self):
        self.calls = []
        self.kwargs = None

    def generate(self, audio, **kwargs):
        self.kwargs = kwargs.copy()
        return super().generate(audio, **kwargs)

    def _generate_chunks_batched(self, chunks, **kwargs):
        self.calls.append(("batch", len(chunks), kwargs["batch_size"]))
        count = len(chunks)
        return ["transcript"] * count, [1] * count, [1] * count, [True] * count

    def _generate_single_chunk(self, chunk, **kwargs):
        self.calls.append(("single", len(chunk)))
        return "transcript", 1, 1


def import_frontend():
    spec = importlib.util.spec_from_file_location("stt_under_test", ROOT / "stt.py")
    frontend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frontend)
    return frontend


def run_scheduler(duration=120, batch_size=4, chunk_duration=30, language="English"):
    model = FakeModel()
    waveform = np.zeros(int(duration * model.sample_rate), dtype=np.float32)
    modules = {name: types.ModuleType(name) for name in (
        "mlx_audio", "mlx_audio.stt", "mlx_audio.stt.utils",
        "mlx_audio.lm", "mlx_audio.lm.sample_utils",
    )}
    modules["mlx_audio.stt.utils"].merge_hotwords = lambda prompt, hotwords: prompt
    modules["mlx_audio.stt.utils"].load_audio = lambda path: waveform
    modules["mlx_audio.lm.sample_utils"].make_sampler = lambda *args, **kwargs: object()
    modules["mlx_audio.lm.sample_utils"].make_logits_processors = lambda **kwargs: None
    with patch.dict("sys.modules", modules):
        result = model.generate(waveform, language=language, batch_size=batch_size, chunk_duration=chunk_duration)
    return model, result


class BatchSchedulingTests(unittest.TestCase):
    def test_two_minute_audio_enters_real_installed_batch_branch(self):
        model, result = run_scheduler()
        self.assertTrue(any(call[0] == "batch" and call[1] > 1 for call in model.calls), model.calls)
        self.assertGreater(len(result.segments), 1)
        self.assertAlmostEqual(sum(segment["end"] - segment["start"] for segment in result.segments), 120)
        self.assertEqual(result.segments[-1]["end"], 120)

    def test_short_audio_stays_single_and_preserves_language(self):
        model, result = run_scheduler(duration=5, language="Chinese")
        self.assertEqual(model.calls, [("single", 50)])
        self.assertEqual(result.text, "transcript")
        self.assertEqual(result.segments[0]["language"], "Chinese")

    def test_explicit_batch_controls_reach_real_scheduler(self):
        model, result = run_scheduler(batch_size=2, chunk_duration=20)
        self.assertTrue(any(call[0] == "batch" and call[2] == 2 for call in model.calls), model.calls)
        self.assertEqual(result.segments[-1]["end"], 120)

    def test_previous_serial_schedule_is_available(self):
        model, result = run_scheduler(batch_size=1, chunk_duration=1200)
        self.assertEqual(model.calls, [("single", 1200)])
        self.assertEqual(result.text, "transcript")


class FakeSession:
    def __init__(self, error=None):
        self.calls = []
        self.closed = False
        self.error = error

    def transcribe(self, path, **kwargs):
        self.calls.append((path, kwargs))
        if self.error:
            raise self.error
        return {"schema_version": 1, "ok": True, "input": str(path), "engine": "sensevoice",
                "language": "zh", "duration": 1.5, "text": "你好 world。",
                "segments": [{"start": 0.12, "end": 1.2, "text": "你好 world。"}],
                "timing_kind": "ctc", "artifacts": {},
                "timings": {"load_seconds": 0.2, "transcribe_seconds": 0.1, "total_seconds": 0.4}}

    def close(self):
        self.closed = True


def run_cli(argv, session=None, stdin=""):
    frontend = import_frontend()
    session = session if session is not None else FakeSession()
    stdout, stderr = io.StringIO(), io.StringIO()
    with (patch.object(frontend, "new_session", return_value=session) as create,
          patch("sys.stdin", io.StringIO(stdin)),
          contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
        code = frontend.main(argv)
    return code, stdout.getvalue(), stderr.getvalue(), session, create.call_count


class CLITests(unittest.TestCase):
    def setUp(self):
        (ROOT / ".work").mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=ROOT / ".work", prefix="cli-test-")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def test_plain_stdout_and_legacy_language_alias(self):
        code, stdout, stderr, session, _ = run_cli(["中文 ' \"音频.wav", "-l", "Chinese"])
        self.assertEqual(code, 0)
        self.assertEqual(stdout, "你好 world。\n")
        self.assertEqual(stderr, "")
        self.assertEqual(session.calls[0][1]["language"], "zh")
        self.assertEqual(session.calls[0][1]["batch_size"], 4)
        self.assertTrue(session.closed)

    def test_stats_are_only_on_stderr(self):
        code, stdout, stderr, _, _ = run_cli(["audio.wav", "--stats", "--format", "json"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(stdout)["ok"])
        self.assertIn("0.10s", stderr)
        self.assertIn("sensevoice", stderr)

    def test_json_success_with_atomic_subtitle_artifact(self):
        subtitle = self.directory / "中文 ' subtitle.srt"
        code, stdout, stderr, _, _ = run_cli(["audio.wav", "--format", "json", "--subtitle-output", str(subtitle)])
        payload = json.loads(stdout)
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["timing_kind"], "ctc")
        self.assertEqual(payload["artifacts"]["subtitle"], str(subtitle))
        self.assertIn("00:00:00,120 --> 00:00:01,200", subtitle.read_text())
        self.assertIn("你好 world。", subtitle.read_text())
        self.assertFalse(list(self.directory.glob(".stt-*")))

    def test_output_file_contains_selected_format_and_suppresses_stdout(self):
        target = self.directory / "result.json"
        code, stdout, stderr, _, _ = run_cli(["audio.wav", "--format", "json", "-o", str(target)])
        self.assertEqual((code, stdout, stderr), (0, "", ""))
        self.assertEqual(json.loads(target.read_text())["text"], "你好 world。")

    def test_errors_are_machine_readable_and_nonzero(self):
        for error, expected in [(FileNotFoundError("missing file"), "file_not_found"),
                                (RuntimeError("model failed"), "transcription_failed")]:
            with self.subTest(error=error):
                code, stdout, stderr, session, _ = run_cli(["audio.wav", "--format=json"], FakeSession(error))
                self.assertNotEqual(code, 0)
                self.assertEqual(stderr, "")
                self.assertFalse(json.loads(stdout)["ok"])
                self.assertEqual(json.loads(stdout)["error"]["code"], expected)
                self.assertTrue(session.closed)

    def test_input_output_and_duplicate_output_collisions_fail_before_inference(self):
        source = self.directory / "source.srt"
        source.write_text("original")
        cases = [["-o", str(source)], ["--subtitle-output", str(source)],
                 ["-o", str(self.directory / "out.srt"), "--subtitle-output", str(self.directory / "out.srt")]]
        for flags in cases:
            with self.subTest(flags=flags):
                code, stdout, _, session, _ = run_cli([str(source), "--format", "json", *flags])
                self.assertEqual(code, 2)
                self.assertEqual(json.loads(stdout)["error"]["code"], "invalid_input")
                self.assertFalse(session.calls)
                self.assertEqual(source.read_text(), "original")

    def test_unsupported_subtitle_extension_fails_before_inference(self):
        code, stdout, _, session, _ = run_cli(["audio.wav", "--format", "json", "--subtitle-output", "result.txt"])
        self.assertEqual(code, 2)
        self.assertFalse(json.loads(stdout)["ok"])
        self.assertFalse(session.calls)

    def test_atomic_write_failure_preserves_existing_file_and_cleans_temp(self):
        frontend = import_frontend()
        target = self.directory / "existing.json"
        target.write_text("original")
        with patch.object(frontend.os, "replace", side_effect=OSError("disk failed")):
            with self.assertRaises(OSError):
                frontend.atomic_write(target, "new content")
        self.assertEqual(target.read_text(), "original")
        self.assertFalse(list(self.directory.glob(".stt-*")))

    def test_jsonl_valid_invalid_valid_reuses_one_session_and_echoes_ids(self):
        lines = [json.dumps({"id": "first", "input": "中文 audio.wav", "language": "zh"}),
                 json.dumps({"id": "bad", "input": "audio.wav", "batch_size": 0}),
                 "malformed JSON",
                 json.dumps({"id": 3, "input": "second.wav", "engine": "qwen", "language": "en"})]
        code, stdout, stderr, session, created = run_cli(["--serve"], stdin="\n".join(lines) + "\n")
        results = [json.loads(line) for line in stdout.splitlines()]
        self.assertEqual((code, stderr, created), (0, "", 1))
        self.assertEqual([result["ok"] for result in results], [True, False, False, True])
        self.assertEqual([results[i]["id"] for i in (0, 1, 3)], ["first", "bad", 3])
        self.assertEqual(len(session.calls), 2)
        self.assertTrue(session.closed)

    def test_jsonl_strict_numeric_input_validation(self):
        requests = [{"input": "a.wav", "batch_size": True},
                    {"input": "a.wav", "batch_size": 1.5},
                    {"input": "a.wav", "chunk_duration": False},
                    {"input": "a.wav", "chunk_duration": float("nan")},
                    {"input": "a.wav", "language": "Spanish"},
                    {"input": "a.wav", "output": 5}]
        code, stdout, _, session, _ = run_cli(["--serve"], stdin="\n".join(map(json.dumps, requests)) + "\n")
        self.assertEqual(code, 0)
        self.assertEqual(len(stdout.splitlines()), len(requests))
        self.assertTrue(all(not json.loads(line)["ok"] for line in stdout.splitlines()))
        self.assertFalse(session.calls)

    def test_jsonl_nonstandard_constants_cannot_terminate_the_service(self):
        lines = [json.dumps({"id": "first", "input": "first.wav"}),
                 '{"id":NaN,"input":"invalid.wav"}',
                 '{"id":Infinity,"input":"invalid.wav"}',
                 '{"id":-Infinity,"input":"invalid.wav"}',
                 '{"id":1e309,"input":"invalid.wav"}',
                 '{"id":-1e309,"input":"invalid.wav"}',
                 json.dumps({"id": "last", "input": "last.wav"})]
        code, stdout, stderr, session, created = run_cli(["--serve"], stdin="\n".join(lines) + "\n")
        results = [json.loads(line) for line in stdout.splitlines()]
        self.assertEqual((code, stderr, created), (0, "", 1))
        self.assertEqual([result["ok"] for result in results], [True, False, False, False, False, False, True])
        self.assertEqual([results[index]["id"] for index in (0, 6)], ["first", "last"])
        self.assertTrue(all(result["error"]["code"] == "invalid_input" for result in results[1:6]))
        self.assertEqual(len(session.calls), 2)
        self.assertTrue(session.closed)


class LightweightCLITests(unittest.TestCase):
    def run_without_mlx(self, argv):
        original_import = builtins.__import__

        def no_mlx(name, *args, **kwargs):
            if name.split(".")[0] in {"mlx", "mlx_audio"}:
                raise AssertionError(f"Unexpected model/Metal import: {name}")
            return original_import(name, *args, **kwargs)

        stdout, stderr = io.StringIO(), io.StringIO()
        with (patch("builtins.__import__", side_effect=no_mlx),
              contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
            try:
                code = import_frontend().main(argv)
            except SystemExit as exc:
                code = exc.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_help_does_not_import_mlx(self):
        code, stdout, stderr = self.run_without_mlx(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("--batch-size", stdout)
        self.assertIn("--chunk-duration", stdout)
        self.assertIn("--serve", stdout)
        self.assertEqual(stderr, "")

    def test_invalid_controls_fail_before_importing_mlx(self):
        cases = {"--batch-size": ["0", "-1", "1.5"],
                 "--chunk-duration": ["0", "-0.1", "nan", "inf", "-inf"]}
        for flag, values in cases.items():
            for value in values:
                with self.subTest(flag=flag, value=value):
                    code, stdout, stderr = self.run_without_mlx(["fixture.wav", f"{flag}={value}"])
                    self.assertEqual(code, 2)
                    self.assertEqual(stdout, "")
                    self.assertTrue(stderr.strip())

    def test_argument_errors_use_json_when_requested(self):
        code, stdout, stderr = self.run_without_mlx(["audio.wav", "--batch-size=0", "--format", "json"])
        self.assertEqual((code, stderr), (2, ""))
        self.assertEqual(json.loads(stdout)["error"]["code"], "invalid_input")


if __name__ == "__main__":
    unittest.main(verbosity=2)
