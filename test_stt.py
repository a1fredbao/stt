"""Exercise the installed Qwen3-ASR scheduler without Metal or model weights."""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib.metadata
import importlib.util
import io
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


def run_cli(argv, duration=120):
    model = FakeModel()
    loaded = []
    waveform = np.zeros(int(duration * model.sample_rate), dtype=np.float32)
    modules = {
        name: types.ModuleType(name)
        for name in (
            "mlx_audio",
            "mlx_audio.stt",
            "mlx_audio.stt.utils",
            "mlx_audio.lm",
            "mlx_audio.lm.sample_utils",
        )
    }

    def load(name):
        loaded.append(name)
        return model

    modules["mlx_audio.stt"].load = load
    modules["mlx_audio.stt.utils"].merge_hotwords = lambda prompt, hotwords: prompt
    modules["mlx_audio.stt.utils"].load_audio = lambda path: waveform
    modules["mlx_audio.lm.sample_utils"].make_sampler = lambda *args, **kwargs: object()
    modules["mlx_audio.lm.sample_utils"].make_logits_processors = lambda **kwargs: None
    stdout, stderr = io.StringIO(), io.StringIO()
    with (
        patch.dict("sys.modules", modules),
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        import_frontend().main(argv)
    return model, stdout.getvalue(), stderr.getvalue(), loaded


class BatchSchedulingTests(unittest.TestCase):
    def test_two_minute_audio_enters_native_batch_branch(self):
        model, stdout, stderr, loaded = run_cli(["fixture.wav"])
        self.assertEqual(model.kwargs["batch_size"], 4)
        self.assertEqual(model.kwargs["chunk_duration"], 30.0)
        self.assertTrue(
            any(call[0] == "batch" and call[1] > 1 for call in model.calls),
            f"Native scheduler stayed serial: {model.calls!r}",
        )
        self.assertIn("transcript", stdout)
        self.assertEqual(stderr, "")
        self.assertEqual(loaded, ["mlx-community/Qwen3-ASR-0.6B-8bit"])

    def test_short_audio_language_and_stdout_are_preserved(self):
        model, stdout, stderr, _ = run_cli(
            ["fixture.wav", "-l", "Chinese"], duration=5
        )
        self.assertEqual(model.kwargs["language"], "Chinese")
        self.assertEqual(model.calls, [("single", 50)])
        self.assertEqual(stdout, "transcript\n")
        self.assertEqual(stderr, "")

    def test_explicit_controls_reach_native_scheduler(self):
        model, _, _, _ = run_cli(
            ["fixture.wav", "-b", "2", "--chunk-duration", "20"]
        )
        self.assertEqual(model.kwargs["batch_size"], 2)
        self.assertEqual(model.kwargs["chunk_duration"], 20.0)
        self.assertTrue(any(call[0] == "batch" and call[2] == 2 for call in model.calls))

    def test_previous_serial_schedule_can_be_restored(self):
        model, stdout, _, _ = run_cli(
            ["fixture.wav", "--batch-size", "1", "--chunk-duration", "1200"]
        )
        self.assertEqual(model.calls, [("single", 1200)])
        self.assertEqual(stdout, "transcript\n")

    def test_stats_only_write_to_stderr(self):
        _, plain_stdout, plain_stderr, _ = run_cli(["fixture.wav"], duration=5)
        _, stats_stdout, stats_stderr, _ = run_cli(
            ["fixture.wav", "--stats"], duration=5
        )
        self.assertEqual(plain_stdout, "transcript\n")
        self.assertEqual(stats_stdout, plain_stdout)
        self.assertEqual(plain_stderr, "")
        self.assertTrue(stats_stderr.strip())


class LightweightCLITests(unittest.TestCase):
    def run_without_mlx(self, argv):
        original_import = builtins.__import__

        def no_mlx(name, *args, **kwargs):
            if name.split(".")[0] in {"mlx", "mlx_audio"}:
                raise AssertionError(f"Unexpected model/Metal import: {name}")
            return original_import(name, *args, **kwargs)

        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch("builtins.__import__", side_effect=no_mlx),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as exited,
        ):
            import_frontend().main(argv)
        return exited.exception.code, stdout.getvalue(), stderr.getvalue()

    def test_help_does_not_import_mlx(self):
        code, stdout, stderr = self.run_without_mlx(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("--batch-size", stdout)
        self.assertIn("--chunk-duration", stdout)
        self.assertEqual(stderr, "")

    def test_invalid_controls_fail_before_importing_mlx(self):
        cases = {
            "--batch-size": ["0", "-1"],
            "--chunk-duration": ["0", "-0.1", "nan", "inf", "-inf"],
        }
        for flag, values in cases.items():
            for value in values:
                with self.subTest(flag=flag, value=value):
                    code, stdout, stderr = self.run_without_mlx(
                        ["fixture.wav", f"{flag}={value}"]
                    )
                    self.assertEqual(code, 2)
                    self.assertEqual(stdout, "")
                    self.assertTrue(stderr.strip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
