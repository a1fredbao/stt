"""Model-free checks for timing offsets, model reuse, and bounded Qwen batches."""
from __future__ import annotations

import contextlib
import io
import types
import unittest
from unittest.mock import patch

import numpy as np

from sttlib.backends import MLXBackend, ctc_tokens
from sttlib.media import AudioChunk
from sttlib.pipeline import Session, join_text, token_segments


class TokenTimingTests(unittest.TestCase):
    def test_ctc_collapses_repeats_but_keeps_repetition_after_blank(self):
        vocabulary = ["<blank>", "▁hello", ".", "<|en|>"]
        spans = ctc_tokens([1, 1, 0, 1, 2, 2, 3], vocabulary.__getitem__, duration=0.33)
        self.assertEqual([item["text"] for item in spans], [" hello", " hello", "."])
        self.assertAlmostEqual(spans[0]["start"], 0)
        self.assertAlmostEqual(spans[0]["end"], 0.12)
        self.assertAlmostEqual(spans[1]["start"], 0.18)
        self.assertAlmostEqual(spans[-1]["end"], 0.33)

    def test_ctc_drops_tokens_beyond_original_short_clip(self):
        spans = ctc_tokens([0, 1], lambda token: "▁word", duration=0.03)
        self.assertEqual(spans, [])

    def test_punctuation_and_silence_make_cues_at_original_audio_offsets(self):
        tokens = [{"text": " Hello", "start": 0.3, "end": 0.6},
                  {"text": ".", "start": 0.7, "end": 0.76},
                  {"text": "你好", "start": 2.0, "end": 2.3},
                  {"text": " 世界", "start": 3.5, "end": 3.8}]
        segments = token_segments(tokens, offset=30)
        self.assertEqual([segment["text"] for segment in segments], ["Hello.", "你好", "世界"])
        self.assertAlmostEqual(segments[0]["start"], 30.3)
        self.assertAlmostEqual(segments[-1]["end"], 33.8)

    def test_long_cue_is_bounded_without_losing_token_text(self):
        tokens = [{"text": " word", "start": i * 0.4, "end": (i + 1) * 0.4} for i in range(45)]
        segments = token_segments(tokens)
        self.assertGreater(len(segments), 1)
        self.assertTrue(all(segment["end"] - segment["start"] <= 7 for segment in segments))
        self.assertEqual(" ".join(segment["text"] for segment in segments), " ".join(["word"] * 45))

    def test_join_text_keeps_chinese_and_separates_english_chunks(self):
        self.assertEqual(join_text(["你好", "世界。", "", "再见。"]), "你好世界。再见。")
        self.assertEqual(join_text(["Hello.", "World!"]), "Hello. World!")


class FakeBackend:
    timing_kind = "ctc"

    def __init__(self):
        self.calls = []
        self.closed = False

    def transcribe(self, chunks, language, batch_size, chunk_duration):
        self.calls.append((chunks, language, batch_size, chunk_duration))
        print("backend progress")
        return [{"start": chunk.start, "end": chunk.end, "text": "Hello.", "language": "en",
                 "tokens": [{"text": " Hello", "start": 0.12, "end": 0.3},
                            {"text": ".", "start": 0.3, "end": 0.36}]}
                for chunk in chunks]

    def close(self):
        self.closed = True


class SessionTests(unittest.TestCase):
    def test_repeated_files_reuse_model_and_keep_offsets_past_thirty_seconds(self):
        waveform = np.ones(62 * 16000, dtype=np.float32)
        backend = FakeBackend()
        session = Session()
        stdout, stderr = io.StringIO(), io.StringIO()
        def load(engine):
            print("model loading")
            return backend
        with (patch("sttlib.pipeline.decode_audio", return_value=waveform) as decode,
              patch("sttlib.pipeline.load_backend", side_effect=load) as loader,
              contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
            first = session.transcribe("first.wav", engine="sensevoice", language="en")
            second = session.transcribe("second.wav", engine="sensevoice", language="en")
        self.assertEqual(loader.call_count, 1)
        self.assertEqual(decode.call_count, 2)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(second["timings"]["load_seconds"], 0)
        self.assertEqual(first["duration"], 62)
        self.assertEqual(first["text"], "Hello. Hello. Hello.")
        self.assertEqual(len(first["segments"]), 3)
        self.assertAlmostEqual(first["segments"][-1]["start"], 60.12)
        self.assertEqual(first["timing_kind"], "ctc")
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("model loading", stderr.getvalue())
        self.assertIn("backend progress", stderr.getvalue())
        session.close()
        self.assertTrue(backend.closed)
        self.assertEqual(session.backends, {})

    def test_empty_and_silent_inputs_need_no_model(self):
        for waveform in (np.array([], dtype=np.float32), np.zeros(16000, dtype=np.float32)):
            with self.subTest(samples=len(waveform)):
                session = Session()
                with (patch("sttlib.pipeline.decode_audio", return_value=waveform),
                      patch("sttlib.pipeline.load_backend") as loader):
                    result = session.transcribe("silent.wav", engine="sensevoice")
                self.assertFalse(loader.called)
                self.assertEqual(result["text"], "")
                self.assertEqual(result["segments"], [])
                self.assertEqual(result["duration"], len(waveform) / 16000)

    def test_sensevoice_rejects_oversize_chunks_before_decoding(self):
        with patch("sttlib.pipeline.decode_audio") as decode:
            with self.assertRaises(ValueError):
                Session().transcribe("input.wav", engine="sensevoice", chunk_duration=31)
        self.assertFalse(decode.called)

    def test_punctuation_only_silent_tail_is_not_a_subtitle(self):
        backend = FakeBackend()
        backend.transcribe = lambda chunks, *args: [
            {"start": 0, "end": 0.1, "text": "。!?", "language": "zh",
             "tokens": [{"text": "。!?", "start": 0, "end": 0.06}]}]
        session = Session()
        with (patch("sttlib.pipeline.decode_audio", return_value=np.full(1600, 1e-7, dtype=np.float32)),
              patch("sttlib.pipeline.load_backend", return_value=backend)):
            result = session.transcribe("silent-tail.wav", engine="sensevoice")
        self.assertEqual(result["text"], "")
        self.assertEqual(result["segments"], [])
        self.assertAlmostEqual(result["duration"], 0.1)
        session.close()


class FakeTinyASRBackend:
    timing_kind = "word"

    def __init__(self):
        self.calls = []
        self.detected_audio = []
        self.detected_language = "zh"
        self.close_count = 0
        self.fail_next = False

    def prepare(self, language):
        pass

    def detect_language(self, audio):
        self.detected_audio.append(audio)
        return self.detected_language

    def transcribe_audio(self, audio, language):
        self.calls.append((audio, language))
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("tinyasr transcription failed")
        duration = len(audio) / 16000
        return [{"start": 0.0, "end": duration, "text": "Complete.",
                 "language": language, "tokens": [
                     {"text": " Complete.", "start": duration - 1,
                      "end": duration - 0.2}]}]

    def close(self):
        self.close_count += 1


class TinyASRSessionTests(unittest.TestCase):
    def setUp(self):
        self.waveform = np.ones(62 * 16000, dtype=np.float32)
        self.backend = FakeTinyASRBackend()
        self.session = Session()
        self.addCleanup(self.session.close)
        self.decode = patch("sttlib.pipeline.decode_audio", return_value=self.waveform)
        self.decode.start()
        self.addCleanup(self.decode.stop)
        self.factory_patch = patch("sttlib.pipeline.TinyASRBackend", return_value=self.backend)
        self.factory = self.factory_patch.start()
        self.factory.timing_kind = "word"
        self.addCleanup(self.factory_patch.stop)

    def test_native_segmenter_receives_complete_audio_and_preserves_late_timestamps(self):
        with patch("sttlib.pipeline.split_audio") as split:
            result = self.session.transcribe("long.wav", engine="tinyasr", language="en",
                                             batch_size=32, chunk_duration=0.25)
        split.assert_not_called()
        self.assertIs(self.backend.calls[0][0], self.waveform)
        self.assertEqual(self.backend.calls[0][1], "en")
        self.assertEqual(result["duration"], 62)
        self.assertEqual(result["text"], "Complete.")
        self.assertEqual(result["timing_kind"], "word")
        self.assertEqual(result["segments"], [
            {"start": 61.0, "end": 61.8, "text": "Complete."}])

    def test_auto_language_and_explicit_language_reuse_one_backend_until_close(self):
        automatic = self.session.transcribe("first.wav", engine="tinyasr")
        explicit = self.session.transcribe("second.wav", engine="tinyasr", language="en")
        self.factory.assert_called_once_with()
        self.assertEqual(automatic["language"], "zh")
        self.assertEqual(explicit["language"], "en")
        self.assertEqual([language for _, language in self.backend.calls], ["zh", "en"])
        self.assertEqual(len(self.backend.detected_audio), 1)
        self.assertIs(self.backend.detected_audio[0], self.waveform)
        self.session.close()
        self.session.close()
        self.assertEqual(self.backend.close_count, 1)
        self.assertEqual(self.session.backends, {})

    def test_failure_releases_backend_and_next_request_can_retry(self):
        replacement = FakeTinyASRBackend()
        self.backend.fail_next = True
        self.factory.side_effect = [self.backend, replacement]
        with self.assertRaisesRegex(RuntimeError, "tinyasr transcription failed"):
            self.session.transcribe("first.wav", engine="tinyasr", language="en")
        self.assertEqual(self.backend.close_count, 1)
        self.assertEqual(self.session.backends, {})
        result = self.session.transcribe("second.wav", engine="tinyasr", language="en")
        self.assertEqual(result["text"], "Complete.")
        self.assertEqual(self.factory.call_count, 2)
        self.assertIs(self.session.backends["tinyasr"], replacement)
        self.session.close()
        self.assertEqual(replacement.close_count, 1)

    def test_no_speech_detected_returns_empty_transcript_without_recognition(self):
        self.backend.detected_language = None
        result = self.session.transcribe("noise.wav", engine="tinyasr")
        self.assertEqual(self.backend.calls, [])
        self.assertEqual(result["text"], "")
        self.assertEqual(result["segments"], [])
        self.assertEqual(result["timing_kind"], "word")


class QwenBoundedBatchTests(unittest.TestCase):
    def backend(self, generate):
        backend = MLXBackend.__new__(MLXBackend)
        backend.engine = "qwen"
        backend.model = types.SimpleNamespace(generate=generate)
        return backend

    def chunks(self, count=9):
        return [AudioChunk(start=index * 2, end=(index + 1) * 2,
                           samples=np.ones(32000, dtype=np.float32)) for index in range(count)]

    def test_long_input_resets_token_budget_each_batch_and_covers_last_chunk(self):
        calls = []
        def generate(audio, **kwargs):
            calls.append((len(audio), kwargs))
            duration = len(audio) / 16000
            return types.SimpleNamespace(segments=[{"start": 0, "end": duration,
                                                   "text": "batch", "language": "English"}], generation_tokens=5000)
        output = self.backend(generate).transcribe(self.chunks(), "en", 4, 30)
        self.assertEqual([samples for samples, _ in calls], [128000, 128000, 32000])
        self.assertEqual([kwargs["max_tokens"] for _, kwargs in calls], [8192, 8192, 8192])
        self.assertTrue(all(kwargs["language"] == "English" for _, kwargs in calls))
        self.assertEqual([(item["start"], item["end"]) for item in output], [(0, 8), (8, 16), (16, 18)])

    def test_exhausted_token_budget_reports_failure_instead_of_partial_success(self):
        def generate(audio, **kwargs):
            return types.SimpleNamespace(segments=[{"start": 0, "end": len(audio) / 16000, "text": "partial"}],
                                         generation_tokens=8192)
        with self.assertRaisesRegex(RuntimeError, "token limit"):
            self.backend(generate).transcribe(self.chunks(1), "zh", 4, 30)

    def test_auto_language_prefix_is_cleaned_in_every_batched_segment(self):
        calls = []
        def generate(audio, **kwargs):
            calls.append(kwargs)
            second_text = ("language Chinese<asr_text>你好。" if len(calls) == 1
                           else "language English<asr_text>World.")
            return types.SimpleNamespace(segments=[
                {"start": 0, "end": 2, "text": "Hello.", "language": "English"},
                {"start": 2, "end": 4, "text": second_text, "language": "English"},
            ], generation_tokens=20)
        chunks = [AudioChunk(start=30 + chunk.start, end=30 + chunk.end, samples=chunk.samples)
                  for chunk in self.chunks(4)]
        output = self.backend(generate).transcribe(chunks, "auto", 2, 30)
        self.assertEqual([item["text"] for item in output], ["Hello.", "你好。", "Hello.", "World."])
        self.assertEqual([item["language"] for item in output], ["en", "zh", "en", "en"])
        self.assertEqual([(item["start"], item["end"]) for item in output], [(30, 32), (32, 34), (34, 36), (36, 38)])
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call["language"] is None for call in calls))

    def test_incomplete_audio_coverage_reports_failure(self):
        def generate(audio, **kwargs):
            return types.SimpleNamespace(segments=[{"start": 0, "end": 0.5, "text": "partial"}], generation_tokens=10)
        with self.assertRaisesRegex(RuntimeError, "complete audio"):
            self.backend(generate).transcribe(self.chunks(1), "auto", 4, 30)


if __name__ == "__main__":
    unittest.main(verbosity=2)
