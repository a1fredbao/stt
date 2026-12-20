import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sttlib.media import decode_audio, split_audio
from sttlib.subtitles import to_ass, to_srt


class MediaTests(unittest.TestCase):
    def test_split_preserves_all_samples_and_offsets(self):
        audio = np.arange(95, dtype=np.float32)
        chunks = split_audio(audio, sample_rate=10, max_seconds=3)
        self.assertGreater(len(chunks), 1)
        np.testing.assert_array_equal(np.concatenate([c.samples for c in chunks]), audio)
        self.assertEqual(chunks[0].start, 0.0)
        self.assertEqual(chunks[-1].end, 9.5)
        for chunk in chunks:
            self.assertLessEqual(chunk.samples.size, 30)
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous.end, current.start)

    def test_split_finds_a_quiet_boundary(self):
        audio = np.ones(65, dtype=np.float32)
        audio[25:29] = 0
        chunks = split_audio(audio, sample_rate=10, max_seconds=3)
        self.assertGreaterEqual(chunks[0].end, 2.5)
        self.assertLess(chunks[0].end, 2.9)
        np.testing.assert_array_equal(np.concatenate([c.samples for c in chunks]), audio)

    def test_silent_audio_uses_full_chunks(self):
        chunks = split_audio(np.zeros(65, dtype=np.float32), sample_rate=10, max_seconds=3)
        self.assertEqual([chunk.samples.size for chunk in chunks], [30, 30, 5])

    def test_empty_short_and_exact_length_audio(self):
        self.assertEqual(split_audio(np.zeros(0, dtype=np.float32)), [])
        for length in (1, 20, 30):
            chunks = split_audio(np.zeros(length, dtype=np.float32), sample_rate=10, max_seconds=3)
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0].samples.size, length)

    def test_invalid_input_is_rejected(self):
        for limit in (0, -1, float("inf"), float("nan"), 0.001):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                split_audio(np.ones(2), sample_rate=10, max_seconds=limit)
        with self.assertRaises(ValueError):
            split_audio(np.ones((2, 2)))

    def test_decode_uses_an_argument_array_for_a_literal_path(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "a clip;$(literal).wav"
            path.write_bytes(b"placeholder")
            pcm = np.array([0.1, -0.2, float("nan"), 2.0], dtype="<f4").tobytes()
            fake = subprocess.CompletedProcess([], 0, stdout=pcm, stderr=b"")
            with patch("sttlib.media._ffmpeg_path", return_value="/opt/homebrew/bin/ffmpeg"), patch("sttlib.media.subprocess.run", return_value=fake) as run:
                output = decode_audio(path)
            command = run.call_args.args[0]
            self.assertIsInstance(command, list)
            self.assertEqual(command[command.index("-i") + 1], str(path))
            self.assertNotIn("shell", run.call_args.kwargs)
            self.assertEqual(output.dtype, np.float32)
            np.testing.assert_allclose(output, [0.1, -0.2, 0, 1])

    def test_decode_reports_ffmpeg_failure(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "not-audio.bin"
            path.touch()
            fake = subprocess.CompletedProcess([], 1, stdout=b"", stderr=b"no audio stream")
            with patch("sttlib.media._ffmpeg_path", return_value="ffmpeg"), patch("sttlib.media.subprocess.run", return_value=fake):
                with self.assertRaisesRegex(RuntimeError, "no audio stream"):
                    decode_audio(path)


class SubtitleTests(unittest.TestCase):
    def test_srt_normalizes_order_and_timestamps(self):
        result = to_srt([
            {"start": 2, "end": 1, "text": "later"},
            {"start": -1, "end": 0, "text": "first\r\nline"},
        ])
        self.assertIn("1\n00:00:00,000 --> 00:00:00,010\nfirst\nline", result)
        self.assertIn("2\n00:00:02,000 --> 00:00:02,010\nlater", result)

    def test_srt_handles_hour_rollover_and_empty_lines(self):
        result = to_srt([{"start": 3599.9996, "end": 3600.5, "text": "a\n\nb"}])
        self.assertIn("01:00:00,000 --> 01:00:00,500", result)
        self.assertIn("a\nb\n", result)
        self.assertEqual(to_srt([]), "")

    def test_ass_escapes_controls_and_preserves_linebreaks(self):
        result = to_ass([{"start": 0, "end": 1.234, "text": r"a\b {x}" + "\ny"}])
        self.assertIn("Dialogue: 0,0:00:00.00,0:00:01.23", result)
        self.assertIn(r"a\\b \{x\}\Ny", result)

    def test_ass_rounding_keeps_a_positive_duration(self):
        result = to_ass([{"start": 1.234, "end": 1.234, "text": "a"}])
        self.assertIn("0:00:01.23,0:00:01.24", result)

    def test_invalid_timestamp_rejected(self):
        for timestamp in (float("nan"), float("inf"), "bad"):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                to_srt([{"start": timestamp, "end": 1, "text": "bad"}])


if __name__ == "__main__":
    unittest.main()
