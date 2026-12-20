"""Audio decoding and offset-preserving segmentation for local STT."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class AudioChunk:
    """A contiguous audio slice and its source position in seconds."""

    start: float
    end: float
    samples: np.ndarray

    @property
    def duration(self) -> float:
        return self.end - self.start


def _ffmpeg_path() -> str:
    for candidate in (
        shutil.which("ffmpeg"),
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/usr/bin/ffmpeg",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("ffmpeg is required to decode audio")


def decode_audio(
    path: str | Path, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> np.ndarray:
    """Decode a local audio/video file to normalized mono float32 PCM."""
    media_path = Path(path).expanduser()
    if not media_path.is_file():
        raise FileNotFoundError(f"media file not found: {media_path}")
    if int(sample_rate) <= 0:
        raise ValueError("sample_rate must be positive")
    command = [
        _ffmpeg_path(),
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(media_path.resolve()),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(int(sample_rate)),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    try:
        result = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
        )
    except OSError as exc:
        raise RuntimeError(f"could not execute ffmpeg: {exc}") from exc
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg failed for {media_path}: {detail or 'unknown error'}"
        )
    if len(result.stdout) % 4:
        raise RuntimeError("ffmpeg returned an incomplete float32 sample")
    samples = np.frombuffer(result.stdout, dtype="<f4").astype(np.float32, copy=True)
    if samples.size:
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        np.clip(samples, -1.0, 1.0, out=samples)
    return samples


def _best_boundary(
    audio: np.ndarray, start: int, target: int, rate: int, limit: float
) -> int:
    # Search a bounded window near the end for a quiet phrase boundary.
    lookback = min(4.0, limit * 0.25)
    lower = max(start + 1, target - round(lookback * rate))
    step = max(1, round(0.02 * rate))
    window = max(1, round(0.04 * rate))
    candidates = list(range(lower, target + 1, step))
    if not candidates or candidates[-1] != target:
        candidates.append(target)
    energy = []
    for candidate in candidates:
        nearby = audio[
            max(start, candidate - window) : min(audio.size, candidate + window)
        ]
        energy.append(float(np.mean(np.square(nearby, dtype=np.float64))))
    # Ties favor the longest chunk: silent input should not generate extra work.
    return min(zip(energy, candidates), key=lambda item: (item[0], -item[1]))[1]


def split_audio(
    audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE, max_seconds: float = 30.0
) -> list[AudioChunk]:
    """Create bounded, contiguous chunks without dropping or duplicating samples."""
    rate = int(sample_rate)
    limit = float(max_seconds)
    if rate <= 0 or not math.isfinite(limit) or limit <= 0:
        raise ValueError("sample_rate and max_seconds must be positive finite values")
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError("audio must be mono (one-dimensional)")
    total = int(arr.size)
    max_samples = math.floor(rate * limit)
    if max_samples < 1:
        raise ValueError("max_seconds must allow at least one sample")
    chunks: list[AudioChunk] = []
    position = 0
    while total - position > max_samples:
        target = position + max_samples
        boundary = _best_boundary(arr, position, target, rate, limit)
        boundary = min(target, max(position + 1, boundary))
        chunks.append(
            AudioChunk(position / rate, boundary / rate, arr[position:boundary])
        )
        position = boundary
    if position < total:
        chunks.append(AudioChunk(position / rate, total / rate, arr[position:total]))
    return chunks
