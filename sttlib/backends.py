"""Inference adapters. Heavy imports stay inside the chosen MLX backend."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QWEN_MODEL = "mlx-community/Qwen3-ASR-0.6B-8bit"
SENSEVOICE_MODEL = "mlx-community/SenseVoiceSmall"


def installed_coreml():
    model_dir = ROOT / "models/sensevoice-coreml"
    if not (ROOT / ".build/sensevoice-coreml").is_file():
        return False
    manifest = json.loads((ROOT / "native/model-manifest.json").read_text())
    return all(
        (model_dir / item["path"]).is_file()
        and (model_dir / item["path"]).stat().st_size == item["size"]
        for item in manifest["files"]
    )


def resolve_engine(engine):
    return (
        ("sensevoice" if installed_coreml() else "qwen") if engine == "auto" else engine
    )


class CoreMLBackend:
    timing_kind = "ctc"

    def __init__(self):
        if not installed_coreml():
            raise RuntimeError(
                "SenseVoice is not installed. Run python3 scripts/download_models.py and sh native/build.sh"
            )
        self.process = subprocess.Popen(
            [
                str(ROOT / ".build/sensevoice-coreml"),
                "--serve",
                "--ready",
                "--model-dir",
                str(ROOT / "models/sensevoice-coreml"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            ready = self._read()
            if not ready.get("ready"):
                raise RuntimeError("Native worker did not become ready")
        except BaseException:
            self.close()
            raise

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(
                f"SenseVoice worker exited unexpectedly (status {self.process.poll()})"
            )
        try:
            result = json.loads(line)
        except ValueError as exc:
            raise RuntimeError("Invalid JSON from native worker") from exc
        if not result.get("ok"):
            raise RuntimeError(str(result.get("error", "Native inference failed")))
        return result

    def transcribe(self, chunks, language, batch_size, chunk_duration):
        work = ROOT / ".work"
        work.mkdir(exist_ok=True)
        output = []
        with tempfile.TemporaryDirectory(prefix="pcm-", dir=work) as directory:
            pcm = Path(directory) / "chunk.f32"
            for chunk in chunks:
                if not chunk.samples.any():
                    continue
                chunk.samples.astype("<f4", copy=False).tofile(pcm)
                request = {
                    "audio_path": str(pcm),
                    "language": language,
                    "use_itn": True,
                    "timestamps": True,
                }
                self.process.stdin.write(json.dumps(request) + "\n")
                self.process.stdin.flush()
                result = self._read()
                result.update(start=chunk.start, end=chunk.end)
                output.append(result)
        return output

    def close(self):
        process = getattr(self, "process", None)
        if process is None:
            return
        if process.stdin:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stdout:
            process.stdout.close()


def ctc_tokens(ids, piece, duration, stride=0.06):
    """Keep frame positions while collapsing CTC repeats and blank (id zero)."""
    tokens = []
    index = 0
    while index < len(ids):
        token_id = ids[index]
        stop = index + 1
        while stop < len(ids) and ids[stop] == token_id:
            stop += 1
        text = piece(token_id).replace("▁", " ") if token_id else ""
        if text and not re.fullmatch(r"<[^>]*>", text) and index * stride < duration:
            tokens.append(
                {
                    "text": text,
                    "start": index * stride,
                    "end": min(stop * stride, duration),
                }
            )
        index = stop
    return tokens


class MLXBackend:
    def __init__(self, engine):
        from huggingface_hub import try_to_load_from_cache
        from mlx_audio.stt import load

        self.engine = engine
        self.timing_kind = "ctc" if engine == "sensevoice-mlx" else "chunk"
        local_sensevoice = ROOT / "models/sensevoice-mlx"
        sensevoice = (
            str(local_sensevoice)
            if (local_sensevoice / "model.safetensors").is_file()
            else SENSEVOICE_MODEL
        )
        # Existing weights should remain usable offline and without the shell's
        # proxy configuration. A local snapshot also avoids an HTTP metadata trip.
        cached_config = (
            try_to_load_from_cache(QWEN_MODEL, "config.json")
            if engine == "qwen"
            else None
        )
        qwen = (
            str(Path(cached_config).parent)
            if isinstance(cached_config, str)
            else QWEN_MODEL
        )
        self.model = load(sensevoice if engine == "sensevoice-mlx" else qwen)

    def transcribe(self, chunks, language, batch_size, chunk_duration):
        if self.engine == "sensevoice-mlx":
            return self._sensevoice(chunks, language)
        import numpy as np

        output = []
        # Reset Qwen's global token budget for every bounded batch, including
        # hour-long media. Never silently stop when the budget is exhausted.
        for first in range(0, len(chunks), batch_size):
            group = chunks[first : first + batch_size]
            audio = np.concatenate([chunk.samples for chunk in group])
            if not audio.any():
                continue
            result = self.model.generate(
                audio,
                language={"auto": None, "zh": "Chinese", "en": "English"}[language],
                batch_size=batch_size,
                chunk_duration=chunk_duration,
                max_tokens=8192,
            )
            segments = result.segments or []
            if (getattr(result, "generation_tokens", 0) or 0) >= 8192:
                raise RuntimeError(
                    "Qwen token limit reached. Use a smaller --batch-size or --chunk-duration."
                )
            if not segments or float(segments[-1]["end"]) < len(audio) / 16000 - 0.1:
                raise RuntimeError("Qwen did not cover the complete audio batch")
            for segment in segments:
                text = segment["text"]
                detected = segment.get("language") or language
                # mlx-audio 0.5.3 strips the auto-language prefix only from
                # the first batched chunk. Every later chunk needs it too.
                match = re.match(
                    r"^\s*language\s+([^<]+)<asr_text>(.*)$", text, re.DOTALL
                )
                if match:
                    detected, text = match.group(1).strip(), match.group(2)
                detected = {"english": "en", "chinese": "zh"}.get(
                    str(detected).lower(), detected
                )
                output.append(
                    {
                        **segment,
                        "text": text.strip(),
                        "language": detected,
                        "start": group[0].start + segment["start"],
                        "end": group[0].start + segment["end"],
                    }
                )
        return output

    def _sensevoice(self, chunks, language):
        import mlx.core as mx

        output = []
        for chunk in chunks:
            if not chunk.samples.any():
                continue
            audio = mx.array(chunk.samples, dtype=mx.float32)
            if audio.size < 400:
                audio = mx.pad(audio, [(0, 400 - audio.size)])
            features = self.model._extract_features(audio)[None, :, :]
            logits = self.model(features, language=language, use_itn=True)[0]
            ids = mx.argmax(logits, axis=-1).tolist()
            if self.model._token_list is not None:
                piece = lambda token_id: self.model._token_list[token_id]
            else:
                piece = self.model._tokenizer.id_to_piece
            tokens = ctc_tokens(ids[4:], piece, chunk.duration)
            detected = {
                24884: "zh",
                24885: "en",
                24888: "yue",
                24892: "ja",
                24896: "ko",
            }.get(ids[0], language)
            output.append(
                {
                    "text": "".join(token["text"] for token in tokens).strip(),
                    "tokens": tokens,
                    "language": detected,
                    "start": chunk.start,
                    "end": chunk.end,
                }
            )
        return output

    def close(self):
        pass


def load_backend(engine):
    return CoreMLBackend() if engine == "sensevoice" else MLXBackend(engine)
