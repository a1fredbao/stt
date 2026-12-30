"""Decode once, reuse the selected model, and retain source time offsets."""
from __future__ import annotations

import contextlib
import re
import sys
import time
from pathlib import Path

from .backends import load_backend, resolve_engine
from .media import decode_audio, split_audio
from .tinyasr import TinyASRBackend


def token_segments(tokens, offset=0.0):
    """Group time-stamped recognizer output into readable subtitle cues."""
    output, pending = [], []

    def flush():
        if pending:
            text = "".join(token["text"] for token in pending).strip()
            if text:
                output.append({"start": offset + pending[0]["start"],
                               "end": offset + pending[-1]["end"], "text": text})
            pending.clear()

    for token in tokens:
        if pending and (token["start"] - pending[-1]["end"] > 0.8
                        or token["end"] - pending[0]["start"] > 7
                        or sum(len(item["text"]) for item in pending) + len(token["text"]) > 70):
            flush()
        pending.append(token)
        if re.search(r"[。！？!?]$|[.]$", token["text"]):
            flush()
    flush()
    return output


def join_text(parts):
    result = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # Chinese chunks concatenate naturally; English needs a word separator.
        separator = " " if result and re.match(r"[A-Za-z0-9]", part) and re.search(r"[A-Za-z0-9.,!?]$", result) else ""
        result += separator + part
    return result


class Session:
    def __init__(self):
        self.backends = {}

    def _run_tinyasr(self, audio, language):
        started = time.perf_counter()
        backend = self.backends.get("tinyasr")
        if backend is None:
            backend = self.backends["tinyasr"] = TinyASRBackend()
        try:
            backend.prepare(language)
            load_seconds = time.perf_counter() - started
            detection_seconds = 0.0
            if language == "auto":
                started = time.perf_counter()
                language = backend.detect_language(audio)
                detection_seconds = time.perf_counter() - started
                if language is None:
                    return [], load_seconds, detection_seconds
                before_load = time.perf_counter()
                backend.prepare(language)
                load_seconds += time.perf_counter() - before_load
            started = time.perf_counter()
            results = backend.transcribe_audio(audio, language)
            return results, load_seconds, detection_seconds + (time.perf_counter() - started)
        except Exception:
            backend.close()
            del self.backends["tinyasr"]
            raise

    def transcribe(self, path, engine="auto", language="auto", batch_size=4, chunk_duration=30.0):
        started = time.perf_counter()
        path = Path(path).expanduser().resolve()
        engine = resolve_engine(engine)
        if engine.startswith("sensevoice") and chunk_duration > 30:
            raise ValueError("SenseVoice requires --chunk-duration <= 30 seconds")
        audio = decode_audio(path)
        decoded = time.perf_counter()
        load_seconds = 0.0
        results = []
        if engine == "tinyasr":
            timing_kind = TinyASRBackend.timing_kind
            transcribe_seconds = 0.0
            if audio.any():
                results, load_seconds, transcribe_seconds = self._run_tinyasr(audio, language)
        elif audio.any():
            chunks = split_audio(audio, max_seconds=chunk_duration)
            # Third-party loading/progress messages must not contaminate JSON/stdout.
            with contextlib.redirect_stdout(sys.stderr):
                if engine not in self.backends:
                    before_load = time.perf_counter()
                    self.backends[engine] = load_backend(engine)
                    load_seconds = time.perf_counter() - before_load
                before_inference = time.perf_counter()
                backend = self.backends[engine]
                try:
                    results = backend.transcribe(chunks, language, batch_size, chunk_duration)
                except Exception:
                    backend.close()
                    del self.backends[engine]
                    raise
                timing_kind = backend.timing_kind
                transcribe_seconds = time.perf_counter() - before_inference
        else:
            transcribe_seconds = 0.0
            timing_kind = "ctc" if engine.startswith("sensevoice") else "chunk"
        # Very short silence can decode to punctuation alone. It would otherwise
        # appear as a flashing subtitle.
        results = [result for result in results if any(c.isalnum() for c in result.get("text", ""))]
        segments = []
        for result in results:
            if result.get("tokens"):
                segments.extend(token_segments(result["tokens"], result["start"]))
            elif result.get("text", "").strip():
                segments.append({key: result[key] for key in ("start", "end", "text")})
        languages = list(dict.fromkeys(result.get("language", language) for result in results))
        finished = time.perf_counter()
        return {"schema_version": 1, "ok": True, "input": str(path), "engine": engine,
                "language": languages[0] if len(languages) == 1 else (languages or language),
                "duration": len(audio) / 16000, "text": join_text(result["text"] for result in results),
                "segments": segments, "timing_kind": timing_kind, "artifacts": {},
                "timings": {"decode_seconds": decoded - started, "load_seconds": load_seconds,
                            "transcribe_seconds": transcribe_seconds, "total_seconds": finished - started}}

    def close(self):
        for backend in self.backends.values():
            backend.close()
        self.backends.clear()
