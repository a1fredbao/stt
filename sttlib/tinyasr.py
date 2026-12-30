"""Adapter for tinyasr's pinned native file-transcription and language APIs."""

from __future__ import annotations

import ctypes as c
import json
import os
from pathlib import Path

from .media import DEFAULT_SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models/tinyasr"
MANIFEST = json.loads((ROOT / "native/tinyasr-manifest.json").read_text())
LIBRARY = ROOT / ".build/tinyasr" / MANIFEST["revision"] / "libtinyasr.dylib"
MODEL_FILES = {"en": "en-ru-uk.tzf", "zh": "zh.tzf"}
VAD_FILE = "silero_vad.onnx"
LID_FILE = "tinylid.bin"
INSTALL = ".venv/bin/python scripts/setup_tinyasr.py"


def tinyasr_status():
    """Report files present for each language, without loading the library."""

    def present(name):
        path = MODELS / name
        return (
            path.is_file() and path.stat().st_size == MANIFEST["models"][name]["size"]
        )

    if not LIBRARY.is_file() or not present(VAD_FILE):
        return []
    languages = [lang for lang, name in MODEL_FILES.items() if present(name)]
    return languages + (
        ["auto"] if len(languages) == len(MODEL_FILES) and present(LID_FILE) else []
    )


def _threads():
    value = os.environ.get("STT_TINYASR_THREADS", "4")
    try:
        threads = int(value)
    except ValueError:
        threads = 0
    if not 1 <= threads <= 32:
        raise ValueError("STT_TINYASR_THREADS must be an integer from 1 to 32")
    return threads


def _load_library():
    rebuild = f"{INSTALL} --rebuild"
    try:
        lib = c.CDLL(str(LIBRARY))
        lib.tinyasr_version.argtypes = ()
        lib.tinyasr_version.restype = c.c_uint32
        version = lib.tinyasr_version()
    except (OSError, AttributeError) as exc:
        raise RuntimeError(
            f"Could not load tinyasr native library. Run {rebuild}"
        ) from exc
    if version != MANIFEST["api_version"]:
        raise RuntimeError(f"Unexpected tinyasr API version. Run {rebuild}")
    ptr, string, size, u32 = c.c_void_p, c.c_char_p, c.c_size_t, c.c_uint32
    signatures = {
        "tinyasr_load_file": (ptr, string, string, ptr, size),
        "tinyasr_set_threads": (None, ptr, u32),
        "tinyasr_free": (None, ptr),
        "tinyasr_file_new": (ptr, ptr, string, u32, ptr, size),
        "tinyasr_file_push": (None, ptr, ptr, size),
        "tinyasr_file_finish": (None, ptr),
        "tinyasr_file_next": (string, ptr),
        "tinyasr_file_free": (None, ptr),
        "tinylid_load": (ptr, string, size),
        "tinylid_set_threads": (None, ptr, u32),
        "tinylid_set_vad": (c.c_int32, ptr, string, size),
        "tinylid_detect": (c.c_int32, ptr, ptr, size, string, ptr, size, ptr),
        "tinylid_free": (None, ptr),
    }
    for name, (result, *args) in signatures.items():
        function = getattr(lib, name)
        function.restype = result
        function.argtypes = args
    return lib


class TinyASRBackend:
    timing_kind = "word"

    def __init__(self):
        if not tinyasr_status():
            raise RuntimeError(f"tinyasr is not installed. Run {INSTALL}")
        self.lib = _load_library()
        self.threads = _threads()
        self.models = {}
        self.lid = None

    def prepare(self, language):
        if language in self.models or (language == "auto" and self.lid):
            return
        if language not in tinyasr_status():
            raise RuntimeError(
                f"tinyasr is not installed for --lang {language}. Run {INSTALL}"
            )
        if language == "auto":
            data = (MODELS / LID_FILE).read_bytes()
            self.lid = self.lib.tinylid_load(data, len(data))
            if not self.lid:
                raise RuntimeError(
                    "Could not load tinyasr language identification model"
                )
            vad = (MODELS / VAD_FILE).read_bytes()
            if self.lib.tinylid_set_vad(self.lid, vad, len(vad)) != 0:
                raise RuntimeError(
                    "Could not load Silero VAD for tinyasr language identification"
                )
            self.lib.tinylid_set_threads(self.lid, self.threads)
            return

        error = c.create_string_buffer(512)
        model = self.lib.tinyasr_load_file(
            os.fsencode(MODELS / MODEL_FILES[language]),
            os.fsencode(MODELS / VAD_FILE),
            error,
            len(error),
        )
        if not model:
            raise RuntimeError(
                f"Could not load tinyasr model: {os.fsdecode(error.value)}"
            )
        self.lib.tinyasr_set_threads(model, self.threads)
        self.models[language] = model

    def detect_language(self, audio):
        # Inspect consecutive windows if the recording starts with a long silence.
        window = 30 * DEFAULT_SAMPLE_RATE
        code = c.create_string_buffer(32)
        for start in range(0, len(audio), window):
            samples = audio[start : start + window]
            if not samples.any():
                continue
            result = self.lib.tinylid_detect(
                self.lid,
                samples.ctypes.data,
                len(samples),
                b"en,zh",
                code,
                len(code),
                None,
            )
            if result == 0:
                continue
            if result != 1 or code.value not in (b"en", b"zh"):
                raise RuntimeError("tinyasr language detection failed")
            return code.value.decode("ascii")
        return None

    def transcribe_audio(self, audio, language):
        error = c.create_string_buffer(512)
        job = self.lib.tinyasr_file_new(
            self.models[language], language.encode("ascii"), 0, error, len(error)
        )
        if not job:
            raise RuntimeError(
                f"Could not start tinyasr transcription: {os.fsdecode(error.value)}"
            )
        tokens = []
        duration = len(audio) / DEFAULT_SAMPLE_RATE

        def drain():
            while (line := self.lib.tinyasr_file_next(job)) is not None:
                for word in json.loads(line):
                    text = word["text"] if word.get("join") else " " + word["text"]
                    start = min(duration, max(0.0, word["start"]))
                    end = min(duration, max(start, word["end"]))
                    tokens.append({"text": text, "start": start, "end": end})

        try:
            # Feed the native file API incrementally so its acoustic context and
            # silence handling survive across blocks without a second full PCM copy.
            block = 5 * DEFAULT_SAMPLE_RATE
            for start in range(0, len(audio), block):
                samples = audio[start : start + block]
                self.lib.tinyasr_file_push(job, samples.ctypes.data, len(samples))
                drain()
            self.lib.tinyasr_file_finish(job)
            drain()
        finally:
            self.lib.tinyasr_file_free(job)

        return [
            {
                "text": "".join(token["text"] for token in tokens).strip(),
                "tokens": tokens,
                "language": language,
                "start": 0.0,
                "end": duration,
            }
        ]

    def close(self):
        for model in self.models.values():
            self.lib.tinyasr_free(model)
        self.models.clear()
        if self.lid:
            self.lib.tinylid_free(self.lid)
            self.lid = None
