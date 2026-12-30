#!/usr/bin/env python3
"""Local stdio MCP interface for the existing STT pipeline."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from importlib.metadata import version
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import shutil
import threading
from typing import Any, Literal, Protocol
from uuid import uuid4

import anyio
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, field_validator

from stt import atomic_write, error_result, new_session
from sttlib.backends import ROOT, installed_coreml
from sttlib.subtitles import to_ass, to_srt
from sttlib.tinyasr import INSTALL as TINYASR_INSTALL, tinyasr_status

Engine = Literal["auto", "sensevoice", "sensevoice-mlx", "qwen", "tinyasr"]
TimingKind = Literal["ctc", "chunk", "word"]
OutputFormat = Literal["text", "json", "srt", "ass"]
MAX_TRANSCRIPTS = 8
TIMING_NOTE = (
    "SenseVoice ctc timestamps are approximate CTC timings; Qwen chunk "
    "timestamps cover whole chunks. tinyasr estimates word times in English "
    "and character times in Chinese. All timings are approximate."
)


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def absolute_path(value: str) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("Use an absolute local file path, e.g. /absolute/path/meeting.mp4. URLs are not supported.")
    return str(path.resolve())


class PageInput(InputModel):
    offset: int = Field(default=0, ge=0, strict=True, description="Zero-based segment offset; use next_offset to read the next page.")
    limit: int = Field(default=50, ge=1, le=200, strict=True, description="Maximum segments returned, from 1 to 200.")
    max_text_chars: int = Field(default=20_000, ge=100, le=100_000, strict=True, description="Maximum characters of full transcript text in this response. Export for unabridged text.")


class TranscribeInput(PageInput):
    input_path: str = Field(min_length=1, max_length=4096, description="Absolute path to an existing local audio/video file, e.g. /absolute/path/会议.m4a. No URLs.")
    engine: Engine = Field(default="auto", description="auto prefers installed Core ML SenseVoice, otherwise Qwen; MLX engines may download model weights on first use.")
    language: Literal["auto", "zh", "en"] = Field(default="auto", description="Recognition language: auto detection, Mandarin Chinese (zh), or English (en). tinyasr uses one language for the whole recording.")
    batch_size: int = Field(default=4, ge=1, le=32, strict=True, description="Qwen chunks per batch, 1–32. Lower this if memory is limited.")
    chunk_duration: float = Field(default=30.0, gt=0, le=600, strict=True, allow_inf_nan=False, description="Maximum chunk seconds. SenseVoice requires <=30. tinyasr manages its own chunks. Default 30.")

    _input_absolute = field_validator("input_path")(absolute_path)


class TranscriptInput(PageInput):
    transcript_id: str = Field(min_length=1, max_length=64, description="ID returned by stt_transcribe in this server process. The 8 most recently used results are retained.")


class ExportInput(InputModel):
    transcript_id: str = Field(min_length=1, max_length=64, description="ID returned by stt_transcribe in this server process.")
    output_path: str = Field(min_length=1, max_length=4096, description="Absolute destination path, e.g. /absolute/path/会议.srt. Parent directories are created.")
    format: OutputFormat = Field(default="srt", description="Export plain text, full STT JSON, SRT or ASS. For subtitles the extension must match the format.")
    overwrite: bool = Field(default=False, strict=True, description="Replace an existing destination only when explicitly true. The source media is always protected.")

    _output_absolute = field_validator("output_path")(absolute_path)


class Segment(BaseModel):
    start: float
    end: float
    text: str


class Timings(BaseModel):
    decode_seconds: float
    load_seconds: float
    transcribe_seconds: float
    total_seconds: float


class TranscriptResult(BaseModel):
    schema_version: Literal[1] = 1
    ok: Literal[True] = True
    transcript_id: str
    input: str
    engine: str
    language: str | list[str]
    duration: float
    text: str
    text_truncated: bool
    segments: list[Segment]
    total_segments: int
    offset: int
    has_more: bool
    next_offset: int | None
    timing_kind: TimingKind
    timing_note: str = TIMING_NOTE
    timings: Timings


class EngineStatus(BaseModel):
    engine: str
    dependencies_installed: bool
    timing_kind: TimingKind
    note: str


class StatusResult(BaseModel):
    server: str = "stt_mcp"
    project_dir: str
    platform: str
    architecture: str
    python_version: str
    mcp_version: str
    ffmpeg_path: str | None
    default_engine: str
    engines: list[EngineStatus]
    loaded_engines: list[str]
    cached_transcripts: int
    max_cached_transcripts: int = MAX_TRANSCRIPTS
    timing_note: str = TIMING_NOTE


class ExportResult(BaseModel):
    transcript_id: str
    output_path: str
    format: OutputFormat
    bytes_written: int


class SessionProtocol(Protocol):
    def transcribe(self, path: Path, **kwargs: Any) -> dict[str, Any]: ...
    def close(self) -> None: ...


def tool_error(exc: Exception, *, exporting: bool = False) -> ToolError:
    error = error_result(exc)["error"]
    if isinstance(exc, FileExistsError):
        error = {"code": "output_exists", "message": "The destination already exists."}
        hint = "Choose another output_path, or explicitly set overwrite=true."
    elif isinstance(exc, PermissionError):
        error["code"] = "permission_denied"
        hint = "Check file permissions and choose a readable input or writable output directory."
    elif isinstance(exc, FileNotFoundError):
        hint = ("Check output_path and access to its parent directory." if exporting else
                "Check the absolute input_path and ffmpeg installation with stt_get_status.")
    elif isinstance(exc, ImportError):
        error["code"] = "dependency_missing"
        hint = "Install optional engines with uv sync --extra mcp --extra mlx --frozen."
    elif exporting:
        hint = "Check output_path, access to its parent directory, and the selected format."
    else:
        hint = "Check stt_get_status; use chunk_duration<=30 for SenseVoice, or lower batch_size for Qwen memory errors."
    return ToolError(f"{error['code']}: {error['message']} {hint}")


class Runtime:
    """Serialize native workers and retain bounded, full transcription results."""

    def __init__(self, session_factory: Callable[[], SessionProtocol]) -> None:
        self.session_factory = session_factory
        self.session: SessionProtocol | None = None
        self.lock = threading.RLock()
        self.transcripts: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def close(self) -> None:
        with self.lock:
            if self.session is not None:
                self.session.close()
                self.session = None
            self.transcripts.clear()

    def _get(self, transcript_id: str) -> dict[str, Any]:
        try:
            result = self.transcripts[transcript_id]
        except KeyError:
            raise ToolError(
                "Unknown or expired transcript_id. IDs belong to this server process; "
                "only the 8 most recently used results are kept. Run stt_transcribe again."
            ) from None
        self.transcripts.move_to_end(transcript_id)
        return result

    @staticmethod
    def _page(transcript_id: str, result: dict[str, Any], page: PageInput) -> TranscriptResult:
        total = len(result["segments"])
        end = min(page.offset + page.limit, total)
        return TranscriptResult(
            transcript_id=transcript_id, input=result["input"], engine=result["engine"],
            language=result["language"], duration=result["duration"],
            text=result["text"][:page.max_text_chars],
            text_truncated=len(result["text"]) > page.max_text_chars,
            segments=result["segments"][page.offset:end], total_segments=total,
            offset=page.offset, has_more=end < total, next_offset=end if end < total else None,
            timing_kind=result["timing_kind"], timings=result["timings"],
        )

    def transcribe(self, params: TranscribeInput) -> TranscriptResult:
        with self.lock:
            try:
                source = Path(params.input_path)
                if not source.is_file():
                    raise FileNotFoundError(f"Local audio/video file not found: {source}")
                if self.session is None:
                    self.session = self.session_factory()
                result = self.session.transcribe(
                    source, engine=params.engine, language=params.language,
                    batch_size=params.batch_size, chunk_duration=params.chunk_duration,
                )
                transcript_id = "stt-" + uuid4().hex
                # Validate before retaining a result or publishing its identifier.
                response = self._page(transcript_id, result, params)
                self.transcripts[transcript_id] = result
                if len(self.transcripts) > MAX_TRANSCRIPTS:
                    self.transcripts.popitem(last=False)
                return response
            except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
                raise tool_error(exc) from exc

    def get_transcript(self, params: TranscriptInput) -> TranscriptResult:
        with self.lock:
            return self._page(params.transcript_id, self._get(params.transcript_id), params)

    def export(self, params: ExportInput) -> ExportResult:
        with self.lock:
            result = self._get(params.transcript_id)
            try:
                target, source = Path(params.output_path), Path(result["input"])
                if target == source or (target.exists() and source.exists() and target.samefile(source)):
                    raise ToolError("output_path must differ from the source media, including symlinks and hard links. Choose another destination.")
                if params.format in ("srt", "ass") and target.suffix.lower() != "." + params.format:
                    raise ToolError(f"Use an output_path ending in .{params.format} for format={params.format}.")
                if params.format == "json":
                    content = json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
                elif params.format in ("srt", "ass"):
                    content = (to_srt if params.format == "srt" else to_ass)(result["segments"])
                else:
                    content = result["text"] + "\n"
                atomic_write(target, content, overwrite=params.overwrite)
                return ExportResult(transcript_id=params.transcript_id, output_path=str(target),
                                    format=params.format, bytes_written=len(content.encode("utf-8")))
            except (ValueError, TypeError, OSError) as exc:
                raise tool_error(exc, exporting=True) from exc

    def status(self) -> StatusResult:
        with self.lock:
            coreml = installed_coreml()
            mlx = bool(find_spec("mlx") and find_spec("mlx_audio"))
            tinyasr_languages = tinyasr_status()
            ffmpeg = shutil.which("ffmpeg") or next((path for path in (
                "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg",
            ) if Path(path).is_file()), None)
            return StatusResult(
                project_dir=str(ROOT), platform=platform.system(), architecture=platform.machine(),
                python_version=platform.python_version(), mcp_version=version("mcp"),
                ffmpeg_path=ffmpeg, default_engine="sensevoice" if coreml else "qwen",
                engines=[
                    EngineStatus(engine="sensevoice", dependencies_installed=coreml, timing_kind="ctc",
                                 note="Core ML model and native runner present." if coreml else
                                 "Install with sh native/build.sh and .venv/bin/python scripts/download_models.py."),
                    EngineStatus(engine="sensevoice-mlx", dependencies_installed=mlx, timing_kind="ctc",
                                 note="Requires Apple Silicon and the mlx extra; first use may download SenseVoiceSmall."),
                    EngineStatus(engine="qwen", dependencies_installed=mlx, timing_kind="chunk",
                                 note="Requires Apple Silicon and the mlx extra; first use may download Qwen3-ASR-0.6B-8bit."),
                    EngineStatus(engine="tinyasr", dependencies_installed=bool(tinyasr_languages), timing_kind="word",
                                 note=f"Installed language modes: {', '.join(tinyasr_languages)}." if tinyasr_languages else
                                 f"Install with {TINYASR_INSTALL}."),
                ],
                loaded_engines=list(getattr(self.session, "backends", {})),
                cached_transcripts=len(self.transcripts),
            )


def create_server(session_factory: Callable[[], SessionProtocol] = new_session) -> MCPServer:
    runtime = Runtime(session_factory)

    @asynccontextmanager
    async def lifespan(server: MCPServer) -> AsyncIterator[Runtime]:
        try:
            yield runtime
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(runtime.close)

    server = MCPServer(
        "stt_mcp", version="0.1.0", lifespan=lifespan, log_level="WARNING",
        instructions=(
            "Transcribe user-provided local audio/video files on this Mac. Use stt_get_status "
            "to diagnose setup, then stt_transcribe. Follow next_offset with stt_get_transcript "
            "to retrieve all segments without repeating inference. stt_export_transcript saves "
            "the full cached result as text/JSON/SRT/ASS. Only 8 results are retained in memory; "
            "IDs expire on eviction or server restart. Core ML runs locally; MLX engines may "
            "download weights on first use. " + TIMING_NOTE
        ),
    )

    @server.tool(name="stt_get_status", title="Check local STT setup", annotations=ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False,
    ))
    def stt_get_status() -> StatusResult:
        """Inspect local dependencies, default/loaded engines and cache size without loading models or downloading files."""
        return runtime.status()

    @server.tool(name="stt_transcribe", title="Transcribe local audio or video", annotations=ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=False, open_world_hint=True,
    ))
    def stt_transcribe(params: TranscribeInput) -> TranscriptResult:
        """Recognize a local audio/video file in Chinese or English. Returns text preview, paginated segments, timings and transcript_id. Does not write output files; model/PCM caches may be created and MLX engines may download weights. Models are reused; inference is serialized. Export the cached result to save the complete transcript or subtitles."""
        return runtime.transcribe(params)

    @server.tool(name="stt_get_transcript", title="Read cached transcript segments", annotations=ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False,
    ))
    def stt_get_transcript(params: TranscriptInput) -> TranscriptResult:
        """Read a page of an existing transcript using its transcript_id and next_offset. Returns preview text and segment pagination without rerunning recognition. Export for unabridged text when text_truncated is true. IDs are process-local and the 8 most recently used results are retained."""
        return runtime.get_transcript(params)

    @server.tool(name="stt_export_transcript", title="Save transcript or subtitles", annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False,
    ))
    def stt_export_transcript(params: ExportInput) -> ExportResult:
        """Export a cached transcript as full text/JSON/SRT/ASS without rerunning recognition. Uses all segments, regardless of pagination/preview limits. Atomically creates the destination and parent directories. Existing files require overwrite=true; the source media is always protected. Returns absolute output_path, format and bytes_written."""
        return runtime.export(params)

    return server


mcp = create_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local STT MCP server (stdio); configure bin/stt-mcp as the client's command.")
    parser.parse_args()
    mcp.run()


if __name__ == "__main__":
    main()
