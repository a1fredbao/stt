"""SRT and ASS formatting for timestamped STT segments."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping


def _segments(
    segments: Iterable[Mapping[str, object]],
) -> list[tuple[float, float, str]]:
    normalized = []
    for index, segment in enumerate(segments):
        try:
            start = float(segment["start"])
            end = float(segment["end"])
            text = str(segment.get("text", ""))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "each subtitle segment needs numeric start/end and text"
            ) from exc
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("subtitle timestamps must be finite")
        start = max(0.0, start)
        end = max(start + 0.01, end)
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        normalized.append((start, end, text, index))
    normalized.sort(key=lambda item: (item[0], item[3]))
    return [(start, end, text) for start, end, text, _ in normalized]


def _srt_time(seconds: float) -> str:
    millis = max(0, round(seconds * 1000.0))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _ass_time(centis: int) -> str:
    hours, rem = divmod(centis, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, centis = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def to_srt(segments: Iterable[Mapping[str, object]]) -> str:
    """Render segments with stable chronological numbering."""
    blocks = []
    for number, (start, end, text) in enumerate(_segments(segments), 1):
        # Empty lines terminate SRT blocks, so collapse them within a cue.
        text = "\n".join(line for line in text.splitlines() if line.strip())
        blocks.append(f"{number}\n{_srt_time(start)} --> {_srt_time(end)}\n{text}\n")
    return "\n".join(blocks) + ("\n" if blocks else "")


def _ass_text(text: str) -> str:
    # Escape ASS control syntax before inserting the format's newline marker.
    text = text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
    return text.replace("\n", "\\N")


def to_ass(segments: Iterable[Mapping[str, object]]) -> str:
    """Render a portable ASS subtitle script."""
    header = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\nPlayResX: 1920\nPlayResY: 1080\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,0,2,60,60,40,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = []
    for start, end, text in _segments(segments):
        start_cs = max(0, round(start * 100.0))
        end_cs = max(start_cs + 1, round(end * 100.0))
        lines.append(
            f"Dialogue: 0,{_ass_time(start_cs)},{_ass_time(end_cs)},Default,,0,0,0,,{_ass_text(text)}"
        )
    return header + ("\n".join(lines) + "\n" if lines else "")
