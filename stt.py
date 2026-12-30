#!/usr/bin/env python3
"""Local Apple Silicon speech recognition, with a stable JSON interface."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ENGINES = ("auto", "sensevoice", "sensevoice-mlx", "qwen", "tinyasr")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("必须是有限的正数")
    return number


def language(value):
    aliases = {"auto": "auto", "zh": "zh", "chinese": "zh", "中文": "zh",
               "en": "en", "english": "en", "英文": "en"}
    try:
        return aliases[value.lower()]
    except (KeyError, AttributeError):
        raise argparse.ArgumentTypeError("语言请选择 auto、zh 或 en") from None


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def make_parser():
    parser = Parser(description="Mac 本地中英文语音转文字和字幕（音视频均可）")
    parser.add_argument("audio_path", nargs="?", help="本地音频或视频文件")
    parser.add_argument("--engine", choices=ENGINES, default="auto", help="auto 优先已安装的 Core ML SenseVoice，否则 Qwen")
    parser.add_argument("-l", "--lang", type=language, default="auto", help="auto / zh / en（兼容 Chinese / English）")
    parser.add_argument("-b", "--batch-size", type=positive_int, default=4, help="Qwen 批大小（默认 4）")
    parser.add_argument("--chunk-duration", type=positive_float, default=30.0, help="每块最大秒数；SenseVoice 上限 30（默认 30）；tinyasr 自行分段")
    parser.add_argument("--format", choices=("text", "json", "srt", "ass"), default="text")
    parser.add_argument("-o", "--output", help="将所选格式写入文件，省略则输出到 stdout")
    parser.add_argument("--subtitle-output", help="另存 .srt 或 .ass 字幕")
    parser.add_argument("--stats", action="store_true", help="在 stderr 显示加载和识别耗时")
    parser.add_argument("--serve", action="store_true", help="stdin/stdout JSONL 接口，复用已加载模型；每行一个请求")
    return parser


def new_session():
    from sttlib.pipeline import Session
    return Session()


def atomic_write(path, content, *, overwrite=True):
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".stt-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        if overwrite:
            os.replace(temporary, path)
        else:
            # A hard link publishes the complete file without replacing a
            # destination created between the existence check and this write.
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def request_options(data):
    if not isinstance(data, dict):
        raise ValueError("请求必须是 JSON 对象")
    source = data.get("input")
    if not isinstance(source, str) or not source:
        raise ValueError("input 必须是本地文件路径")
    engine = data.get("engine", "auto")
    if engine not in ENGINES:
        raise ValueError("未知 engine")
    batch = data.get("batch_size", 4)
    if isinstance(batch, bool) or not isinstance(batch, int):
        raise ValueError("batch_size 必须是正整数")
    duration = data.get("chunk_duration", 30.0)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("chunk_duration 必须是有限的正数")
    for key in ("output", "subtitle_output"):
        if data.get(key) is not None and (not isinstance(data[key], str) or not data[key]):
            raise ValueError(f"{key} 必须是文件路径")
    return argparse.Namespace(audio_path=source, engine=engine, lang=language(data.get("language", "auto")),
                              batch_size=positive_int(batch), chunk_duration=positive_float(duration),
                              format="json", output=data.get("output"), subtitle_output=data.get("subtitle_output"), stats=False)


def process(options, session):
    from sttlib.subtitles import to_srt, to_ass
    source = Path(options.audio_path).expanduser().resolve()
    targets = [Path(path).expanduser().resolve() for path in (options.output, options.subtitle_output) if path]
    if source in targets or len(set(targets)) != len(targets):
        raise ValueError("输入、主输出、字幕输出必须使用不同文件路径")
    if options.subtitle_output and Path(options.subtitle_output).suffix.lower() not in (".srt", ".ass"):
        raise ValueError("--subtitle-output 后缀必须是 .srt 或 .ass")
    result = session.transcribe(source, engine=options.engine, language=options.lang,
                                batch_size=options.batch_size, chunk_duration=options.chunk_duration)
    if options.subtitle_output:
        subtitle = Path(options.subtitle_output).expanduser().resolve()
        render = to_ass if subtitle.suffix.lower() == ".ass" else to_srt
        atomic_write(subtitle, render(result["segments"]))
        result["artifacts"]["subtitle"] = str(subtitle)
    if options.format == "json":
        content = json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
    elif options.format in ("srt", "ass"):
        content = (to_srt if options.format == "srt" else to_ass)(result["segments"])
    else:
        content = result["text"] + "\n"
    if options.output:
        atomic_write(options.output, content)
    if options.stats:
        timing = result["timings"]
        print(f"后端: {result['engine']} | 加载: {timing['load_seconds']:.2f}s | "
              f"识别: {timing['transcribe_seconds']:.2f}s | 总计: {timing['total_seconds']:.2f}s", file=sys.stderr)
    return result, content


def error_result(exc):
    code = "invalid_input" if isinstance(exc, (ValueError, TypeError, argparse.ArgumentTypeError)) else (
        "file_not_found" if isinstance(exc, FileNotFoundError) else "transcription_failed")
    return {"schema_version": 1, "ok": False, "error": {"code": code, "message": str(exc)}}


def serve(session):
    def reject_constant(value):
        raise ValueError(f"JSON 不接受 {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("JSON 数值超出有限浮点数范围")
        return number

    for line in sys.stdin:
        request_id = None
        try:
            data = json.loads(line, parse_constant=reject_constant, parse_float=finite_float)
            if isinstance(data, dict):
                request_id = data.get("id")
            result, _ = process(request_options(data), session)
        except Exception as exc:
            result = error_result(exc)
        if request_id is not None:
            result["id"] = request_id
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    json_mode = "--serve" in argv or "--format=json" in argv or any(
        argv[i:i + 2] == ["--format", "json"] for i in range(len(argv)))
    session = None
    try:
        options = make_parser().parse_args(argv)
        if options.serve:
            if options.audio_path or options.output or options.subtitle_output:
                raise ValueError("--serve 的路径及输出选项请放在每行 JSON 请求内")
            session = new_session()
            return serve(session)
        if not options.audio_path:
            raise ValueError("请提供本地音频/视频路径，或使用 --serve")
        session = new_session()
        _, content = process(options, session)
        if not options.output:
            sys.stdout.write(content)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        result = error_result(exc)
        if json_mode:
            print(json.dumps(result, ensure_ascii=False))
        else:
            print(f"stt: {result['error']['message']}", file=sys.stderr)
        return 2 if result["error"]["code"] == "invalid_input" else 1
    finally:
        if session is not None:
            session.close()


if __name__ == "__main__":
    raise SystemExit(main())
