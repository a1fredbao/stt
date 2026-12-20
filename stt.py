import argparse
import math
import sys
import time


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


def main(argv=None):
    parser = argparse.ArgumentParser(description="基于 MLX Audio 的语音转文字 (STT) 命令行工具")
    parser.add_argument(
        "audio_path",
        help="要转换的音频文件路径 (例如: audio.wav)"
    )
    parser.add_argument(
        "-l", "--lang",
        default="English",
        help="目标识别语言 (默认: English)"
    )
    parser.add_argument(
        "-b", "--batch-size",
        type=positive_int,
        default=4,
        help="同时解码的最大音频分段数，越大越占内存 (默认: 4)"
    )
    parser.add_argument(
        "--chunk-duration",
        type=positive_float,
        default=30.0,
        metavar="SECONDS",
        help="音频分段的目标秒数，在附近静音处切分 (默认: 30)"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="在标准错误输出加载和转录耗时"
    )

    args = parser.parse_args(argv)

    # 参数检查和 --help 不需要初始化 Metal 或加载模型。
    from mlx_audio.stt import load

    started = time.perf_counter()
    model = load("mlx-community/Qwen3-ASR-0.6B-8bit")
    loaded = time.perf_counter()
    # MLX 在 GPU 上批量解码，复用模型权重；无需复制模型到多个进程。
    result = model.generate(
        args.audio_path,
        language=args.lang,
        batch_size=args.batch_size,
        chunk_duration=args.chunk_duration,
    )
    finished = time.perf_counter()
    print(result.text)
    if args.stats:
        print(
            f"模型加载: {loaded - started:.2f}s | "
            f"转录: {finished - loaded:.2f}s | "
            f"批大小: {args.batch_size} | 分段: {args.chunk_duration:g}s",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
