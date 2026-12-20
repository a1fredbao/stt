# STT

Apple Silicon Mac 本地中英文语音转文字，接受音频或视频，可同时生成 SRT / ASS。默认使用 SenseVoiceSmall 的 Core ML / Apple Neural Engine 后端；保留 MLX SenseVoice 和 Qwen3-ASR，便于比较速度和识别结果。Python 负责解码、调度与输出，Swift 负责 Core ML 推理。

## 安装

需要 Apple Silicon、Xcode Command Line Tools、`ffmpeg` 和 `uv`；在本项目目录执行：

```sh
uv sync --python 3.14 --extra mlx --frozen
sh native/build.sh
.venv/bin/python scripts/download_models.py
./bin/stt "/absolute/path/录音.m4a" --lang zh --stats
```

`--extra mlx` 安装两个 MLX 备选后端。只使用 Core ML 时可省略该选项。下载脚本将模型保存在 `models/sensevoice-coreml`，重复执行会验证并跳过完整文件。网络需要 Hugging Face 镜像时：

```sh
HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/download_models.py
```

Core ML 转换来自 `FluidInference/sensevoice-small-coreml`，版本固定为 `74bdbe74b2258f25b5400db72f6cbfbef7c74ded`；文件大小及校验值见 [模型清单](native/model-manifest.json)。下载时验证大文件 SHA-256 和普通 Git 文件对象校验值。运行器与模型来源、授权说明见 [native/README.md](native/README.md)。首次 Core ML 加载可能触发约一分钟的系统编译；缓存建立后，本机后续进程加载约 0.2 秒。

项目使用 uv 管理的 Python 3.14，运行入口不需要 conda。模型、构建缓存及 PCM 临时文件分别保存在项目的 `models/`、`.build/`、`.work/`。

## 使用

```sh
# 纯文本；诊断与 --stats 写 stderr
./bin/stt "会议 video.mp4" --lang auto --stats

# stdout 为 JSON，同时保存 SRT；.ass 扩展名生成 ASS
./bin/stt "会议 video.mp4" --format json --subtitle-output "会议.srt"

# 主输出保存为文件；此时不再向 stdout 输出同一份结果
./bin/stt "会议 video.mp4" --format json --output "会议.json" --subtitle-output "会议.ass"

# 直接输出字幕，或指定备选引擎
./bin/stt "会议 video.mp4" --format srt --output "会议.srt"
./bin/stt "会议 video.mp4" --engine qwen --lang zh --batch-size 4
./bin/stt "meeting.wav" --engine sensevoice-mlx --lang en
```

| 选项 | 行为 |
| --- | --- |
| `--engine auto` | 默认；检测到本地运行器与 Core ML 模型时使用 `sensevoice`，否则使用 `qwen` |
| `--engine sensevoice / sensevoice-mlx / qwen` | 显式选择后端；显式选择失败会返回错误 |
| `--lang auto / zh / en` | 默认自动识别；兼容 `Chinese`、`English` |
| `--chunk-duration 30` | 连续切块并保留原始时间偏移，在上限附近寻找安静切点；SenseVoice 上限 30 秒 |
| `--batch-size 4` | Qwen 每批块数，默认 4；内存紧张时降低 |
| `--format text / json / srt / ass` | 主输出格式，默认 `text` |
| `--subtitle-output FILE.srt / FILE.ass` | 在主输出以外另存字幕 |

MLX SenseVoice 优先读取 `models/sensevoice-mlx`，否则按模型仓库 `mlx-community/SenseVoiceSmall` 加载。基准使用固定 revision `8ddd966bd96243cff196422f81f0c5d955814792`，下载权重已按清单校验；自动仓库加载本身不固定 revision。Qwen 使用 `mlx-community/Qwen3-ASR-0.6B-8bit`，优先复用本机已缓存快照；初次使用需要下载模型。

SenseVoice 的 JSON `timing_kind: "ctc"` 表示按 60 ms 帧步长推导的近似 CTC 时间，经断句合并为字幕；Qwen 的 `"chunk"` 只有整块时间。两者都不是强制对齐或精确逐字时间，Qwen 字幕常是一整块文字。切块可能改变上下文与识别结果，正式字幕仍需检查和校对。长音频逐批重置 Qwen token 预算，达到单批上限或未覆盖整批时返回错误。

## 程序接口

`bin/stt` 可从最小环境启动：自行恢复 `HOME`、设置 `PATH`，并使用项目的 `.venv/bin/python`。外部脚本应使用其绝对路径及参数数组，避免 shell 字符串拼接。

`--format json` 成功返回退出码 0 及单个对象：`{schema_version:1,ok:true,input,engine,language,text,segments,artifacts,timings,timing_kind}`。`segments` 项为 `{start,end,text}`，单位秒；`artifacts.subtitle` 是另存字幕的绝对路径。`timings` 包含解码、加载、识别与总耗时。失败返回非零退出码及 `{schema_version:1,ok:false,error:{code,message}}`。主输出和字幕采用同目录临时文件加原子替换，拒绝输入与输出使用相同路径。

批量任务可保持进程和模型常驻，避免重复启动、加载：

```sh
./bin/stt --serve
```

stdin 每行发送一个 JSON 请求；stdout 每行返回一个 JSON 结果并立即 flush，保留请求 `id`。请求失败会返回错误对象，然后继续下一行；stdin EOF 退出。模型按后端缓存，重复请求会复用：

```json
{"id":"video-1","input":"/absolute/video.mp4","engine":"auto","language":"zh","subtitle_output":"/absolute/video.srt","batch_size":4,"chunk_duration":30,"output":"/absolute/video.json"}
```

除 `input` 外各字段均可省略。`output` 保存 JSON，JSONL 响应仍会写 stdout。IINA 的示例插件、安装方式及协议细节见 [iina/README.md](iina/README.md)；尚未安装到用户目录或在 IINA GUI 中实机验收。示例会生成并加载当前媒体的字幕，切换视频后不会将旧任务字幕加载到新媒体。

## 本机验证

Apple M1 Pro、16 GiB，uv Python 3.14.6，108.13 秒英语和 54.19 秒普通话合成语音。每个引擎在独立进程中加载并常驻模型，排除第 0 次预热后取 3 次中位数。下表“推理”不含模型加载、ffmpeg 解码和 Python 启动；“总计”包含解码与调度，不包含进程启动。

| 引擎 | 英语推理 / 总计 | 中文推理 / 总计 | 英语 WER | 中文原始 CER |
| --- | ---: | ---: | ---: | ---: |
| Core ML SenseVoice | 0.453 / 0.518 s | 0.226 / 0.279 s | 0.64% | 4.58% |
| MLX SenseVoice | 0.521 / 0.589 s | 0.262 / 0.318 s | 0.32% | 4.58% |
| MLX Qwen | 2.642 / 2.714 s | 1.433 / 1.489 s | 0% | 0.42% |

在这两段录音上，Core ML 推理约为当前 Qwen 的 5.8 / 6.3 倍吞吐。中文原始 CER 将“30”和“三十”等 ITN 数字写法算作不同字符，因此不能直接把两者差额理解为听写准确率差额；各后端都出现过“字幕”识别为“字母”。这两个合成样本不能代表口音、噪声、多人对话或真实视频质量，也不能证明该后端在所有场景最快。

逐轮结果与全文见 [.benchmarks/backend-results.json](.benchmarks/backend-results.json)。开发前检查点 `479a8ba` 保留旧实现；旧 Python 3.12 环境的 Qwen 基准从单段 3.642 秒降至批量 2.480 秒，原始数据保留在 `.benchmarks/stt-benchmark-results.json`，不与本轮不同环境数据混作同一次实验。

复现测试和性能比较：

```sh
.venv/bin/python -m unittest discover -v
.venv/bin/python .benchmarks/backend-benchmark.py --engines sensevoice sensevoice-mlx qwen --repeat 3

# 已保留中文参考稿和样本；重新合成后再运行基准
say -v Tingting -r 190 -f .benchmarks/zh-reference.txt -o .benchmarks/zh-synth.aiff
ffmpeg -y -i .benchmarks/zh-synth.aiff -ar 16000 -ac 1 .benchmarks/zh-synth.wav
```

43 项回归检查通过，覆盖参数及 JSONL 协议、错误恢复、原子写入、长音频完整性、切块偏移、Qwen 自动语言批量输出与字幕格式；原生运行器另有真实模型验证。字幕时间仍是近似值，不能用“最后一个时间戳到达音频末尾”代替逐句准确率验证。

## Free-Threaded Python

本机 uv 安装的 free-threaded Python 为 `3.15.0b3`，`sys._is_gil_enabled()` 为 `False`，ABI 是 `cp315t`。本项目锁定的 MLX 0.32.2 没有对应 wheel；MLX 0.33.0 虽有该 wheel，整套依赖的 wheel-only 预检仍被 `hf-xet` 等原生依赖阻塞。关闭 GIL 不会自动并行顺序代码；本次可测收益来自原生推理后端、批处理及模型复用，未将 Python 3.15 free-threaded 作为运行依赖。
