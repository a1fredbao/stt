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

### TinyASR（可选）

TinyASR 使用本机 CPU，支持英文和普通话。需要 Apple Silicon、Xcode Command Line Tools、Rust 及 Cargo，本机已用 Rust 1.100.1 验证。仅使用 TinyASR 时，安装基础 Python 环境和此后端即可：

```sh
uv sync --python 3.14 --frozen
.venv/bin/python scripts/setup_tinyasr.py
./bin/stt "会议.mp4" --engine tinyasr --lang auto --subtitle-output "会议.srt"
```

安装器从 GitHub 获取固定版本，验证源码和权重的 SHA-256，在项目内构建原生库。版本与校验值见 [TinyASR 清单](native/tinyasr-manifest.json)。库和模型采用上游 Apache-2.0 许可，许可副本随原生库安装在 `.build/tinyasr/<revision>/LICENSE`。中英文、语种识别器和语音活动检测权重合计约 90 MiB（解压后）。只需一种语言时，安装器可加 `--languages en` 或 `--languages zh`，识别时显式指定对应的 `--lang`。已有库需要重建时加 `--rebuild`。已安装 MCP 或 MLX 时，继续使用相应的 `uv sync --extra` 选项以保留那套依赖。

`--lang auto` 从录音中的语音判定英文或中文，然后整条录音使用选中的模型。TinyASR 自行检测语音和分段，忽略 `--chunk-duration` 与 `--batch-size`。默认使用 4 个 CPU 线程，可用 `STT_TINYASR_THREADS` 调整。JSON 中 `timing_kind: "word"` 表示字幕基于模型估算的英文单词或中文字符时间。项目的默认引擎仍是已安装的 Core ML SenseVoice，否则为 Qwen。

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

| 选项                                          | 行为                                                                      |
| --------------------------------------------- | ------------------------------------------------------------------------- |
| `--engine auto`                               | 默认；检测到本地运行器与 Core ML 模型时使用 `sensevoice`，否则使用 `qwen` |
| `--engine sensevoice / sensevoice-mlx / qwen / tinyasr` | 显式选择后端；显式选择失败会返回错误                              |
| `--lang auto / zh / en`                       | 默认自动识别；兼容 `Chinese`、`English`                                   |
| `--chunk-duration 30`                         | 连续切块并保留原始时间偏移，在上限附近寻找安静切点；SenseVoice 上限 30 秒 |
| `--batch-size 4`                              | Qwen 每批块数，默认 4；内存紧张时降低                                     |
| `--format text / json / srt / ass`            | 主输出格式，默认 `text`                                                   |
| `--subtitle-output FILE.srt / FILE.ass`       | 在主输出以外另存字幕                                                      |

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

## MCP

MCP 服务使用官方 Python SDK `mcp==2.4.1`，通过 stdio 供本机客户端调用。先安装可选依赖：

```sh
uv sync --extra mcp --extra mlx --frozen
```

只使用 Core ML 时省略 `--extra mlx`；原生运行器与 Core ML 模型的准备方式见前面的“安装”。`bin/stt-mcp` 使用项目的 `.venv/bin/python`，并设置桌面客户端所需的 `PATH`，可以从其他工作目录启动。

将以下配置合并到客户端的 MCP JSON 中；仓库同时提供模板 [mcp.json](mcp.json)。请把占位路径 `/absolute/path/to/stt` 替换为仓库的实际绝对路径，不要在公开配置中写入个人主目录。

```json
{
  "mcpServers": {
    "stt": {
      "command": "/absolute/path/to/stt/bin/stt-mcp",
      "args": []
    }
  }
}
```

Codex 使用 TOML，可在其配置中添加：

```toml
[mcp_servers.stt]
command = "/absolute/path/to/stt/bin/stt-mcp"
args = []
```

服务提供四个工具。所有文件路径都使用本机绝对路径，不接受音视频 URL；带参数的工具都将字段放在 `params` 对象中。

| 工具                    | 用途                                                                            |
| ----------------------- | ------------------------------------------------------------------------------- |
| `stt_get_status`        | 无参数；检查 ffmpeg、后端依赖、默认与已加载引擎、缓存数量，不加载模型或下载文件 |
| `stt_transcribe`        | 识别音视频，返回 `transcript_id`、全文预览、首批分段和耗时；不写转录输出文件    |
| `stt_get_transcript`    | 用 `transcript_id` 和分页参数读取已缓存的分段，不重复识别                       |
| `stt_export_transcript` | 将完整缓存结果保存为 TXT、JSON、SRT 或 ASS，不受预览和分页限制                  |

可先调用 `stt_get_status`，参数为 `{}`，再按以下三步完成转录、分页与导出。下列 JSON 是传给工具的 arguments。

1. 调用 `stt_transcribe`：

   ```json
   {
     "params": {
       "input_path": "/absolute/path/会议.mp4",
       "engine": "auto",
       "language": "zh",
       "limit": 50
     }
   }
   ```

   `engine` 可选 `auto`、`sensevoice`、`sensevoice-mlx`、`qwen`、`tinyasr`，`language` 可选 `auto`、`zh`、`en`。默认 `batch_size` 为 4，`chunk_duration` 为 30 秒；SenseVoice 要求后者不超过 30，TinyASR 自行分段。MLX 后端首次使用可能下载模型。

2. 如果返回 `has_more: true`，调用 `stt_get_transcript`，将返回的 `transcript_id` 和 `next_offset` 填入；继续分页直到 `has_more` 为 `false`：

   ```json
   {
     "params": {
       "transcript_id": "stt-替换为上一步返回的ID",
       "offset": 50,
       "limit": 50
     }
   }
   ```

   全文 `text` 默认最多预览 20,000 字符，超出时 `text_truncated` 为 `true`；`max_text_chars` 可在 100–100,000 之间调整。`segments` 默认每页 50 条，`limit` 最多 200。分页只移动分段位置，`text` 始终是从开头截取的预览；需要完整文字时使用导出。

3. 调用 `stt_export_transcript` 保存完整字幕：

   ```json
   {
     "params": {
       "transcript_id": "stt-替换为上一步返回的ID",
       "output_path": "/absolute/path/会议.srt",
       "format": "srt"
     }
   }
   ```

   `format` 可选 `text`、`json`、`srt`、`ass`；TXT 使用 `text`。导出会创建父目录，默认拒绝覆盖已有文件；需要替换时显式传入 `"overwrite": true`。SRT / ASS 的文件扩展名必须与格式一致，源音视频文件始终受到保护。无需读完分页即可导出全部结果。

模型会在服务进程内复用，推理按顺序执行。服务仅保留最近使用的 8 条完整转录结果；结果被淘汰或服务重启后，原 `transcript_id` 失效，需要重新转录。需要长期保留的结果应及时导出。SenseVoice 的 `ctc` 时间和 Qwen 的 `chunk` 时间均为近似值，字幕仍需检查和校对。

可从项目目录使用 MCP Inspector 检查工具列表与调用结果：

```sh
npx @modelcontextprotocol/inspector ./bin/stt-mcp
```

也可运行真实 stdio 子进程检查。脚本从最小环境和其他工作目录启动服务，验证工具发现、参数错误及新旧协议连接；传入样本时还会检查实际识别、分页和四种格式导出：

```sh
.venv/bin/python scripts/check_mcp.py
.venv/bin/python scripts/check_mcp.py --sample .benchmarks/stt-benchmark.wav
.venv/bin/python scripts/check_mcp.py --engine tinyasr --sample .benchmarks/zh-synth.wav
```

固定样本的 10 个只读评估题见 [evaluations/stt_mcp.xml](evaluations/stt_mcp.xml)，复现条件与工具调用方式见 [评估说明](evaluations/README.md)。标准答案已通过真实 MCP 调用核验；尚未运行 LLM 自主作答的评估 harness。

## 本机验证

Apple M1 Pro、16 GiB，uv Python 3.14.6，108.13 秒英语和 54.19 秒普通话合成语音。每个引擎在独立进程中加载并常驻模型，排除第 0 次预热后取 3 次中位数。下表“推理”不含模型加载、ffmpeg 解码和 Python 启动；“总计”包含解码与调度，不包含进程启动。

| 引擎               | 英语推理 / 总计 | 中文推理 / 总计 | 英语 WER | 中文原始 CER |
| ------------------ | --------------: | --------------: | -------: | -----------: |
| Core ML SenseVoice | 0.453 / 0.518 s | 0.226 / 0.279 s |    0.64% |        4.58% |
| MLX SenseVoice     | 0.521 / 0.589 s | 0.262 / 0.318 s |    0.32% |        4.58% |
| MLX Qwen           | 2.642 / 2.714 s | 1.433 / 1.489 s |       0% |        0.42% |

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

63 项回归检查通过，覆盖参数及 JSONL 协议、错误恢复、原子写入、长音频完整性、切块偏移、Qwen 自动语言批量输出与字幕格式，以及 MCP 分页、并发串行化、导出保护和取消清理。TinyASR 额外覆盖完整音频传递、语种选择、模型复用与失败重试，并通过真实模型的 CLI、视频字幕和 MCP 验证。运行完整测试需要安装 `mlx` 和 `mcp` 两个 extra。字幕时间仍是近似值，不能用“最后一个时间戳到达音频末尾”代替逐句准确率验证。

## Free-Threaded Python

本机 uv 安装的 free-threaded Python 为 `3.15.0b3`，`sys._is_gil_enabled()` 为 `False`，ABI 是 `cp315t`。本项目锁定的 MLX 0.32.2 没有对应 wheel；MLX 0.33.0 虽有该 wheel，整套依赖的 wheel-only 预检仍被 `hf-xet` 等原生依赖阻塞。关闭 GIL 不会自动并行顺序代码；本次可测收益来自原生推理后端、批处理及模型复用，未将 Python 3.15 free-threaded 作为运行依赖。
