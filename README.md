# STT

使用 MLX Audio 和 `mlx-community/Qwen3-ASR-0.6B-8bit` 转录音频。

```sh
.venv/bin/python stt.py audio.wav -l Chinese --stats
```

默认在约 30 秒附近的低能量位置切分音频，每批最多同时解码 4 段。MLX 使用 Apple Silicon 的 Metal GPU；实际吞吐比 CPU 是否满核更能反映性能。短于 30 秒的录音只有一段，通常没有批量提速。

- `-l / --lang`：识别语言，默认 `English`。
- `-b / --batch-size`：最大并行分段数，默认 `4`；内存紧张时可降低。
- `--chunk-duration`：目标分段秒数，默认 `30`；切点会在附近寻找低能量位置。
- `--stats`：在 stderr 输出模型加载与转录耗时，stdout 保持纯转录文本。

切块会改变识别上下文。比较准确率或恢复原脚本的调度方式：

```sh
.venv/bin/python stt.py audio.wav --batch-size 1 --chunk-duration 1200
```

模型原有的全音频生成预算为 8192 tokens，本次保留该设置；特别长的音频仍可能截断。

## 性能验证

在本机 Apple M1 Pro、16 GiB 内存，`mlx-audio 0.5.3` / `mlx 0.32.2` 上，用 108.13 秒英语合成录音离线测试。模型预热、音频预先解码后，每种配置运行三次，交替测试顺序。以下是推理阶段的中位数，不包含音频文件解码、模型加载和 Python 启动。

| 配置 | 转录耗时 | MLX 峰值内存 | 样本词错误率 |
| --- | ---: | ---: | ---: |
| 原配置：单段、batch 1 | 3.642 s | 2.89 GiB | 0.32% |
| 30 秒切块、batch 1 | 3.529 s | 2.12 GiB | 0.32% |
| 30 秒切块、batch 4 | 2.480 s | 2.13 GiB | 0% |

新默认配置在此样本上耗时减少约 32%，吞吐约为原来的 1.47 倍。词错误率忽略大小写和标点。该样本验证了完整性，不能代表真实录音、其他语言或连续讲话的准确率。

基准脚本、语音、参考文本及逐轮结果保存在 `.benchmarks/`，可复现：

```sh
.venv/bin/python .benchmarks/stt-benchmark.py baseline sequential batch4 --repeat 3
.venv/bin/python -m unittest -v test_stt
```

基准使用已缓存模型并启用离线模式。7 项回归检查在不加载 Metal / 模型权重的情况下执行已安装库的真实切块与批量调度代码，覆盖默认批量、参数覆盖、旧调度恢复、短音频、输出及参数验证。升级 `mlx-audio` 后若内部调度结构变化，需要同步调整测试。

## uv Python 3.15 free-threaded

本机 uv 安装的版本是 `3.15.0b3` free-threading build，实际检查 `sys._is_gil_enabled()` 为 `False`。它的 ABI 是 `cp315t`。本项目使用的 `mlx==0.32.2` 没有匹配的 wheel，uv 的 wheel-only 安装预检失败。MLX `0.33.0` 已有对应 wheel，但放宽版本约束后，整套依赖的 wheel-only 预检仍被 `hf-xet` 等原生依赖阻塞。因此目前不能直接用该解释器替换现有环境；这项检查不排除自行升级、源码构建依赖的可能。

关闭 GIL 本身不会把这段顺序脚本变成多线程。当前实测收益来自同一 GPU 上的原生批量解码；不需要为此更换解释器或复制多个模型进程。检查通过 uv 执行，未调用 conda 管理环境。
