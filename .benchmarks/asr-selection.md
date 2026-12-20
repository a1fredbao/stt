# M1 Pro 本地中英文语音识别选型

调研日期：2026-12-20。范围：本机 Apple M1 Pro、16 GiB，中文/英文，当前只输出文字，未来从视频音轨生成 SRT/ASS；不涉及画面 OCR，不以西语/日语覆盖作为当前约束。此轮只调研，未安装新引擎或下载权重。

## 推荐与证据边界

速度优先的首个替换候选是 **SenseVoiceSmall + Core ML / Apple Neural Engine (ANE)**，由常驻进程复用模型，外层提供 VAD、长音频分段和原始时间偏移。必须在 M1 Pro 上与 MLX / Metal 版以及现有 Qwen 基线实测后才确认最终后端；不能从 ANE 支持本身推出 ANE 一定更快。

原因是 SenseVoiceSmall 使用非自回归 SANM 编码器与 CTC head，一次前向得到输出分布，省掉逐 token 文本生成循环。已发布 checkpoint 明确覆盖中、粤、英、日、韩，而非整个系列宣传的 50+ 语。

- 上游 checkpoint：[FunAudioLLM/SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)
- 部署架构：[FluidAudio SenseVoice](https://github.com/FluidInference/FluidAudio/blob/main/Documentation/ASR/SenseVoice.md)
- 本机现有 MLX 实现：`.venv/lib/python3.12/site-packages/mlx_audio/stt/models/sensevoice/sensevoice.py`。

FluidAudio 的 pipeline 为 FP32 CPU 特征前端 → FP16 ANE 编码器/CTC → CPU greedy decode；默认需要 `.cpuAndNeuralEngine`，其维护者记录 CPU/GPU FP16 路径存在 NaN。这是特定转换实现的限制，不代表 SenseVoice 在 GPU 上普遍不可用。

该项目报告的 SenseVoice 299x / 382x 中位实时倍率分别来自 M5 Pro 上 LibriSpeech test-clean / AISHELL-1，不能套用到本机 M1 Pro，也不能与单条合成语音直接比较。

- [官方 benchmark 与测试机器](https://github.com/FluidInference/FluidAudio/blob/main/Documentation/Benchmarks.md#sensevoice)

当前本机唯一已测基线是 Qwen3-ASR-0.6B-8bit / MLX、batch 4 / 30 秒：108.13 秒英语合成录音，预先解码、预热后 3 轮中位推理耗时 2.480 秒，约 43.6x realtime，不包括模型加载或进程启动。结果在 `stt-benchmark-results.json`。不是中英文真实场景的准确率或速度结论。

## 长音频和时间轴

不能直接把 SenseVoice 的短音频示例当成完整长视频识别器。上游建议超过 30 秒使用 VAD 分段；FluidAudio 当前 SenseVoiceManager 的超长特征会按最大 bucket 截断，因此应用必须自行切段和合并。当前返回结构只有 text/language/tags/scores，没有可直接导出的逐词起止时间。

- [短音频与长音频调用约定](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)
- [FluidAudio manager 实现](https://github.com/FluidInference/FluidAudio/blob/main/Sources/FluidAudio/ASR/SenseVoice/SenseVoiceManager.swift)

字幕建议保留原始音频时间轴：解码 → VAD/切段 → ASR → 对齐/字幕断句 → SRT/ASS。VAD 段界或 Qwen 的约 30 秒 chunk 起止不是字词对齐。CTC 帧可用于进一步实现近似 token 定位，但现成 FluidAudio API 尚未直接暴露完整词起止，不能宣称已经能直接输出准确字幕。需要更精确时间时，可加 Qwen3-ForcedAligner；它是额外一次模型推理，必须测量整个字幕流程耗时。

- [Qwen3-ASR / ForcedAligner 官方说明](https://github.com/QwenLM/Qwen3-ASR)：ForcedAligner 支持中英文等 11 语，非自回归，官方单次音频上限 5 分钟，长文件应分段并恢复偏移。
- [MLX Audio 的 Qwen 调用](https://github.com/Blaizzy/mlx-audio/tree/main/mlx_audio/stt/models/qwen3_asr)

若优先现成的文字+时间戳集成，WhisperKit + large-v3-turbo 是应加入同机对照的候选：官方提供 Core ML 推理、长文件 VAD/增量读取和 word/segment 时间戳，macOS 模型推荐包含 `large-v3-v20240930_turbo`。仍需应用层进行字幕行长/时长分组及 SRT/ASS 序列化；本轮没有实测它比 SenseVoice 或当前 Qwen 更快。

- [WhisperKit / Argmax OSS 官方 README](https://github.com/argmaxinc/argmax-oss-swift)

## 其他候选

- **英文独立引擎**：Parakeet TDT v3 / Ultra 可测，FluidAudio 提供 Core ML/ANE 实现；其语言集合不含中文，不能单独满足本次双语目标。若英语占绝大多数，按文件显式选引擎有意义，不默认假定自动路由和夹杂识别可靠。[模型目录](https://github.com/FluidInference/FluidAudio/blob/main/Documentation/Models.md)
- **Apple SpeechAnalyzer / SpeechTranscriber**：系统原生候选，macOS 26+，支持带音频范围的结果；设备可用性、可支持语言与已装语言应通过 `isAvailable`、`supportedLocales`、`installedLocales` 查询，不能把框架存在当作本机资源已安装或夹杂识别已验证。[Apple 文档](https://developer.apple.com/documentation/speech/speechtranscriber)
- **whisper.cpp**：支持 Metal 及 Core ML/ANE 编码器，值得用同一 Whisper 模型测量；不能从 C++ 实现直接推导比 Swift Core ML 或 MLX 更快。其 ANEForge README 速度声明仅针对 tiny→medium 编码器，相比 Core ML，并非 large-v3-turbo 整个 STT 流程的倍数。[官方仓库](https://github.com/ggml-org/whisper.cpp)

## 验收方法

以可接受准确率为前提，分别测中文真人、英文真人、中英夹杂及长音频。记录冷启动到最终文字、模型预热后的吞吐、峰值内存、字/词错误率、漏句/重复。字幕另测对齐总耗时和人工抽检时间偏差。把模型下载及首次 Core ML 编译单独记录；短句延迟和长文件吞吐分别报告，不引用其他机器结果替代。
