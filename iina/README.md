# IINA 调用接口

`bin/stt` 是给 IINA 等外部程序使用的入口。先按项目 README 准备运行环境、模型并在终端完成一次转录，再启用示例插件。这里只提供插件文件，不会自动修改 IINA 设置或安装插件。

```sh
"/absolute/path/to/stt/bin/stt" \
  "/absolute/path/中文 video.mp4" \
  --engine auto --lang auto --format json \
  --subtitle-output "/absolute/path/中文 video.srt"
```

输入和输出均传绝对路径。`--engine` 支持 `auto`、`sensevoice`、`sensevoice-mlx`、`qwen` 和 `tinyasr`。安装 TinyASR 后，可在插件顶部把 `engine` 设为 `"tinyasr"`。`--lang` 支持 `auto`、`zh`、`en`。字幕路径扩展名选择 `.srt` 或 `.ass`。需要保留 JSON 时，可另外加 `--output /absolute/path/result.json`。

成功时退出码为 `0`，stdout 是一个 JSON 对象；诊断信息写 stderr。调用方应先检查退出码、`ok` 和 `schema_version`，再读取 `artifacts.subtitle`。

```json
{
  "schema_version": 1,
  "ok": true,
  "input": "/absolute/path/video.mp4",
  "engine": "sensevoice",
  "language": "zh",
  "text": "你好。",
  "segments": [{"start": 0.4, "end": 1.2, "text": "你好。"}],
  "artifacts": {"subtitle": "/absolute/path/video.srt"},
  "timings": {"load_seconds": 0.8, "transcribe_seconds": 0.1, "total_seconds": 1.0},
  "timing_kind": "ctc"
}
```

这些数值仅用于说明 JSON 结构。`timing_kind: "ctc"` 是由 CTC 帧推导的近似时间，`"chunk"` 是音频分块时间，`"word"` 是 TinyASR 估算的英文词或中文字符时间。失败时返回非零退出码以及 `{"schema_version":1,"ok":false,"error":{"code":"…","message":"…"}}`。

## 示例插件

`stt.iinaplugin` 在 IINA 的 Plugin 菜单添加“Generate speech subtitles”和“Show generated subtitle files”。它读取当前本地音视频，异步运行 CLI，成功后通过 `core.subtitle.loadTrack()` 加载字幕。切换媒体后，旧任务只保留生成文件，不把字幕加载到新媒体。

1. 检查 `stt.iinaplugin/main.js` 顶部的 `projectDirectory`，把占位路径 `/absolute/path/to/stt` 改成仓库的实际绝对路径；可在这里选择引擎、语言和 SRT/ASS。
2. IINA 设置里的“安装本地插件…”只接受 `.iinaplgz` 包，不能直接选择 `.iinaplugin` 插件目录。配置路径后，用 IINA 自带的 CLI 打包，再在设置里选择生成的 `.iinaplgz` 文件：

   ```sh
   /Applications/IINA.app/Contents/MacOS/iina-plugin pack \
     "/absolute/path/to/stt/iina/stt.iinaplugin"
   ```

   命令会在当前目录生成 `stt.iinaplugin-0.1.0.iinaplgz`。打包会复制当前文件，因此修改 `main.js` 后需要重新打包并重新安装。
3. 开发时也可以不打包，改用 `iina-plugin link` 建立开发插件链接，再在 IINA 插件设置里启用它：

   ```sh
   /Applications/IINA.app/Contents/MacOS/iina-plugin link \
     "/absolute/path/to/stt/iina/stt.iinaplugin"
   ```

   以 `.local.iinaplugin` 结尾的目录仅用于保存本机路径配置，通常不纳入版本控制。

插件声明 `file-system`（执行 CLI、读写文件）和 `show-osd`（显示进度）权限。字幕写入 IINA 为插件提供的持久 `@data` 目录；可用菜单在 Finder 查看。每次任务保留独立文件，按需手工清理。插件每个播放窗口最多执行一个任务；多个窗口仍可分别启动任务。

`utils.exec()` 的第一个参数必须是 `bin/stt` 的绝对路径，第二个参数是字符串数组。不要拼接 shell 命令或给数组元素另加引号，这样带空格、中文、单引号、`$` 的文件名都能原样传递。示例直接读取 mpv 的原始 `path` 属性，保留文件名中的 `%`，不额外解码 URL；仅接受绝对路径，网络媒体和相对路径不在本示例范围内。

IINA 当前公开源码只给子进程设置 `LC_ALL`，不继承终端的 `PATH`、`HOME` 或 uv/conda 初始化状态。项目的 `bin/stt` 应负责建立所需环境；不要把 `uv` 或 `python` 的裸命令交给 IINA。官方 `utils.exec()` 返回 `{status, stdout, stderr}` 的 Promise，未提供 PID 或取消句柄，因此本示例不提供“取消”按钮，也不因切换视频而终止识别。CLI 是首选集成点；以后若需要保持模型常驻、队列或可靠取消，可在相同 JSON 协议之上增加本地服务。

官方资料：

- [插件开发文档](https://docs.iina.io/)
- [utils.exec / resolvePath](https://docs.iina.io/interfaces/IINA.API.Utils)
- [当前执行子进程的实现](https://github.com/iina/iina/blob/develop/iina/JavascriptAPIUtils.swift)
- [当前媒体 URL 与字幕加载的实现](https://github.com/iina/iina/blob/develop/iina/JavascriptAPICore.swift)
