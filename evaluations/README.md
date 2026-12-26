# STT MCP 评估题

`stt_mcp.xml` 包含 10 个独立中文问题，采用 mcp-builder skill 的 `<evaluation><qa_pair><question>…</question><answer>…</answer></qa_pair></evaluation>` 格式。每题明确规定唯一答案的格式，便于字符串比较。

## 固定数据与运行条件

- 输入为仓库已纳入版本管理的 `.benchmarks/stt-benchmark.wav`，英语录音约 108.13 秒。
- 每题先调用 `stt_get_status`，用返回的 `project_dir` 拼接样本绝对路径，避免绑定本机目录。
- 固定识别选项为 `engine="sensevoice"`、`language="en"`、`chunk_duration=30`。Core ML 模型与运行器须按根 README 安装。
- 模型来源为根 README 固定的 `FluidInference/sensevoice-small-coreml`，revision 为 `74bdbe74b2258f25b5400db72f6cbfbef7c74ded`；模型变更或分段算法变更后应重新核验标准答案。
- 每页设置 `limit=5`、`max_text_chars=100`，根据 `next_offset` 继续调用 `stt_get_transcript`。问题依据完整分段内容及时间字段作答，不依赖截断的全文预览。
- 只使用 `stt_get_status`、`stt_transcribe`、`stt_get_transcript`，不调用导出工具，不以瞬时耗时、缓存数量或随机 ID 作为答案。识别可能生成正常的模型/解码缓存。

时间题只计算返回的近似 CTC 分段时间，不将其解释为精确单词时间或真实语音活动范围。

## 复现工具调用

在项目目录安装依赖后，可用官方 Python SDK 连接真实 stdio 服务：

```python
import asyncio
from pathlib import Path

from mcp import Client, StdioServerParameters


async def main():
    command = str(Path("bin/stt-mcp").resolve())
    async with Client(StdioServerParameters(command=command)) as client:
        status = await client.call_tool("stt_get_status", {})
        source = str(
            Path(status.structured_content["project_dir"])
            / ".benchmarks/stt-benchmark.wav"
        )
        response = await client.call_tool(
            "stt_transcribe",
            {"params": {
                "input_path": source,
                "engine": "sensevoice",
                "language": "en",
                "chunk_duration": 30,
                "limit": 5,
                "max_text_chars": 100,
            }},
        )
        assert not response.is_error, response.content
        page = response.structured_content
        transcript_id = page["transcript_id"]
        segments = list(page["segments"])
        while page["has_more"]:
            response = await client.call_tool(
                "stt_get_transcript",
                {"params": {
                    "transcript_id": transcript_id,
                    "offset": page["next_offset"],
                    "limit": 5,
                    "max_text_chars": 100,
                }},
            )
            assert not response.is_error, response.content
            page = response.structured_content
            segments.extend(page["segments"])
        print(segments)


asyncio.run(main())
```

每个问题都应重新执行该流程，以本题得到的 ID 读取结果。XML 中的标准答案已通过真实 MCP stdio 工具调用逐题核验；尚未执行由 LLM 自主使用工具回答问题的评估 harness，因此不报告 LLM 准确率或任务成功率。
