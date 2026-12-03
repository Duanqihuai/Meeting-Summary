
import os
import base64
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# 读取 meeting_summary 根目录下的统一配置文件
PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

PROMPTS = {
    "仅转写": """
请完整转写这段中文会议音频。
忠实于讲话内容，保留人名、数字、日期和专业术语。
听不清的部分标记为[听不清]。
不要总结，只输出转写正文。
""",
    "仅摘要": """
请直接根据这段会议音频生成结构化会议纪要。
包括：会议主题、主要讨论内容、会议决定、
待办事项（负责人、截止日期）和会议总结。
不得编造录音中未出现的事实。
未明确提及的信息写“未明确提及”。
""",
    "联合转写与摘要": """
请根据这段会议音频同时完成转写和摘要。

严格按以下格式输出：

【完整转写】
这里输出完整转写。

【会议摘要】
一、会议主题
二、主要讨论内容
三、会议决定
四、待办事项
五、会议总结

要求：忠实于录音，不得编造事实。
"""
}


def process_qwen_audio(audio_path, task_mode):
    """输入音频路径与任务模式，返回处理结果字典。"""

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(f"找不到音频：{audio_path}")

    if task_mode not in PROMPTS:
        raise ValueError(f"不支持的任务模式：{task_mode}")

    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")
    model = os.getenv("DASHSCOPE_MODEL", "qwen3.8-omni-flash")

    if not api_key or not base_url:
        raise ValueError("请检查 .env 中的百炼 API 配置")

    formats = {
        ".wav": ("wav", "audio/wav"),
        ".mp3": ("mp3", "audio/mpeg")
    }

    suffix = audio_path.suffix.lower()

    if suffix not in formats:
        raise ValueError("当前仅支持 WAV、MP3 音频")

    audio_format, mime_type = formats[suffix]

    audio_bytes = audio_path.read_bytes()

    data_uri = (
        f"data:{mime_type};base64,"
        + base64.b64encode(audio_bytes).decode("ascii")
    )

    if len(data_uri.encode("utf-8")) >= 10 * 1024 * 1024:
        raise ValueError("音频文件过大，请先切分")

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=180.0
    )

    start = time.perf_counter()

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": PROMPTS[task_mode]
                    },
                    {
                        "type": "input_audio",
                        "data": data_uri,
                        "format": audio_format
                    }
                ]
            }
        ],
        reasoning={"effort": "none"},
        stream=False
    )

    elapsed = time.perf_counter() - start
    output = response.output_text or ""

    if not output.strip():
        raise RuntimeError("模型返回空文本")

    transcript = ""
    summary = ""

    if task_mode == "仅转写":
        transcript = output

    elif task_mode == "仅摘要":
        summary = output

    else:
        if "【会议摘要】" in output:
            parts = output.split("【会议摘要】", 1)
            transcript = parts[0].replace(
                "【完整转写】", ""
            ).strip()
            summary = parts[1].strip()
        else:
            raise ValueError(
                "联合模式返回格式不符合预期，请检查模型原始输出"
            )

    return {
        "model": model,
        "task_mode": task_mode,
        "transcript": transcript,
        "summary": summary,
        "elapsed_seconds": round(elapsed, 3),
        "is_mock": False
    }
