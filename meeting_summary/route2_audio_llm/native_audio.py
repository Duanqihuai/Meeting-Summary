
"""
原生语音大模型适配模块
使用阿里云百炼 Qwen-Omni
兼容 MeetMind Gradio 网页接口
"""

import time
from pathlib import Path

from .qwen_audio import process_qwen_audio


TASKS = [
    "联合转写与摘要",
    "仅转写",
    "仅摘要",
]


def process_audio_native(
    audio_path,
    task="联合转写与摘要",
    mock=False
):
    """
    输入：
        audio_path: 音频文件路径
        task: 任务模式
        mock: 是否使用模拟模式

    输出：
        与 Gradio 网页兼容的结果字典
    """

    if not audio_path:
        raise ValueError("请先上传音频文件")

    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"找不到音频文件：{audio_path}"
        )

    if task not in TASKS:
        raise ValueError(f"不支持的任务：{task}")

    # ========== 模拟模式 ==========
    if mock:
        start = time.perf_counter()

        transcript = ""
        summary = ""

        if task in ["仅转写", "联合转写与摘要"]:
            transcript = (
                "【模拟数据】今天我们讨论语音信息处理"
                "课程项目的开发进度。"
            )

        if task in ["仅摘要", "联合转写与摘要"]:
            summary = (
                "【模拟数据】\n"
                "一、会议主题：项目开发进度\n"
                "二、主要讨论内容：模块开发与测试\n"
                "三、会议决定：未明确提及\n"
                "四、待办事项：未明确提及\n"
                "五、会议总结：讨论了项目进度"
            )

        return {
            "model": "MOCK-NOT-REAL",
            "task": task,
            "transcript": transcript,
            "summary": summary,
            "decisions": None,
            "action_items": None,
            "elapsed_seconds": round(
                time.perf_counter() - start, 3
            ),
            "is_mock": True,
            "raw_response": (
                "【模拟数据】仅用于测试网页功能"
            )
        }

    # ========== 真实 Qwen-Omni ==========
    result = process_qwen_audio(
        audio_path=audio_path,
        task_mode=task
    )

    return {
        "model": result["model"],
        "task": task,
        "transcript": result["transcript"],
        "summary": result["summary"],

        # 暂未独立提取结构化决策和待办
        # None 表示尚未提取，不代表没有
        "decisions": None,
        "action_items": None,

        "elapsed_seconds": result["elapsed_seconds"],
        "is_mock": False,

        # 保存当前可获得的模型文本
        "raw_response": (
            result["transcript"]
            + "\n\n"
            + result["summary"]
        )
    }