
"""
路线二：原生语音大模型。

使用 Qwen-Omni 直接完成会议音频
转写与摘要生成。
"""

from .pipeline import run_native

__all__ = ["run_native"]
