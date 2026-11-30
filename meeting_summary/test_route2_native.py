
"""
路线二：原生语音大模型迁移测试
测试 Qwen-Omni 在统一项目环境中的真实调用
"""

import json
from pathlib import Path
from datetime import datetime

from route2_audio_llm.native_audio import process_audio_native


ROOT = Path(__file__).resolve().parent

AUDIO_PATH = ROOT / "data" / "local_test" / "meeting01.mp3"

OUTPUT_DIR = ROOT / "outputs" / "route2_native_test"


def main():

    if not AUDIO_PATH.is_file():
        raise FileNotFoundError(
            f"未找到测试音频：{AUDIO_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("路线二：原生语音大模型测试")
    print("=" * 60)

    print(f"音频文件：{AUDIO_PATH.name}")
    print("任务模式：联合转写与摘要")
    print("正在调用 Qwen-Omni，请稍候……")

    result = process_audio_native(
        audio_path=AUDIO_PATH,
        task="联合转写与摘要",
        mock=False
    )

    print("\n" + "=" * 60)
    print("模型运行信息")
    print("=" * 60)

    print("模型名称：", result["model"])
    print("处理耗时：", result["elapsed_seconds"], "秒")
    print("模拟模式：", result["is_mock"])

    print("\n" + "=" * 60)
    print("完整语音转写")
    print("=" * 60)

    print(result["transcript"])

    print("\n" + "=" * 60)
    print("会议摘要")
    print("=" * 60)

    print(result["summary"])

    record = {
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "audio_filename": AUDIO_PATH.name,
        **result
    }

    output_path = OUTPUT_DIR / "result.json"

    output_path.write_text(
        json.dumps(
            record,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("测试结果")
    print("=" * 60)

    if (
        result["transcript"].strip()
        and result["summary"].strip()
        and not result["is_mock"]
    ):
        print("路线二真实模型测试成功！")
    else:
        print("测试未完全通过，请检查模型输出。")

    print(f"实验记录已保存至：{output_path}")


if __name__ == "__main__":
    main()
