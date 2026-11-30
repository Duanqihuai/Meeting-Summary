
"""路线一本地 ASR 独立功能测试。"""

import json
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent

AUDIO_PATH = ROOT / "data" / "local_test" / "meeting01_16k.wav"

OUTPUT_DIR = ROOT / "outputs" / "route1_asr_test"


def main():
    print("=" * 60)
    print("MeetMind - 路线一本地 ASR 测试")
    print("=" * 60)

    if not AUDIO_PATH.is_file():
        raise FileNotFoundError(f"音频文件不存在：{AUDIO_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_start = time.perf_counter()

    # 1. 导入 ASR 模块
    print("\n[1/5] 正在导入 ASR 模块...")

    from common.asr import (
        load_model,
        model_info,
        transcribe_words,
    )

    # 2. 加载本地模型
    print("\n[2/5] 正在加载 SenseVoiceSmall 和 FSMN-VAD...")

    load_start = time.perf_counter()

    model = load_model(
        name="sensevoice-small",
        device="cpu",
    )

    load_seconds = time.perf_counter() - load_start

    info = model_info(model)

    print(json.dumps(info, ensure_ascii=False, indent=2))
    print(f"模型初始化耗时：{load_seconds:.3f} 秒")

    # 3. 执行真实语音识别
    print("\n[3/5] 正在识别会议音频...")
    print(f"音频路径：{AUDIO_PATH}")

    asr_start = time.perf_counter()

    words, segments, duration = transcribe_words(
        model,
        AUDIO_PATH,
        language="zh",
    )

    asr_seconds = time.perf_counter() - asr_start

    # 4. 整理识别结果
    print("\n[4/5] 整理识别结果...")

    transcript = "\n".join(
        segment["text"]
        for segment in segments
    )

    total_seconds = time.perf_counter() - total_start

    rtf = (
        asr_seconds / duration
        if duration > 0
        else None
    )

    metrics = {
        "route": "route1_asr_llm",
        "stage": "asr_only",
        "model": info,
        "audio_file": AUDIO_PATH.name,
        "audio_duration_seconds": round(duration, 3),
        "model_load_seconds": round(load_seconds, 3),
        "asr_seconds": round(asr_seconds, 3),
        "total_seconds_before_save": round(total_seconds, 3),
        "rtf": round(rtf, 4) if rtf is not None else None,
        "word_count": len(words),
        "segment_count": len(segments),
        "transcript_characters": len(transcript),
        "has_transcript": bool(transcript.strip()),
        "has_word_timestamps": bool(words),
        "diarization_enabled": False,
        "llm_enabled": False,
    }

    # 5. 保存实验结果
    print("\n[5/5] 保存实验结果...")

    (OUTPUT_DIR / "transcript.txt").write_text(
        transcript,
        encoding="utf-8",
    )

    for filename, data in [
        ("asr_words.json", words),
        ("asr_segments.json", segments),
        ("metrics.json", metrics),
    ]:
        (OUTPUT_DIR / filename).write_text(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    print("\n" + "=" * 60)
    print("语音识别结果")
    print("=" * 60)

    print(transcript or "未识别到有效文本")

    print("\n" + "=" * 60)
    print("带时间戳的识别片段")
    print("=" * 60)

    for segment in segments:
        print(
            f"[{segment['start']:.2f}s - "
            f"{segment['end']:.2f}s] "
            f"{segment['text']}"
        )

    print("\n" + "=" * 60)
    print("前10个词级时间戳")
    print("=" * 60)

    for word in words[:10]:
        print(
            f"[{word['start']:.3f}s - "
            f"{word['end']:.3f}s] "
            f"{word['text']}"
        )

    print("\n" + "=" * 60)
    print("性能统计")
    print("=" * 60)

    print(f"音频时长：{duration:.3f} 秒")
    print(f"模型初始化耗时：{load_seconds:.3f} 秒")
    print(f"实际 ASR 耗时：{asr_seconds:.3f} 秒")
    print(f"保存前总耗时：{total_seconds:.3f} 秒")
    print(f"词级时间戳数量：{len(words)}")
    print(f"语音片段数量：{len(segments)}")
    print(f"转写文本字符数：{len(transcript)}")

    if rtf is not None:
        print(f"实时率 RTF：{rtf:.4f}")

    print(f"\n结果保存目录：{OUTPUT_DIR}")

    if transcript.strip() and words:
        print("\n测试通过：本地 ASR 返回文本及词级时间戳。")
    else:
        print("\n测试未通过：识别文本或词级时间戳为空。")


if __name__ == "__main__":
    main()
