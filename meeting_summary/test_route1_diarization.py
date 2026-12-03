
"""路线一完整本地语音处理测试。

测试内容：
1. SenseVoiceSmall 语音识别
2. FSMN-VAD 语音活动检测
3. Pyannote 说话人切分
4. NeMo 声纹提取与聚类
5. 词级时间戳与说话人对齐

不调用远程大语言模型 API。
"""

import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent

AUDIO_PATH = (
    ROOT / "data" / "local_test" / "meeting01_16k.wav"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "route1_diarization_test"
)

SEGMENTATION_MODEL = (
    ROOT / "models" / "diarization" / "model.onnx"
)

EMBEDDING_MODEL = (
    ROOT / "models" / "diarization"
    / "nemo_en_titanet_small.onnx"
)


def save_json(filename, data):
    path = OUTPUT_DIR / filename

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    print("=" * 65)
    print("MeetMind - 路线一说话人分离与对齐测试")
    print("=" * 65)

    # 1. 检查输入文件和模型
    print("\n[1/5] 检查音频与模型文件...")

    required_files = {
        "测试音频": AUDIO_PATH,
        "说话人切分模型": SEGMENTATION_MODEL,
        "声纹提取模型": EMBEDDING_MODEL,
        "SenseVoiceSmall": (
            ROOT / "models" / "weights"
            / "SenseVoiceSmall" / "model.pt"
        ),
        "FSMN-VAD": (
            ROOT / "models" / "weights"
            / "fsmn-vad" / "model.pt"
        ),
    }

    for name, path in required_files.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"{name}不存在：{path}"
            )

        print(f"[OK] {name}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 2. 构造路线一 Pipeline 参数
    print("\n[2/5] 配置路线一运行参数...")

    args = SimpleNamespace(
        audio=str(AUDIO_PATH),
        out=str(OUTPUT_DIR),
        asr_model="sensevoice-small",
        device="cpu",
        language="zh",
        no_diarization=False,
        segmentation_model=str(SEGMENTATION_MODEL),
        embedding_model=str(EMBEDDING_MODEL),
        num_speakers=-1,
        cluster_threshold=0.5,
        diarization_threads=4,
    )

    print(f"音频：{AUDIO_PATH.name}")
    print(f"ASR：{args.asr_model}")
    print(f"设备：{args.device}")
    print("说话人数量：自动检测")
    print(f"聚类阈值：{args.cluster_threshold}")
    print(f"CPU线程数：{args.diarization_threads}")

    # 3. 调用组员的现有 Pipeline
    print("\n[3/5] 执行完整本地语音处理...")

    from route1_asr_llm.pipeline import run

    start = time.perf_counter()

    rows, meta = run(args)

    elapsed = time.perf_counter() - start

    # 4. 统计结果
    print("\n[4/5] 整理说话人分离结果...")

    diarization_meta = meta.get("diarization", {})

    duration = meta.get("audio_seconds", 0)

    asr_seconds = meta.get(
        "asr_seconds_including_load"
    )

    diarization_seconds = diarization_meta.get(
        "elapsed_seconds"
    )

    speaker_counts = Counter(
        row.get("speaker") or "UNKNOWN"
        for row in rows
    )

    uncertain_ratio = meta.get(
        "uncertain_speaker_word_ratio"
    )

    transcript_lines = []

    for row in rows:
        speaker = row.get("speaker") or "UNKNOWN"

        line = (
            f"[{row['start']:.2f}s - "
            f"{row['end']:.2f}s] "
            f"{speaker}: {row['text']}"
        )

        transcript_lines.append(line)

    transcript = "\n".join(transcript_lines)

    metrics = {
        "route": "route1_asr_llm",
        "stage": "asr_with_diarization",
        "audio_file": AUDIO_PATH.name,
        "audio_duration_seconds": duration,
        "device": args.device,
        "language": args.language,
        "asr_model": args.asr_model,
        "asr_seconds_including_load": asr_seconds,
        "diarization_seconds": diarization_seconds,
        "total_pipeline_seconds": round(elapsed, 3),
        "rtf_including_model_load": (
            round(elapsed / duration, 4)
            if duration > 0 else None
        ),
        "num_speakers_requested": args.num_speakers,
        "num_speakers_detected": (
            diarization_meta.get(
                "num_speakers_detected"
            )
        ),
        "cluster_threshold": args.cluster_threshold,
        "diarization_threads": args.diarization_threads,
        "asr_word_count": meta.get("asr_word_count"),
        "uncertain_speaker_words": meta.get(
            "uncertain_speaker_words"
        ),
        "uncertain_speaker_word_ratio": uncertain_ratio,
        "segment_count": len(rows),
        "speaker_segment_counts": dict(speaker_counts),
        "diarization_enabled": True,
        "llm_enabled": False,
        "has_transcript": bool(transcript.strip()),
    }

    # 5. 保存实验结果
    print("\n[5/5] 保存实验结果...")

    save_json("segments.json", rows)
    save_json("metrics.json", metrics)

    (OUTPUT_DIR / "transcript.txt").write_text(
        transcript,
        encoding="utf-8",
    )

    plain_transcript = "\n".join(
        row["text"] for row in rows
    )

    (OUTPUT_DIR / "transcript_plain.txt").write_text(
        plain_transcript,
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("带说话人标签的会议转写")
    print("=" * 65)

    print(transcript or "未生成有效转写")

    print("\n" + "=" * 65)
    print("说话人分布")
    print("=" * 65)

    for speaker, count in speaker_counts.items():
        print(f"{speaker}: {count} 个文本片段")

    print("\n" + "=" * 65)
    print("性能统计")
    print("=" * 65)

    print(f"音频时长：{duration:.3f} 秒")

    if asr_seconds is not None:
        print(
            f"ASR耗时（含加载）："
            f"{asr_seconds:.3f} 秒"
        )

    if diarization_seconds is not None:
        print(
            f"说话人处理耗时："
            f"{diarization_seconds:.3f} 秒"
        )

    print(f"Pipeline总耗时：{elapsed:.3f} 秒")

    print(
        "检测到的说话人数："
        f"{metrics['num_speakers_detected']}"
    )

    print(
        "词级时间戳数量："
        f"{metrics['asr_word_count']}"
    )

    print(
        "归属不确定词数："
        f"{metrics['uncertain_speaker_words']}"
    )

    if uncertain_ratio is not None:
        print(
            "归属不确定比例："
            f"{uncertain_ratio:.2%}"
        )

    print(f"最终文本片段数：{len(rows)}")

    if duration > 0:
        print(f"完整本地处理RTF：{elapsed / duration:.4f}")

    print(f"\n结果保存目录：{OUTPUT_DIR}")

    if (
        rows
        and metrics["num_speakers_detected"]
        and any(row.get("speaker") for row in rows)
    ):
        print(
            "\n测试通过："
            "本地ASR、说话人分离与时间戳对齐"
            "均返回有效结果。"
        )
    else:
        print(
            "\n测试需要进一步检查："
            "文本或有效说话人归属结果不足。"
        )


if __name__ == "__main__":
    main()
