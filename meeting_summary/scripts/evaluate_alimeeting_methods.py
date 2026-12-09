"""Paired AliMeeting evaluation: latest branch Route 1 vs automatic GSS."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from common.asr import load_model, model_info, transcribe_words
from common.core import write_json
from common.diarization import attribute_words, diarize, group_words
from overlap_gss.activity import (
    OverlapRegion,
    SpeakerTurn,
    detect_overlap_regions,
    merge_intervals,
    normalize_turns,
)
from overlap_gss.alimeeting import (
    clip_intervals,
    gold_speaker_count,
    parse_textgrid,
    reference_streams,
    reference_token_spans,
    reference_turns,
)
from overlap_gss.cpcer import (
    TokenSpan,
    char_spans,
    complement_regions,
    cpcer,
    edit_distance,
    normalize_characters,
    region_cer,
)
from overlap_gss.pipeline import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SEGMENTATION_MODEL,
    _read_audio_slice,
    overlap_detection_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent.parent


def _prepare_output(path: Path, resume: bool) -> None:
    if path.exists() and any(path.iterdir()) and not resume:
        raise FileExistsError(f"输出目录非空：{path.resolve()}；续跑请加 --resume")
    path.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _chronological_reference_text(intervals) -> str:
    return "".join(
        item.text.strip()
        for item in sorted(
            intervals,
            key=lambda item: (item.start, item.end, item.tier),
        )
        if item.text.strip()
    )


def _streams_from_aligned_words(words) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for word in words:
        speaker = word.get("speaker") or "UNKNOWN"
        text = str(word.get("text") or "")
        if normalize_characters(text):
            grouped.setdefault(speaker, []).append(text)
    return {
        speaker: "".join(parts)
        for speaker, parts in sorted(grouped.items())
    }


def _spans_from_aligned_words(words) -> dict[str, list[TokenSpan]]:
    grouped: dict[str, list[TokenSpan]] = {}
    for word in words:
        speaker = word.get("speaker") or "UNKNOWN"
        grouped.setdefault(speaker, []).extend(
            char_spans(
                str(word.get("text") or ""),
                float(word["start"]),
                float(word["end"]),
            )
        )
    return grouped


def _ordinary_cer(reference: str, hypothesis: str) -> dict[str, Any]:
    ref_tokens = normalize_characters(reference)
    hyp_tokens = normalize_characters(hypothesis)
    errors = edit_distance(ref_tokens, hyp_tokens)
    return {
        "cer": errors / len(ref_tokens) if ref_tokens else None,
        "errors": errors,
        "reference_characters": len(ref_tokens),
        "hypothesis_characters": len(hyp_tokens),
    }


def _reference_package(intervals):
    turns = reference_turns(intervals)
    duration = max((item.end for item in intervals), default=0.0)
    overlaps = detect_overlap_regions(
        turns,
        duration=duration,
        min_duration=0.10,
        padding=0.08,
        merge_gap=0.12,
    )
    return {
        "turns": turns,
        "overlaps": overlaps,
        "streams": reference_streams(intervals),
        "spans": reference_token_spans(intervals),
        "ordinary_text": _chronological_reference_text(intervals),
    }


def _evaluate_speaker_streams(
    *,
    method: str,
    reference,
    hypothesis_streams: dict[str, str],
    hypothesis_spans: dict[str, list[TokenSpan]],
    ordinary_hypothesis: str,
    predicted_overlaps,
    duration: float,
    runtime: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    speaker_result = cpcer(reference["streams"], hypothesis_streams)
    mapping = {
        str(hypothesis): str(ref)
        for hypothesis, ref in speaker_result["speaker_mapping"].items()
    }
    reference_overlap_intervals = [
        (region.start, region.end) for region in reference["overlaps"]
    ]
    speech_intervals = merge_intervals(
        (turn.start, turn.end) for turn in reference["turns"]
    )
    non_overlap_intervals = complement_regions(
        speech_intervals,
        reference_overlap_intervals,
    )
    overlap_cer = region_cer(
        reference["spans"],
        hypothesis_spans,
        mapping,
        reference_overlap_intervals,
    )
    non_overlap_cer = region_cer(
        reference["spans"],
        hypothesis_spans,
        mapping,
        non_overlap_intervals,
    )
    ordinary = _ordinary_cer(
        reference["ordinary_text"],
        ordinary_hypothesis,
    )
    overlap_detection = overlap_detection_metrics(
        predicted_overlaps,
        reference["overlaps"],
    )
    return {
        "method": method,
        "duration_seconds": round(duration, 3),
        "ordinary_cer": ordinary,
        "cpcer": speaker_result,
        "overlap_cer": overlap_cer,
        "non_overlap_cer": non_overlap_cer,
        "overlap_detection": overlap_detection,
        "predicted_overlap_regions": [
            region.to_dict() for region in predicted_overlaps
        ],
        "reference_overlap_regions": [
            region.to_dict() for region in reference["overlaps"]
        ],
        "runtime": runtime,
        "extra": extra or {},
    }


def _run_latest_route1(
    *,
    audio_path: Path,
    textgrid_path: Path,
    output_dir: Path,
    duration_limit: float,
    model,
    asr_meta: dict[str, Any],
    resume: bool,
) -> dict[str, Any]:
    metrics_path = output_dir / "metrics.json"
    if resume and metrics_path.is_file():
        return _read_json(metrics_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio, sample_rate, start, end, audio_meta = _read_audio_slice(
        audio_path,
        start=0.0,
        end=duration_limit,
    )
    intervals = clip_intervals(
        parse_textgrid(textgrid_path),
        start=start,
        end=end,
    )
    reference = _reference_package(intervals)
    num_speakers = gold_speaker_count(intervals)
    mono = np.mean(audio, axis=0, dtype=np.float32)
    mono_path = output_dir / "mono_mixture.wav"
    sf.write(mono_path, mono, sample_rate, subtype="PCM_16")

    began = time.perf_counter()
    words, raw_segments, audio_seconds = transcribe_words(
        model,
        mono_path,
        language="zh",
        use_itn=True,
    )
    asr_seconds = time.perf_counter() - began
    turns, diary_meta = diarize(
        mono_path,
        DEFAULT_SEGMENTATION_MODEL,
        DEFAULT_EMBEDDING_MODEL,
        num_speakers=num_speakers,
        threshold=0.5,
        threads=4,
    )
    aligned = attribute_words(words, turns)
    rows = group_words(aligned)
    write_json(output_dir / "asr_words.json", words)
    write_json(output_dir / "asr_segments.json", raw_segments)
    write_json(output_dir / "diarization.json", turns)
    write_json(output_dir / "speaker_words.json", aligned)
    write_json(output_dir / "segments.json", rows)
    predicted_overlaps = detect_overlap_regions(
        normalize_turns(turns, duration=audio_seconds),
        duration=audio_seconds,
        min_duration=0.10,
        padding=0.08,
        merge_gap=0.12,
    )
    hypothesis_streams = _streams_from_aligned_words(aligned)
    hypothesis_spans = _spans_from_aligned_words(aligned)
    result = _evaluate_speaker_streams(
        method="latest_route1_mix_then_align",
        reference=reference,
        hypothesis_streams=hypothesis_streams,
        hypothesis_spans=hypothesis_spans,
        ordinary_hypothesis="".join(
            str(word.get("text") or "") for word in words
        ),
        predicted_overlaps=predicted_overlaps,
        duration=audio_seconds,
        runtime={
            "asr_seconds": round(asr_seconds, 3),
            "diarization_seconds": round(
                float(diary_meta.get("elapsed_seconds", 0.0)),
                3,
            ),
        },
        extra={
            "audio": audio_meta,
            "num_speakers_requested": num_speakers,
            "asr": asr_meta,
            "diarization": diary_meta,
            "uncertain_word_count": sum(
                bool(word.get("speaker_uncertain")) for word in aligned
            ),
            "word_count": len(aligned),
            "gss_windows": 0,
            "gss_failures": 0,
            "hypothesis_streams": hypothesis_streams,
        },
    )
    write_json(metrics_path, result)
    return result


def _gss_command(
    *,
    audio_path: Path,
    textgrid_path: Path,
    output_dir: Path,
    duration: float,
    num_speakers: int,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "scripts.run_alimeeting_gss",
        "--audio",
        str(audio_path),
        "--textgrid",
        str(textgrid_path),
        "--out",
        str(output_dir),
        "--start",
        "0",
        "--end",
        str(duration),
        "--diarization",
        "auto",
        "--num-speakers",
        str(num_speakers),
        "--segmentation-model",
        str(DEFAULT_SEGMENTATION_MODEL),
        "--embedding-model",
        str(DEFAULT_EMBEDDING_MODEL),
        "--gss-context",
        "1.5",
        "--gss-iterations",
        "20",
        "--device",
        "cuda",
        "--use-itn",
    ]


def _run_gss_method(
    *,
    audio_path: Path,
    textgrid_path: Path,
    output_dir: Path,
    duration_limit: float,
    num_speakers: int,
    resume: bool,
) -> dict[str, Any]:
    metrics_path = output_dir / "metrics.json"
    if resume and metrics_path.is_file():
        return _read_json(metrics_path)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_dir.parent / f"{output_dir.name}.log"
    command = _gss_command(
        audio_path=audio_path,
        textgrid_path=textgrid_path,
        output_dir=output_dir,
        duration=duration_limit,
        num_speakers=num_speakers,
    )
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"GSS 方法失败，返回码 {completed.returncode}；日志：{log_path}"
        )
    return _read_json(metrics_path)


def _collect_gss_hypothesis(
    run_dir: Path,
) -> tuple[dict[str, str], dict[str, list[TokenSpan]], str]:
    text_path = run_dir / "hypothesis.json"
    streams = _read_json(text_path)
    spans: dict[str, list[TokenSpan]] = {}
    words = []
    for speaker in streams:
        payload = _read_json(run_dir / "asr" / f"{speaker}.json")
        words.extend(payload.get("words", []))
        spans[speaker] = [
            span
            for word in payload.get("words", [])
            for span in char_spans(
                str(word["text"]),
                float(word["start"]),
                float(word["end"]),
            )
        ]
    ordinary = "".join(
        str(word.get("text") or "")
        for word in sorted(
            words,
            key=lambda word: (
                float(word["start"]),
                float(word["end"]),
            ),
        )
    )
    return streams, spans, ordinary


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    methods = sorted({record["method"] for record in records})
    summary: dict[str, Any] = {
        "meeting_count": len({record["meeting"] for record in records}),
        "audio_seconds": round(
            sum(record["duration_seconds"] for record in records) / len(methods),
            3,
        ),
        "methods": {},
    }
    for method in methods:
        rows = [record for record in records if record["method"] == method]
        ordinary_errors = sum(row["ordinary_cer"]["errors"] for row in rows)
        ordinary_chars = sum(
            row["ordinary_cer"]["reference_characters"] for row in rows
        )
        cpcer_errors = sum(row["cpcer"]["errors"] for row in rows)
        cpcer_chars = sum(
            row["cpcer"]["reference_characters"] for row in rows
        )
        overlap_chars = sum(
            row["overlap_cer"]["reference_characters"] for row in rows
        )
        overlap_errors = sum(row["overlap_cer"]["errors"] for row in rows)
        non_overlap_chars = sum(
            row["non_overlap_cer"]["reference_characters"] for row in rows
        )
        non_overlap_errors = sum(
            row["non_overlap_cer"]["errors"] for row in rows
        )
        tp = sum(
            row["overlap_detection"]["true_positive_frames"] for row in rows
        )
        hyp_frames = sum(
            row["overlap_detection"]["hypothesis_overlap_frames"]
            for row in rows
        )
        ref_frames = sum(
            row["overlap_detection"]["reference_overlap_frames"]
            for row in rows
        )
        union_frames = sum(
            row["overlap_detection"]["union_frames"] for row in rows
        )
        precision = tp / hyp_frames if hyp_frames else 0.0
        recall = tp / ref_frames if ref_frames else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        total_audio = sum(row["duration_seconds"] for row in rows)
        total_elapsed = sum(
            float(row["runtime"].get("asr_seconds", 0.0))
            + float(row["runtime"].get("diarization_seconds", 0.0))
            + float(row["runtime"].get("gss_seconds", 0.0))
            + float(row["runtime"].get("overlap_detector_seconds", 0.0))
            for row in rows
        )
        def macro(path: str, key: str) -> float | None:
            values = [
                float(row[path][key])
                for row in rows
                if row[path].get(key) is not None
            ]
            return sum(values) / len(values) if values else None

        uncertain_words = sum(
            int(row["extra"].get("uncertain_word_count", 0))
            for row in rows
        )
        total_words = sum(
            int(row["extra"].get("word_count", 0))
            for row in rows
        )
        summary["methods"][method] = {
            "ordinary_cer": (
                ordinary_errors / ordinary_chars if ordinary_chars else None
            ),
            "ordinary_errors": ordinary_errors,
            "ordinary_reference_characters": ordinary_chars,
            "cpcer": cpcer_errors / cpcer_chars if cpcer_chars else None,
            "cpcer_errors": cpcer_errors,
            "cpcer_reference_characters": cpcer_chars,
            "overlap_cer": (
                overlap_errors / overlap_chars if overlap_chars else None
            ),
            "overlap_errors": overlap_errors,
            "overlap_reference_characters": overlap_chars,
            "non_overlap_cer": (
                non_overlap_errors / non_overlap_chars
                if non_overlap_chars
                else None
            ),
            "non_overlap_errors": non_overlap_errors,
            "non_overlap_reference_characters": non_overlap_chars,
            "macro_ordinary_cer": macro("ordinary_cer", "cer"),
            "macro_cpcer": macro("cpcer", "cpcer"),
            "macro_overlap_cer": macro("overlap_cer", "cer"),
            "macro_non_overlap_cer": macro("non_overlap_cer", "cer"),
            "macro_overlap_f1": macro("overlap_detection", "f1"),
            "overlap_detection": {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "iou": tp / union_frames if union_frames else None,
                "true_positive_frames": tp,
                "hypothesis_overlap_frames": hyp_frames,
                "reference_overlap_frames": ref_frames,
            },
            "runtime": {
                "elapsed_seconds": round(total_elapsed, 3),
                "rtf": total_elapsed / total_audio if total_audio else None,
            },
            "uncertain_words": uncertain_words,
            "word_count": total_words,
            "uncertain_word_ratio": (
                uncertain_words / total_words if total_words else None
            ),
            "gss_windows": sum(
                int(row["extra"].get("gss_windows", 0)) for row in rows
            ),
            "gss_failures": sum(
                int(row["extra"].get("gss_failures", 0)) for row in rows
            ),
        }
    return summary


def _rate(value: Any) -> str:
    return "N/A" if value is None else f"{100 * float(value):.2f}%"


def _write_report(
    path: Path,
    *,
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    duration_limit: float,
) -> None:
    baseline = summary["methods"]["latest_route1_mix_then_align"]
    gss = summary["methods"]["alimeeting_overlap_gss_sensevoice_cpcer"]
    lines = [
        "# AliMeeting 两种方法 ASR 与重叠检测对比",
        "",
        f"评测范围：AliMeeting Eval 全部 {summary['meeting_count']} 场，"
        f"每场固定前 {duration_limit:.0f} 秒，共 "
        f"{summary['audio_seconds'] / 60:.1f} 分钟。",
        "",
        "两种方法使用相同的中文 CAM++ 声纹模型、已知参会人数、"
        "SenseVoiceSmall、ITN 设置和 TextGrid 参考。最新分支方法不调用摘要 API。",
        "",
        "## 总结果",
        "",
        "| 方法 | 普通 CER | cpCER | 真实重叠区 CER | 非重叠区 CER | "
        "重叠 Precision | Recall | F1 | IoU | RTF |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, row in (
        ("最新分支：混音识别后归属", baseline),
        ("全自动：GSS 后逐人识别", gss),
    ):
        overlap = row["overlap_detection"]
        lines.append(
            f"| {label} | {_rate(row['ordinary_cer'])} | "
            f"{_rate(row['cpcer'])} | {_rate(row['overlap_cer'])} | "
            f"{_rate(row['non_overlap_cer'])} | "
            f"{_rate(overlap['precision'])} | {_rate(overlap['recall'])} | "
            f"{_rate(overlap['f1'])} | {_rate(overlap['iou'])} | "
            f"{row['runtime']['rtf']:.3f} |"
        )
    lines.extend(
        [
            "",
            "### 场级宏平均",
            "",
            "| 方法 | 普通 CER | cpCER | 真实重叠区 CER | 非重叠区 CER | "
            "重叠 F1 | 未知归属词比例 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, row in (
        ("最新分支：混音识别后归属", baseline),
        ("全自动：GSS 后逐人识别", gss),
    ):
        lines.append(
            f"| {label} | {_rate(row['macro_ordinary_cer'])} | "
            f"{_rate(row['macro_cpcer'])} | {_rate(row['macro_overlap_cer'])} | "
            f"{_rate(row['macro_non_overlap_cer'])} | "
            f"{_rate(row['macro_overlap_f1'])} | "
            f"{_rate(row['uncertain_word_ratio'])} |"
        )
    lines.extend(
        [
            "",
            "## 逐场结果",
            "",
            "| 会议 | 方法 | 普通 CER | cpCER | 重叠 CER | 重叠 F1 | "
            "未知词比例 | GSS 窗口/失败 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for record in sorted(records, key=lambda row: (row["meeting"], row["method"])):
        label = (
            "最新分支"
            if record["method"] == "latest_route1_mix_then_align"
            else "GSS 全自动"
        )
        lines.append(
            f"| {record['meeting']} | {label} | "
            f"{_rate(record['ordinary_cer']['cer'])} | "
            f"{_rate(record['cpcer']['cpcer'])} | "
            f"{_rate(record['overlap_cer']['cer'])} | "
            f"{_rate(record['overlap_detection']['f1'])} | "
            f"{_rate(record['extra'].get('uncertain_word_count', 0) / max(record['extra'].get('word_count', 0), 1))} | "
            f"{record['extra'].get('gss_windows', '—')}/"
            f"{record['extra'].get('gss_failures', '—')} |"
        )
    lines.extend(
        [
            "",
            "## 解释口径",
            "",
            "普通 CER 按时间顺序拼接所有识别文本，不利用说话人排列。",
            "cpCER 对匿名说话人标签做全局最优匹配；最新分支产生的归属未知词"
            "保留为 `UNKNOWN` 流，GSS 的失败或空流也保留，不删除错误。",
            "重叠区间 CER 一律按 TextGrid 的真实重叠区间筛选字符，"
            "不使用各方法自己检测到的区间，避免循环评测。",
            "最新分支本身没有独立重叠检测器；其重叠检测结果由最终日志轮次"
            "相交得到。GSS 方法使用 pyannote 原始 powerset 类别。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=(
            WORKSPACE_ROOT
            / "data"
            / "raw"
            / "alimeeting_eval"
            / "Eval_Ali"
            / "Eval_Ali_far"
        ),
    )
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--meeting",
        action="append",
        default=[],
        help="只评测指定会议 ID，可重复传入。",
    )
    parser.add_argument("--max-meetings", type=int)
    parser.add_argument("--asr-model", default="sensevoice-small")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    _prepare_output(args.out, args.resume)
    audio_dir = args.eval_root / "audio_dir"
    textgrid_dir = args.eval_root / "textgrid_dir"
    meetings = []
    for audio_path in sorted(audio_dir.glob("*.wav")):
        name = audio_path.name.split("_MS", 1)[0]
        if args.meeting and name not in args.meeting:
            continue
        textgrid_path = textgrid_dir / f"{name}.TextGrid"
        if textgrid_path.is_file():
            meetings.append((name, audio_path, textgrid_path))
    if args.max_meetings is not None:
        meetings = meetings[: args.max_meetings]
    if not meetings:
        raise FileNotFoundError(f"没有找到可评测会议：{args.eval_root}")

    model = load_model(args.asr_model, args.device)
    asr_info = model_info(model)
    records: list[dict[str, Any]] = []
    for index, (name, audio_path, textgrid_path) in enumerate(meetings, 1):
        print(f"[{index}/{len(meetings)}] {name}：最新分支基线", flush=True)
        baseline_run = args.out / "latest_route1" / name
        baseline = _run_latest_route1(
            audio_path=audio_path,
            textgrid_path=textgrid_path,
            output_dir=baseline_run,
            duration_limit=args.duration,
            model=model,
            asr_meta=asr_info,
            resume=args.resume,
        )
        records.append({"meeting": name, **baseline})
        write_json(args.out / "partial_records.json", records)

    del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    for index, (name, audio_path, textgrid_path) in enumerate(meetings, 1):
        print(f"[{index}/{len(meetings)}] {name}：GSS 全自动", flush=True)
        duration = min(
            args.duration,
            sf.info(str(audio_path)).duration,
        )
        gss_dir = args.out / "gss_auto" / name
        gss_metrics = _run_gss_method(
            audio_path=audio_path,
            textgrid_path=textgrid_path,
            output_dir=gss_dir,
            duration_limit=duration,
            num_speakers=gold_speaker_count(
                clip_intervals(
                    parse_textgrid(textgrid_path),
                    start=0.0,
                    end=duration,
                )
            ),
            resume=args.resume,
        )
        reference_intervals = clip_intervals(
            parse_textgrid(textgrid_path),
            start=0.0,
            end=duration,
        )
        reference = _reference_package(reference_intervals)
        hyp_streams, hyp_spans, ordinary_hypothesis = _collect_gss_hypothesis(
            gss_dir
        )
        gss_run = _read_json(gss_dir / "run.json")
        predicted = [
            OverlapRegion(
                row["start"],
                row["end"],
                tuple(row["speakers"]),
            )
            for row in _read_json(gss_dir / "overlap_regions.json")
        ]
        gss_record = _evaluate_speaker_streams(
            method="alimeeting_overlap_gss_sensevoice_cpcer",
            reference=reference,
            hypothesis_streams=hyp_streams,
            hypothesis_spans=hyp_spans,
            ordinary_hypothesis=ordinary_hypothesis,
            predicted_overlaps=predicted,
            duration=duration,
            runtime={
                "asr_seconds": gss_metrics["timing"]["asr_seconds"],
                "diarization_seconds": gss_run
                .get("diarization", {})
                .get("elapsed_seconds", 0.0),
                "gss_seconds": gss_metrics["timing"]["gss_seconds"],
                "overlap_detector_seconds": gss_run
                .get("diarization", {})
                .get("overlap_detector", {})
                .get("elapsed_seconds", 0.0),
            },
            extra={
                "gss_failures": gss_metrics["gss"]["failures"],
                "gss_windows": gss_metrics["gss"]["windows_processed"],
                "uncertain_word_count": 0,
                "word_count": sum(
                    len(_read_json(path).get("words", []))
                    for path in (gss_dir / "asr").glob("*.json")
                ),
                "hypothesis_streams": hyp_streams,
            },
        )
        write_json(gss_dir / "comparison_metrics.json", gss_record)
        records.append({"meeting": name, **gss_record})
        write_json(args.out / "partial_records.json", records)

    summary = _summarize(records)
    write_json(args.out / "all_records.json", records)
    write_json(args.out / "summary.json", summary)
    _write_report(
        args.out / "report.md",
        summary=summary,
        records=records,
        duration_limit=args.duration,
    )
    print(
        f"完成：{summary['meeting_count']} 场，"
        f"{summary['audio_seconds'] / 60:.1f} 分钟；"
        f"报告={args.out.resolve() / 'report.md'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
