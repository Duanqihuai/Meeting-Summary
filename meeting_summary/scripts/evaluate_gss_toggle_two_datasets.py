"""Full-coverage paired ASR/overlap evaluation for the Route-1 GSS toggle."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf

from common.asr import load_model, model_info, transcribe_words
from common.core import write_json
from common.diarization import attribute_words, diarize, group_words
from overlap_gss.activity import (
    OverlapRegion,
    detect_overlap_regions,
    normalize_turns,
)
from overlap_gss.alimeeting import (
    TextInterval,
    clip_intervals,
    gold_speaker_count,
    parse_textgrid,
    reference_turns,
)
from overlap_gss.cpcer import TokenSpan, char_spans, edit_distance
from overlap_gss.pipeline import (
    DEFAULT_SEGMENTATION_MODEL,
    _read_audio_slice,
    overlap_detection_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent.parent
ALI_ROOT = (
    WORKSPACE_ROOT
    / "data"
    / "raw"
    / "alimeeting_eval"
    / "Eval_Ali"
    / "Eval_Ali_far"
)
AMI_CHANNEL_ROOT = PROJECT_ROOT / "data" / "raw" / "ami_mdm"
AMI_ANNOTATIONS = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ami_annotations"
    / "ami_public_manual_1.6.2.zip"
)
AMI_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed" / "ami_mdm_test"
AMI_EMBEDDING = (
    PROJECT_ROOT / "models" / "diarization" / "nemo_en_titanet_small.onnx"
)
ALI_EMBEDDING = (
    WORKSPACE_ROOT
    / "models"
    / "sherpa"
    / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)


@dataclass(frozen=True)
class MeetingSpec:
    dataset: str
    meeting: str
    audio: Path
    textgrid: Path
    language: str
    unit: str
    embedding_model: Path
    num_speakers: int
    duration: float


def _prepare_output(path: Path, resume: bool) -> None:
    if path.exists() and any(path.iterdir()) and not resume:
        raise FileExistsError(f"输出目录非空：{path.resolve()}；续跑请加 --resume")
    path.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _combine_ami_channels(meeting: str) -> Path:
    """Build a genuine 8-channel AMI Array1 WAV from the eight sync files."""
    source_dir = AMI_CHANNEL_ROOT / meeting
    channels = [
        source_dir / f"{meeting}.Array1-{index:02d}.wav"
        for index in range(1, 9)
    ]
    for path in channels:
        if not path.is_file():
            raise FileNotFoundError(path)
    infos = [sf.info(str(path)) for path in channels]
    if len({(info.samplerate, info.frames, info.channels) for info in infos}) != 1:
        raise ValueError(f"{meeting} 八个 AMI Array1 通道不同步")
    if infos[0].channels != 1:
        raise ValueError("AMI Array1 单通道源文件格式不符合预期")

    AMI_PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    target = AMI_PROCESSED_ROOT / f"{meeting}.Array1-8ch.wav"
    if target.is_file() and sf.info(str(target)).frames == infos[0].frames:
        return target
    part = target.with_suffix(".wav.part")
    block = 16000
    with sf.SoundFile(
        str(part),
        mode="w",
        samplerate=infos[0].samplerate,
        channels=8,
        subtype="PCM_16",
        format="WAV",
    ) as output:
        streams = [sf.SoundFile(str(path)) for path in channels]
        try:
            while True:
                rows = [stream.read(block, dtype="float32") for stream in streams]
                count = max((len(row) for row in rows), default=0)
                if count == 0:
                    break
                if any(len(row) != count for row in rows):
                    raise ValueError(f"{meeting} 通道读取长度不一致")
                output.write(np.stack(rows, axis=1))
        finally:
            for stream in streams:
                stream.close()
    part.replace(target)
    return target


def _ami_text(level: ET.Element) -> str:
    return "".join(level.itertext()).strip()


def _build_ami_textgrid(meeting: str, duration: float) -> Path:
    """Convert official AMI words XML into a long-form TextGrid."""
    AMI_PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    target = AMI_PROCESSED_ROOT / f"{meeting}.words.TextGrid"
    if target.is_file():
        return target
    by_speaker: dict[str, list[tuple[float, float, str]]] = {}
    with zipfile.ZipFile(AMI_ANNOTATIONS) as archive:
        for name in archive.namelist():
            leaf = Path(name).name
            if (
                not leaf.startswith(meeting + ".")
                or not leaf.endswith(".words.xml")
            ):
                continue
            speaker = leaf.split(".")[1]
            root = ET.fromstring(archive.read(name))
            for word in root.iter():
                if word.tag.split("}")[-1] != "w":
                    continue
                text = _ami_text(word)
                if (
                    not text
                    or word.attrib.get("punc") == "true"
                    or "starttime" not in word.attrib
                    or "endtime" not in word.attrib
                ):
                    continue
                start = max(0.0, float(word.attrib["starttime"]))
                end = min(duration, float(word.attrib["endtime"]))
                if end > start:
                    by_speaker.setdefault(speaker, []).append((start, end, text))
    if not by_speaker:
        raise ValueError(f"AMI 标注中没有找到 {meeting} 的词")

    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        "xmin = 0",
        f"xmax = {duration:.6f}",
        "tiers? <exists>",
        f"size = {len(by_speaker)}",
        "item []:",
    ]
    for tier_index, speaker in enumerate(sorted(by_speaker), 1):
        intervals = sorted(by_speaker[speaker])
        lines.extend(
            [
                f"    item [{tier_index}]:",
                '        class = "IntervalTier"',
                f'        name = "{speaker}"',
                "        xmin = 0",
                f"        xmax = {duration:.6f}",
                f"        intervals: size = {len(intervals)}",
            ]
        )
        for interval_index, (start, end, text) in enumerate(intervals, 1):
            lines.extend(
                [
                    f"        intervals [{interval_index}]:",
                    f"            xmin = {start:.6f}",
                    f"            xmax = {end:.6f}",
                    f"            text = {json.dumps(text, ensure_ascii=False)}",
                ]
            )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _ami_meetings() -> list[MeetingSpec]:
    output = []
    for meeting in ("EN2002a", "EN2002b", "EN2002c"):
        audio = _combine_ami_channels(meeting)
        duration = float(sf.info(str(audio)).duration)
        textgrid = _build_ami_textgrid(meeting, duration)
        intervals = parse_textgrid(textgrid)
        output.append(
            MeetingSpec(
                dataset="AMI",
                meeting=meeting,
                audio=audio,
                textgrid=textgrid,
                language="en",
                unit="word",
                embedding_model=AMI_EMBEDDING,
                num_speakers=gold_speaker_count(intervals),
                duration=duration,
            )
        )
    return output


def _ali_meetings() -> list[MeetingSpec]:
    output = []
    audio_dir = ALI_ROOT / "audio_dir"
    textgrid_dir = ALI_ROOT / "textgrid_dir"
    for audio in sorted(audio_dir.glob("*.wav")):
        meeting = audio.name.split("_MS", 1)[0]
        textgrid = textgrid_dir / f"{meeting}.TextGrid"
        if not textgrid.is_file():
            continue
        intervals = parse_textgrid(textgrid)
        output.append(
            MeetingSpec(
                dataset="AliMeeting",
                meeting=meeting,
                audio=audio,
                textgrid=textgrid,
                language="zh",
                unit="char",
                embedding_model=ALI_EMBEDDING,
                num_speakers=gold_speaker_count(intervals),
                duration=float(sf.info(str(audio)).duration),
            )
        )
    return output


def _word_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    normalized = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in normalized
    )
    return re.findall(r"[^\s]+", normalized)


def _char_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    return [
        char
        for char in normalized
        if not char.isspace()
        and not unicodedata.category(char).startswith("P")
    ]


def _tokens(text: str, unit: str) -> list[str]:
    return _word_tokens(text) if unit == "word" else _char_tokens(text)


def _word_spans(text: str, start: float, end: float) -> list[TokenSpan]:
    words = _word_tokens(text)
    if not words:
        return []
    if end <= start:
        return [TokenSpan(word, max(0.0, start), max(0.0, start)) for word in words]
    width = (end - start) / len(words)
    return [
        TokenSpan(word, start + index * width, start + (index + 1) * width)
        for index, word in enumerate(words)
    ]


def _token_spans(text: str, start: float, end: float, unit: str) -> list[TokenSpan]:
    return (
        _word_spans(text, start, end)
        if unit == "word"
        else char_spans(text, start, end)
    )


def _stream_text(parts: Sequence[str], unit: str) -> str:
    separator = " " if unit == "word" else ""
    return separator.join(str(part).strip() for part in parts if str(part).strip())


def _speaker_permutation_error(
    reference: Mapping[str, str],
    hypothesis: Mapping[str, str],
    *,
    unit: str,
) -> dict[str, Any]:
    ref_labels = sorted(reference)
    hyp_labels = sorted(hypothesis)
    ref_tokens = {
        label: _tokens(reference[label], unit)
        for label in ref_labels
    }
    hyp_tokens = {
        label: _tokens(hypothesis[label], unit)
        for label in hyp_labels
    }
    size = max(len(ref_labels), len(hyp_labels), 1)
    padded_refs = [ref_tokens.get(label, []) for label in ref_labels]
    padded_refs += [[] for _ in range(size - len(padded_refs))]
    padded_hyps = [hyp_tokens.get(label, []) for label in hyp_labels]
    padded_hyps += [[] for _ in range(size - len(padded_hyps))]
    cost = np.zeros((size, size), dtype=np.int64)
    for row, ref in enumerate(padded_refs):
        for column, hyp in enumerate(padded_hyps):
            cost[row, column] = edit_distance(ref, hyp)
    try:
        from scipy.optimize import linear_sum_assignment

        rows, columns = linear_sum_assignment(cost)
        assignment = sorted(zip(rows.tolist(), columns.tolist()))
    except ImportError:
        assignment = []
        best = None
        for permutation in __import__("itertools").permutations(range(size)):
            score = sum(int(cost[row, col]) for row, col in enumerate(permutation))
            if best is None or score < best:
                best = score
                assignment = list(enumerate(permutation))
    errors = sum(int(cost[row, column]) for row, column in assignment)
    mapping = {
        hyp_labels[column]: ref_labels[row]
        for row, column in assignment
        if row < len(ref_labels) and column < len(hyp_labels)
    }
    denominator = sum(len(tokens) for tokens in ref_tokens.values())
    return {
        "error_rate": errors / denominator if denominator else None,
        "errors": errors,
        "reference_tokens": denominator,
        "speaker_mapping": mapping,
        "hypothesis_tokens": sum(
            len(tokens) for tokens in hyp_tokens.values()
        ),
    }


def _ordinary_error(reference: str, hypothesis: str, unit: str) -> dict[str, Any]:
    ref = _tokens(reference, unit)
    hyp = _tokens(hypothesis, unit)
    errors = edit_distance(ref, hyp)
    return {
        "error_rate": errors / len(ref) if ref else None,
        "errors": errors,
        "reference_tokens": len(ref),
        "hypothesis_tokens": len(hyp),
    }


def _chronological_reference(intervals: Sequence[TextInterval]) -> str:
    return " ".join(
        item.text.strip()
        for item in sorted(
            intervals,
            key=lambda item: (item.start, item.end, item.tier),
        )
        if item.text.strip()
    )


def _reference_streams(
    intervals: Sequence[TextInterval],
    *,
    unit: str,
) -> dict[str, str]:
    grouped: dict[str, list[TextInterval]] = {}
    for item in intervals:
        if item.text.strip():
            grouped.setdefault(item.tier, []).append(item)
    return {
        speaker: _stream_text(
            [
                item.text.strip()
                for item in sorted(rows, key=lambda row: (row.start, row.end))
            ],
            unit,
        )
        for speaker, rows in sorted(grouped.items())
    }


def _streams_from_aligned_words(
    words: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, list[TokenSpan]], str]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for word in words:
        grouped.setdefault(str(word.get("speaker") or "UNKNOWN"), []).append(word)
    streams = {
        speaker: _stream_text(
            [str(word.get("text") or "") for word in rows],
            "word",
        )
        for speaker, rows in sorted(grouped.items())
    }
    return streams, {}, _stream_text(
        [str(word.get("text") or "") for word in words],
        "word",
    )


def _evaluate(
    *,
    meeting: MeetingSpec,
    method: str,
    intervals: Sequence[TextInterval],
    hypothesis_streams: Mapping[str, str],
    ordinary_hypothesis: str,
    predicted_overlaps: Sequence[OverlapRegion],
    start: float,
    end: float,
    runtime: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    duration = end - start
    turns = reference_turns(intervals)
    reference_overlaps = detect_overlap_regions(
        turns,
        duration=duration,
        min_duration=0.10,
        padding=0.08,
        merge_gap=0.12,
    )
    reference = _reference_streams(intervals, unit=meeting.unit)
    cp = _speaker_permutation_error(
        reference,
        hypothesis_streams,
        unit=meeting.unit,
    )
    ordinary = _ordinary_error(
        _chronological_reference(intervals),
        ordinary_hypothesis,
        meeting.unit,
    )
    detection = overlap_detection_metrics(predicted_overlaps, reference_overlaps)
    return {
        "dataset": meeting.dataset,
        "meeting": meeting.meeting,
        "method": method,
        "unit": meeting.unit,
        "start": round(start, 3),
        "end": round(end, 3),
        "duration_seconds": round(duration, 3),
        "ordinary_error": ordinary,
        "cp_error": cp,
        "overlap_detection": detection,
        "runtime": dict(runtime),
        "extra": dict(extra or {}),
    }


def _baseline_chunk(
    *,
    model,
    meeting: MeetingSpec,
    start: float,
    end: float,
    chunk_dir: Path,
) -> dict[str, Any]:
    audio, sample_rate, _, _, _ = _read_audio_slice(
        meeting.audio,
        start=start,
        end=end,
    )
    mono = np.mean(audio, axis=0, dtype=np.float32)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    mono_path = chunk_dir / "mono.wav"
    sf.write(mono_path, mono, sample_rate, subtype="PCM_16")
    began = time.perf_counter()
    words, segments, actual_duration = transcribe_words(
        model,
        mono_path,
        meeting.language,
        use_itn=True,
    )
    asr_seconds = time.perf_counter() - began
    turns, diary = diarize(
        mono_path,
        DEFAULT_SEGMENTATION_MODEL,
        meeting.embedding_model,
        num_speakers=meeting.num_speakers,
        threshold=0.5,
        threads=4,
    )
    aligned = attribute_words(words, turns)
    grouped = group_words(aligned)
    write_json(chunk_dir / "asr_words.json", words)
    write_json(chunk_dir / "asr_segments.json", segments)
    write_json(chunk_dir / "diarization.json", turns)
    write_json(chunk_dir / "speaker_words.json", aligned)
    write_json(chunk_dir / "segments.json", grouped)

    hypothesis_streams: dict[str, list[str]] = {}
    for word in aligned:
        speaker = str(word.get("speaker") or "UNKNOWN")
        hypothesis_streams.setdefault(speaker, []).append(
            str(word.get("text") or "")
        )
    stream_texts = {
        speaker: _stream_text(parts, meeting.unit)
        for speaker, parts in sorted(hypothesis_streams.items())
    }
    ordinary = _stream_text(
        [str(word.get("text") or "") for word in words],
        meeting.unit,
    )
    intervals = clip_intervals(
        parse_textgrid(meeting.textgrid),
        start=start,
        end=start + actual_duration,
    )
    predicted = detect_overlap_regions(
        normalize_turns(turns, duration=actual_duration),
        duration=actual_duration,
        min_duration=0.10,
        padding=0.08,
        merge_gap=0.12,
    )
    return _evaluate(
        meeting=meeting,
        method="latest_route1",
        intervals=intervals,
        hypothesis_streams=stream_texts,
        ordinary_hypothesis=ordinary,
        predicted_overlaps=predicted,
        start=start,
        end=start + actual_duration,
        runtime={
            "asr_seconds": round(asr_seconds, 3),
            "diarization_seconds": round(
                float(diary.get("elapsed_seconds") or 0.0),
                3,
            ),
        },
        extra={
            "uncertain_words": sum(
                bool(word.get("speaker_uncertain")) for word in aligned
            ),
            "word_count": len(aligned),
            "num_speakers_detected": len({turn["speaker"] for turn in turns}),
        },
    )


def _gss_chunk(
    *,
    meeting: MeetingSpec,
    start: float,
    end: float,
    run_dir: Path,
    resume: bool,
) -> dict[str, Any]:
    metrics_path = run_dir / "metrics.json"
    if resume and metrics_path.is_file():
        return _evaluate_gss_output(
            meeting=meeting,
            run_dir=run_dir,
            start=start,
            end=end,
        )
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.run_alimeeting_gss",
        "--audio",
        str(meeting.audio),
        "--textgrid",
        str(meeting.textgrid),
        "--out",
        str(run_dir),
        "--start",
        str(start),
        "--end",
        str(end),
        "--diarization",
        "auto",
        "--num-speakers",
        str(meeting.num_speakers),
        "--segmentation-model",
        str(DEFAULT_SEGMENTATION_MODEL),
        "--embedding-model",
        str(meeting.embedding_model),
        "--language",
        meeting.language,
        "--device",
        "cuda",
        "--gss-context",
        "1.5",
        "--gss-iterations",
        "20",
        "--no-save-gss-window-audio",
        "--use-itn",
    ]
    log_path = run_dir.parent / f"{run_dir.name}.log"
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"GSS 失败：{log_path}")
    return _evaluate_gss_output(
        meeting=meeting,
        run_dir=run_dir,
        start=start,
        end=end,
    )


def _evaluate_gss_output(
    *,
    meeting: MeetingSpec,
    run_dir: Path,
    start: float,
    end: float,
) -> dict[str, Any]:
    metrics = _read_json(run_dir / "metrics.json")
    run = _read_json(run_dir / "run.json")
    hypothesis = _read_json(run_dir / "hypothesis.json")
    predicted_rows = _read_json(run_dir / "overlap_regions.json")
    predicted = [
        OverlapRegion(
            float(row["start"]),
            float(row["end"]),
            tuple(row["speakers"]),
        )
        for row in predicted_rows
    ]
    words = []
    for path in sorted((run_dir / "asr").glob("*.json")):
        payload = _read_json(path)
        words.extend(payload.get("words") or [])
    words.sort(
        key=lambda word: (float(word["start"]), float(word["end"]))
    )
    ordinary = _stream_text(
        [str(word.get("text") or "") for word in words],
        meeting.unit,
    )
    actual_duration = float(
        run.get("audio", {}).get("slice_duration_seconds")
        or (end - start)
    )
    intervals = clip_intervals(
        parse_textgrid(meeting.textgrid),
        start=start,
        end=start + actual_duration,
    )
    return _evaluate(
        meeting=meeting,
        method="gss_auto",
        intervals=intervals,
        hypothesis_streams={
            str(speaker): str(text)
            for speaker, text in hypothesis.items()
        },
        ordinary_hypothesis=ordinary,
        predicted_overlaps=predicted,
        start=start,
        end=start + actual_duration,
        runtime={
            "asr_seconds": metrics["timing"]["asr_seconds"],
            "diarization_seconds": run.get("diarization", {}).get(
                "elapsed_seconds",
                0.0,
            ),
            "gss_seconds": metrics["timing"]["gss_seconds"],
            "overlap_detector_seconds": run.get("diarization", {})
            .get("overlap_detector", {})
            .get("elapsed_seconds", 0.0),
        },
        extra={
            "gss_windows": metrics["gss"]["windows_processed"],
            "gss_failures": metrics["gss"]["failures"],
            "num_speakers_detected": len(meeting_speakers(run)),
        },
    )


def meeting_speakers(run: Mapping[str, Any]) -> list[str]:
    speakers = run.get("speakers") or []
    return [str(speaker) for speaker in speakers]


def _chunk_ranges(duration: float, chunk_seconds: float):
    start = 0.0
    while start < duration - 0.01:
        end = min(duration, start + chunk_seconds)
        yield round(start, 3), round(end, 3)
        start = end


def _aggregate(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    output: dict[str, Any] = {"datasets": {}}
    for dataset in sorted({record["dataset"] for record in records}):
        dataset_records = [
            record for record in records if record["dataset"] == dataset
        ]
        output["datasets"][dataset] = {}
        for method in sorted({record["method"] for record in dataset_records}):
            rows = [
                record
                for record in dataset_records
                if record["method"] == method
            ]
            ordinary_errors = sum(
                row["ordinary_error"]["errors"] for row in rows
            )
            ordinary_tokens = sum(
                row["ordinary_error"]["reference_tokens"] for row in rows
            )
            cp_errors = sum(row["cp_error"]["errors"] for row in rows)
            cp_tokens = sum(
                row["cp_error"]["reference_tokens"] for row in rows
            )
            tp = sum(
                row["overlap_detection"].get("true_positive_frames", 0)
                for row in rows
            )
            hyp_frames = sum(
                row["overlap_detection"].get("hypothesis_overlap_frames", 0)
                for row in rows
            )
            ref_frames = sum(
                row["overlap_detection"].get("reference_overlap_frames", 0)
                for row in rows
            )
            union = sum(
                row["overlap_detection"].get("union_frames", 0)
                for row in rows
            )
            precision = tp / hyp_frames if hyp_frames else 0.0
            recall = tp / ref_frames if ref_frames else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            elapsed = sum(
                float(value)
                for row in rows
                for key, value in row["runtime"].items()
                if key.endswith("_seconds")
            )
            duration = sum(row["duration_seconds"] for row in rows)
            output["datasets"][dataset][method] = {
                "unit": rows[0]["unit"],
                "chunks": len(rows),
                "audio_seconds": round(duration, 3),
                "ordinary_errors": ordinary_errors,
                "reference_tokens": ordinary_tokens,
                "ordinary_error_rate": (
                    ordinary_errors / ordinary_tokens
                    if ordinary_tokens
                    else None
                ),
                "cp_errors": cp_errors,
                "cp_reference_tokens": cp_tokens,
                "cp_error_rate": cp_errors / cp_tokens if cp_tokens else None,
                "overlap_detection": {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "iou": tp / union if union else None,
                    "true_positive_frames": tp,
                    "hypothesis_overlap_frames": hyp_frames,
                    "reference_overlap_frames": ref_frames,
                },
                "runtime": {
                    "elapsed_seconds": round(elapsed, 3),
                    "rtf": elapsed / duration if duration else None,
                },
                "gss_windows": sum(
                    int(row["extra"].get("gss_windows", 0)) for row in rows
                ),
                "gss_failures": sum(
                    int(row["extra"].get("gss_failures", 0)) for row in rows
                ),
            }
    return output


def _rate(value: Any) -> str:
    return "N/A" if value is None else f"{100 * float(value):.2f}%"


def _write_report(
    path: Path,
    *,
    summary: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    chunk_seconds: float,
) -> None:
    lines = [
        "# 01 级联处理：GSS 全自动开关双数据集全量测试",
        "",
        "## 测试范围",
        "",
        "- AMI：固定测试会议 EN2002a、EN2002b、EN2002c 的完整官方",
        "  Array1 八麦克风录音。",
        "- AliMeeting：Eval 全部 8 场完整远场 8 通道会议。",
        f"- 为控制内存，完整音频按连续 {chunk_seconds / 60:.0f} 分钟分块，",
        "  所有时间区间恰好覆盖一次；分块只影响运行方式，不删样本。",
        "- GSS 关闭：原始 01 方法，单声道混音 ASR 后再做日志和词归属。",
        "- GSS 打开：自动日志 + powerset 重叠检测 + GSS + 逐人 ASR。",
        "- 两边均不调用摘要 API；实验变量仅限 01 语音前端。",
        "- TextGrid/AMI 标注只用于指标计算，不进入任何一侧系统输入。",
        "",
        "## 汇总",
        "",
        "| 数据集 | 方法 | 普通错误率 | cp 错误率 | 重叠 Precision | "
        "Recall | F1 | IoU | RTF | GSS 失败 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "latest_route1": "GSS 关闭",
        "gss_auto": "GSS 打开",
    }
    for dataset, methods in summary["datasets"].items():
        for method in ("latest_route1", "gss_auto"):
            row = methods.get(method)
            if not row:
                continue
            overlap = row["overlap_detection"]
            lines.append(
                f"| {dataset} | {labels[method]} | "
                f"{_rate(row['ordinary_error_rate'])} | "
                f"{_rate(row['cp_error_rate'])} | "
                f"{_rate(overlap['precision'])} | "
                f"{_rate(overlap['recall'])} | {_rate(overlap['f1'])} | "
                f"{_rate(overlap['iou'])} | {row['runtime']['rtf']:.4f} | "
                f"{row['gss_failures']}/{row['gss_windows']} |"
            )
    lines.extend(
        [
            "",
            "普通错误率在 AMI 是 WER，在 AliMeeting 是 CER；"
            "cp 指标在 AMI 是 cpWER，在 AliMeeting 是 cpCER。",
            "",
            "逐会议结果保存在 `per_meeting.md`；逐分块原始结果保存在",
            "`all_records.json`。",
            "",
            "## 边界",
            "",
            "- 这不是 AMI 全部 100 小时训练集；是全量运行事先固定的",
            "  EN2002a/b/c 三场 AMI test 会议。",
            "- 这是 AliMeeting Eval 全部 8 场，不是 train/dev。",
            "- 不包含摘要质量；摘要模型和网络波动被排除在变量之外。",
            "- cpWER/cpCER 在连续分块内分别做 speaker permutation，",
            "  未把不同分块的匿名标签强行视为同一身份。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")

    per_meeting: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for record in records:
        per_meeting.setdefault(
            (record["dataset"], record["meeting"], record["method"]),
            [],
        ).append(record)
    table = [
        "# 逐会议结果",
        "",
        "| 数据集 | 会议 | 方法 | 普通错误率 | cp 错误率 | 重叠 F1 |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for (dataset, meeting, method), rows in sorted(per_meeting.items()):
        ordinary_e = sum(row["ordinary_error"]["errors"] for row in rows)
        ordinary_n = sum(
            row["ordinary_error"]["reference_tokens"] for row in rows
        )
        cp_e = sum(row["cp_error"]["errors"] for row in rows)
        cp_n = sum(row["cp_error"]["reference_tokens"] for row in rows)
        tp = sum(
            row["overlap_detection"]["true_positive_frames"] for row in rows
        )
        hp = sum(
            row["overlap_detection"]["hypothesis_overlap_frames"] for row in rows
        )
        rp = sum(
            row["overlap_detection"]["reference_overlap_frames"] for row in rows
        )
        precision = tp / hp if hp else 0.0
        recall = tp / rp if rp else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        table.append(
            f"| {dataset} | {meeting} | {labels[method]} | "
            f"{_rate(ordinary_e / ordinary_n if ordinary_n else None)} | "
            f"{_rate(cp_e / cp_n if cp_n else None)} | {_rate(f1)} |"
        )
    (path.parent / "per_meeting.md").write_text(
        "\n".join(table) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-seconds", type=float, default=900.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dataset", choices=["all", "AMI", "AliMeeting"], default="all")
    parser.add_argument("--meeting", action="append", default=[])
    parser.add_argument("--max-chunks", type=int)
    args = parser.parse_args()
    _prepare_output(args.out, args.resume)
    if args.chunk_seconds < 60:
        parser.error("--chunk-seconds 必须至少为 60")

    meetings = []
    if args.dataset in {"all", "AMI"}:
        meetings.extend(_ami_meetings())
    if args.dataset in {"all", "AliMeeting"}:
        meetings.extend(_ali_meetings())
    if args.meeting:
        meetings = [
            meeting for meeting in meetings if meeting.meeting in args.meeting
        ]
    if not meetings:
        parser.error("没有匹配的会议")
    write_json(
        args.out / "meetings.json",
        [
            {
                "dataset": meeting.dataset,
                "meeting": meeting.meeting,
                "audio": str(meeting.audio),
                "textgrid": str(meeting.textgrid),
                "language": meeting.language,
                "unit": meeting.unit,
                "num_speakers": meeting.num_speakers,
                "duration_seconds": round(meeting.duration, 3),
            }
            for meeting in meetings
        ],
    )

    model = load_model("sensevoice-small", "cuda")
    asr_info = model_info(model)
    records: list[dict[str, Any]] = []
    for meeting_index, meeting in enumerate(meetings, 1):
        ranges = list(_chunk_ranges(meeting.duration, args.chunk_seconds))
        if args.max_chunks is not None:
            ranges = ranges[: args.max_chunks]
        for chunk_index, (start, end) in enumerate(ranges, 1):
            chunk_name = f"{chunk_index:03d}_{round(start):06d}_{round(end):06d}"
            chunk_dir = (
                args.out
                / "latest_route1"
                / meeting.dataset
                / meeting.meeting
                / chunk_name
            )
            record_path = chunk_dir / "evaluation.json"
            if args.resume and record_path.is_file():
                record = _read_json(record_path)
            else:
                print(
                    f"[{meeting_index}/{len(meetings)}] "
                    f"{meeting.dataset}/{meeting.meeting} "
                    f"{start:.0f}-{end:.0f}s：GSS 关闭",
                    flush=True,
                )
                record = _baseline_chunk(
                    model=model,
                    meeting=meeting,
                    start=start,
                    end=end,
                    chunk_dir=chunk_dir,
                )
                write_json(record_path, record)
            records.append(record)
            write_json(args.out / "partial_records.json", records)
    del model
    try:
        import gc
        import torch

        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass

    for meeting_index, meeting in enumerate(meetings, 1):
        ranges = list(_chunk_ranges(meeting.duration, args.chunk_seconds))
        if args.max_chunks is not None:
            ranges = ranges[: args.max_chunks]
        for chunk_index, (start, end) in enumerate(ranges, 1):
            chunk_name = f"{chunk_index:03d}_{round(start):06d}_{round(end):06d}"
            gss_dir = (
                args.out
                / "gss_auto"
                / meeting.dataset
                / meeting.meeting
                / chunk_name
            )
            print(
                f"[{meeting_index}/{len(meetings)}] "
                f"{meeting.dataset}/{meeting.meeting} "
                f"{start:.0f}-{end:.0f}s：GSS 打开",
                flush=True,
            )
            record = _gss_chunk(
                meeting=meeting,
                start=start,
                end=end,
                run_dir=gss_dir,
                resume=args.resume,
            )
            write_json(gss_dir / "evaluation.json", record)
            records.append(record)
            write_json(args.out / "partial_records.json", records)

    summary = _aggregate(records)
    summary["asr"] = asr_info
    summary["chunk_seconds"] = args.chunk_seconds
    summary["meeting_count"] = len(meetings)
    summary["total_audio_seconds"] = round(
        sum(meeting.duration for meeting in meetings),
        3,
    )
    write_json(args.out / "all_records.json", records)
    write_json(args.out / "summary.json", summary)
    _write_report(
        args.out / "report.md",
        summary=summary,
        records=records,
        chunk_seconds=args.chunk_seconds,
    )
    print(f"完成：{args.out.resolve() / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
