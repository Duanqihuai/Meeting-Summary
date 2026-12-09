"""AliMeeting overlap detection, GSS separation, SenseVoice, and cpCER."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf

from common.asr import load_model, model_info, transcribe_words
from common.core import write_json
from overlap_gss.activity import (
    GSSWindow,
    OverlapRegion,
    SpeakerTurn,
    activity_matrix,
    activity_statistics,
    build_gss_windows,
    detect_overlap_regions,
    merge_intervals,
    normalize_turns,
    subtract_intervals,
)
from overlap_gss.alimeeting import (
    TextInterval,
    clip_intervals,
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
    normalized_text,
    region_cer,
)
from overlap_gss.gss_backend import GSSConfig, GSSSeparator
from overlap_gss.overlap_detector import (
    PowerSetOverlapConfig,
    assign_overlap_speakers,
    augment_turns_for_overlaps,
    detect_powerset_overlaps,
    merge_overlap_sets,
)


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SHERPA_ROOT = WORKSPACE_ROOT / "models" / "sherpa"
DEFAULT_SEGMENTATION_MODEL = (
    SHERPA_ROOT / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
)
DEFAULT_EMBEDDING_MODEL = (
    SHERPA_ROOT / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)
DEFAULT_OVERLAP_MODEL = (
    SHERPA_ROOT / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
)


@dataclass
class AliMeetingPipelineConfig:
    audio: Path
    textgrid: Path | None
    out: Path
    start: float = 0.0
    end: float | None = None
    diarization: str = "auto"
    num_speakers: int = -1
    segmentation_model: Path = DEFAULT_SEGMENTATION_MODEL
    embedding_model: Path = DEFAULT_EMBEDDING_MODEL
    overlap_detector_model: Path = DEFAULT_OVERLAP_MODEL
    independent_overlap_detection: bool = True
    overlap_detector_channels: int = 4
    diarization_threshold: float = 0.5
    diarization_threads: int = 4
    overlap_padding: float = 0.08
    overlap_merge_gap: float = 0.12
    min_overlap: float = 0.10
    gss_context: float = 2.0
    gss_max_window: float = 20.0
    max_gss_windows: int | None = None
    asr_model: str = "sensevoice-small"
    language: str = "zh"
    device: str = "cuda"
    use_itn: bool = False
    save_gss_window_audio: bool = True
    gss: GSSConfig = field(default_factory=GSSConfig)

    def validate(self) -> None:
        if not self.audio.is_file():
            raise FileNotFoundError(f"找不到音频：{self.audio}")
        if self.textgrid is not None and not self.textgrid.is_file():
            raise FileNotFoundError(f"找不到 TextGrid：{self.textgrid}")
        if self.diarization not in {"auto", "reference"}:
            raise ValueError("diarization 必须是 auto 或 reference。")
        if self.diarization == "reference" and self.textgrid is None:
            raise ValueError("reference 日志模式必须提供 --textgrid。")
        if self.start < 0:
            raise ValueError("start 不能为负。")
        if self.end is not None and self.end <= self.start:
            raise ValueError("end 必须大于 start。")
        if self.max_gss_windows is not None and self.max_gss_windows <= 0:
            raise ValueError("max_gss_windows 必须大于 0。")
        self.gss.validate()


def _prepare_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(
            f"输出目录非空，请使用新的实验目录：{path.resolve()}"
        )
    path.mkdir(parents=True, exist_ok=True)


def _read_audio_slice(
    path: Path,
    *,
    start: float,
    end: float | None,
) -> tuple[np.ndarray, int, float, float, dict[str, Any]]:
    info = sf.info(str(path))
    total_duration = float(info.duration)
    right = total_duration if end is None else min(float(end), total_duration)
    left = min(float(start), right)
    if right <= left:
        raise ValueError("音频切片为空。")
    first = max(0, round(left * info.samplerate))
    last = min(info.frames, round(right * info.samplerate))
    with sf.SoundFile(str(path)) as stream:
        stream.seek(first)
        samples = stream.read(
            frames=max(0, last - first),
            dtype="float32",
            always_2d=True,
        )
    audio = np.ascontiguousarray(samples.T)
    metadata = {
        "path": str(path.resolve()),
        "source_sample_rate": int(info.samplerate),
        "source_channels": int(info.channels),
        "source_format": info.format,
        "source_duration_seconds": round(total_duration, 3),
        "slice_start_seconds": round(left, 3),
        "slice_end_seconds": round(right, 3),
        "slice_duration_seconds": round(right - left, 3),
        "slice_samples": int(audio.shape[1]),
    }
    return audio, int(info.samplerate), left, right, metadata


def _run_sherpa_diarization(
    audio: np.ndarray,
    *,
    sample_rate: int,
    config: AliMeetingPipelineConfig,
) -> tuple[list[dict[str, object]], dict[str, Any]]:
    import sherpa_onnx

    for label, path in (
        ("pyannote 分段", config.segmentation_model),
        ("3D-Speaker 声纹", config.embedding_model),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"找不到{label}模型：{path}")
    engine_config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(config.segmentation_model),
                window_shift_ratio=0.1,
            ),
            num_threads=config.diarization_threads,
            provider="cpu",
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(config.embedding_model),
            num_threads=config.diarization_threads,
            provider="cpu",
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=config.num_speakers,
            threshold=config.diarization_threshold,
        ),
        min_duration_on=0.25,
        min_duration_off=0.40,
    )
    if not engine_config.validate():
        raise ValueError("sherpa-onnx 说话人日志配置无效。")
    engine = sherpa_onnx.OfflineSpeakerDiarization(engine_config)
    if sample_rate != int(engine.sample_rate):
        raise ValueError(
            f"日志模型需要 {int(engine.sample_rate)} Hz，实际 {sample_rate} Hz。"
        )
    channel_energy = np.mean(np.square(audio, dtype=np.float64), axis=1)
    channel = int(np.argmax(channel_energy))
    mono = np.ascontiguousarray(audio[channel], dtype=np.float32)
    began = time.perf_counter()

    def progress(done: int, total: int) -> int:
        previous = progress.last  # type: ignore[attr-defined]
        bucket = int(20 * done / max(total, 1))
        if bucket != previous:
            print(f"日志进度：{min(100, bucket * 5)}%", flush=True)
            progress.last = bucket  # type: ignore[attr-defined]
        return 0

    progress.last = -1  # type: ignore[attr-defined]
    result = engine.process(mono, callback=progress).sort_by_start_time()
    labels: dict[Any, str] = {}
    turns: list[dict[str, object]] = []
    duration = audio.shape[1] / sample_rate
    for row in result:
        if row.speaker not in labels:
            labels[row.speaker] = f"SPEAKER_{len(labels) + 1:02d}"
        left = max(0.0, float(row.start))
        right = min(duration, float(row.end))
        if right > left:
            turns.append(
                {
                    "start": round(left, 3),
                    "end": round(right, 3),
                    "speaker": labels[row.speaker],
                }
            )
    if not turns:
        raise RuntimeError("自动说话人日志没有检测到有效发言。")
    metadata = {
        "mode": "auto",
        "backend": "sherpa-onnx",
        "segmentation_model": str(config.segmentation_model),
        "embedding_model": str(config.embedding_model),
        "num_speakers_requested": config.num_speakers,
        "num_speakers_detected": len(labels),
        "cluster_threshold": config.diarization_threshold,
        "audio_channel": channel,
        "elapsed_seconds": round(time.perf_counter() - began, 3),
    }
    return turns, metadata


def _reference_diarization(
    intervals: Sequence[TextInterval],
) -> tuple[list[dict[str, object]], dict[str, Any]]:
    turns = reference_turns(intervals)
    return [turn.to_dict() for turn in turns], {
        "mode": "reference",
        "backend": "AliMeeting TextGrid",
        "num_speakers_detected": len({turn.speaker for turn in turns}),
    }


def _select_speaker_channels(
    audio: np.ndarray,
    turns: Sequence[SpeakerTurn],
    speakers: Sequence[str],
    *,
    sample_rate: int,
) -> dict[str, int]:
    output: dict[str, int] = {}
    samples = audio.shape[1]
    for speaker in speakers:
        mask = np.zeros(samples, dtype=np.bool_)
        for turn in turns:
            if turn.speaker != speaker:
                continue
            left = max(0, round(turn.start * sample_rate))
            right = min(samples, round(turn.end * sample_rate))
            if right > left:
                mask[left:right] = True
        if not np.any(mask):
            output[speaker] = 0
            continue
        energy = np.mean(
            np.square(audio[:, mask], dtype=np.float64),
            axis=1,
        )
        output[speaker] = int(np.argmax(energy))
    return output


def _insert_direct_speech(
    streams: dict[str, np.ndarray],
    audio: np.ndarray,
    *,
    turns: Sequence[SpeakerTurn],
    overlaps: Sequence[OverlapRegion],
    channels: Mapping[str, int],
    sample_rate: int,
) -> None:
    cuts = [(region.start, region.end) for region in overlaps]
    for turn in turns:
        intervals = subtract_intervals((turn.start, turn.end), cuts)
        channel = channels[turn.speaker]
        for start, end in intervals:
            left = max(0, round(start * sample_rate))
            right = min(audio.shape[1], round(end * sample_rate))
            if right > left:
                streams[turn.speaker][left:right] = audio[channel, left:right]


def _overlap_sample_mask(
    overlaps: Sequence[OverlapRegion],
    *,
    samples: int,
    sample_rate: int,
) -> np.ndarray:
    mask = np.zeros(samples, dtype=np.bool_)
    for region in overlaps:
        left = max(0, round(region.start * sample_rate))
        right = min(samples, round(region.end * sample_rate))
        if right > left:
            mask[left:right] = True
    return mask


def _separate_overlap_windows(
    audio: np.ndarray,
    streams: dict[str, np.ndarray],
    *,
    turns: Sequence[SpeakerTurn],
    overlaps: Sequence[OverlapRegion],
    windows: Sequence[GSSWindow],
    sample_rate: int,
    output_dir: Path,
    config: AliMeetingPipelineConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected = (
        list(windows)
        if config.max_gss_windows is None
        else list(windows[: config.max_gss_windows])
    )
    records: list[dict[str, Any]] = []
    elapsed = 0.0
    failures = 0
    if not selected:
        return records, {
            "windows_total": 0,
            "windows_processed": 0,
            "failures": 0,
            "elapsed_seconds": 0.0,
        }
    separator = GSSSeparator(config.gss)
    overlap_mask = _overlap_sample_mask(
        overlaps,
        samples=audio.shape[1],
        sample_rate=sample_rate,
    )
    gss_audio_dir = output_dir / "gss_windows"
    for window_index, window in enumerate(selected, 1):
        left = max(0, round(window.start * sample_rate))
        right = min(audio.shape[1], round(window.end * sample_rate))
        actual_start = left / sample_rate
        actual_end = right / sample_rate
        print(
            f"GSS 窗口 {window_index}/{len(selected)}："
            f"{actual_start:.2f}-{actual_end:.2f}s，"
            f"{len(window.speakers)} 人",
            flush=True,
        )
        record: dict[str, Any] = {
            "index": window_index,
            "start": round(actual_start, 3),
            "end": round(actual_end, 3),
            "speakers": list(window.speakers),
            "status": "failed",
        }
        try:
            result = separator.separate_window(
                audio[:, left:right],
                sample_rate=sample_rate,
                turns=turns,
                speakers=window.speakers,
                start=actual_start,
                end=actual_end,
            )
            elapsed += float(result["elapsed_seconds"])
            for speaker in window.speakers:
                enhanced = np.asarray(result["audio"][speaker], dtype=np.float32)
                _, activity = activity_matrix(
                    turns,
                    [speaker],
                    start=actual_start,
                    end=actual_end,
                    sample_rate=sample_rate,
                    garbage_class=False,
                )
                insert = activity[0] & overlap_mask[left:right]
                target = streams[speaker][left:right]
                target[insert] = enhanced[insert]
                if config.save_gss_window_audio:
                    speaker_dir = gss_audio_dir / f"window_{window_index:03d}"
                    speaker_dir.mkdir(parents=True, exist_ok=True)
                    sf.write(
                        speaker_dir / f"{speaker}.wav",
                        enhanced,
                        sample_rate,
                        subtype="PCM_16",
                    )
            record.update(
                status="ok",
                elapsed_seconds=round(float(result["elapsed_seconds"]), 3),
                frames=int(result["frames"]),
                frequencies=int(result["frequencies"]),
                statistics=result["statistics"],
            )
        except Exception as exc:
            failures += 1
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"GSS 窗口失败：{record['error']}", flush=True)
        records.append(record)
    try:
        runtime = separator.device_info()
    finally:
        separator.release()
    return records, {
        "windows_total": len(windows),
        "windows_processed": len(selected),
        "failures": failures,
        "elapsed_seconds": round(elapsed, 3),
        "backend": runtime,
    }


def _run_voice_activity_asr(
    stream_paths: Mapping[str, Path],
    *,
    config: AliMeetingPipelineConfig,
    output_dir: Path,
) -> tuple[
    dict[str, str],
    dict[str, list[TokenSpan]],
    dict[str, Any],
    dict[str, Any],
]:
    model = load_model(config.asr_model, config.device)
    metadata = model_info(model)
    began = time.perf_counter()
    texts: dict[str, str] = {}
    spans: dict[str, list[TokenSpan]] = {}
    errors: dict[str, str] = {}
    duration = 0.0
    for speaker, path in stream_paths.items():
        print(f"SenseVoice 识别：{speaker}", flush=True)
        try:
            words, raw_segments, seconds = transcribe_words(
                model,
                path,
                config.language,
                use_itn=config.use_itn,
            )
            duration += seconds
            texts[speaker] = "".join(str(word["text"]) for word in words).strip()
            spans[speaker] = [
                span
                for word in words
                for span in char_spans(
                    str(word["text"]),
                    float(word["start"]),
                    float(word["end"]),
                )
            ]
            write_json(
                output_dir / "asr" / f"{speaker}.json",
                {
                    "speaker": speaker,
                    "text": texts[speaker],
                    "normalized_text": normalized_text(texts[speaker]),
                    "words": words,
                    "segments": raw_segments,
                    "audio_seconds": seconds,
                },
            )
        except Exception as exc:
            errors[speaker] = f"{type(exc).__name__}: {exc}"
            texts[speaker] = ""
            spans[speaker] = []
            print(f"SenseVoice 失败（{speaker}）：{errors[speaker]}", flush=True)
    elapsed = time.perf_counter() - began
    return texts, spans, metadata, {
        "elapsed_seconds": round(elapsed, 3),
        "audio_seconds": round(duration, 3),
        "errors": errors,
        "use_itn": config.use_itn,
    }


def _turns_from_dicts(rows: Sequence[Mapping[str, object]]) -> list[SpeakerTurn]:
    return sorted(
        (
            SpeakerTurn(
                float(row["start"]),
                float(row["end"]),
                str(row["speaker"]),
            )
            for row in rows
        ),
        key=lambda turn: (turn.start, turn.end, turn.speaker),
    )


def diarization_frame_metrics(
    reference_turns: Sequence[SpeakerTurn],
    hypothesis_turns: Sequence[SpeakerTurn],
    *,
    duration: float,
    resolution: float = 0.02,
) -> dict[str, Any]:
    """Frame activity DER approximation and Jaccard error after mapping."""
    frames = max(1, int(np.ceil(duration / resolution)))
    reference_labels = sorted({turn.speaker for turn in reference_turns})
    hypothesis_labels = sorted({turn.speaker for turn in hypothesis_turns})
    if not reference_labels:
        return {"frame_der": None, "jer": None}

    def matrix(
        turns: Sequence[SpeakerTurn],
        labels: Sequence[str],
    ) -> np.ndarray:
        output = np.zeros((len(labels), frames), dtype=np.bool_)
        index = {label: i for i, label in enumerate(labels)}
        for turn in turns:
            left = max(0, int(np.floor(turn.start / resolution)))
            right = min(frames, int(np.ceil(turn.end / resolution)))
            if right > left:
                output[index[turn.speaker], left:right] = True
        return output

    ref_matrix = matrix(reference_turns, reference_labels)
    hyp_matrix = matrix(hypothesis_turns, hypothesis_labels)
    size = max(len(reference_labels), len(hypothesis_labels))
    padded_hyp = np.zeros((size, frames), dtype=np.bool_)
    if len(hypothesis_labels):
        padded_hyp[: len(hypothesis_labels)] = hyp_matrix
    cost = np.zeros((size, size), dtype=np.int64)
    for i in range(len(reference_labels)):
        for j in range(size):
            intersection = np.count_nonzero(ref_matrix[i] & padded_hyp[j])
            union = np.count_nonzero(ref_matrix[i] | padded_hyp[j])
            cost[i, j] = union - intersection
    try:
        from scipy.optimize import linear_sum_assignment

        rows, columns = linear_sum_assignment(cost)
        assignment = sorted(zip(rows.tolist(), columns.tolist()))
    except ImportError:
        best_score = None
        best_assignment = None
        for permutation in itertools.permutations(range(size)):
            score = sum(int(cost[i, j]) for i, j in enumerate(permutation))
            if best_score is None or score < best_score:
                best_score = score
                best_assignment = list(enumerate(permutation))
        assignment = best_assignment or []

    mapped_hypothesis = np.zeros((len(reference_labels), frames), dtype=np.bool_)
    mapping: dict[str, str] = {}
    for reference_index, hypothesis_index in assignment:
        if reference_index >= len(reference_labels):
            continue
        mapped_hypothesis[reference_index] = padded_hyp[hypothesis_index]
        if hypothesis_index < len(hypothesis_labels):
            mapping[hypothesis_labels[hypothesis_index]] = reference_labels[
                reference_index
            ]

    miss = int(np.count_nonzero(ref_matrix & ~mapped_hypothesis))
    false_alarm = int(np.count_nonzero(~ref_matrix & mapped_hypothesis))
    denominator = int(np.count_nonzero(ref_matrix))
    union = int(np.count_nonzero(ref_matrix | mapped_hypothesis))
    return {
        "frame_der": (miss + false_alarm) / denominator if denominator else None,
        "jer": (miss + false_alarm) / union if union else None,
        "miss_frames": miss,
        "false_alarm_frames": false_alarm,
        "reference_active_frame_labels": denominator,
        "resolution_seconds": resolution,
        "speaker_mapping": mapping,
        "note": "帧级多标签活动近似；主指标仍为 cpCER。",
    }


def overlap_detection_metrics(
    predicted: Sequence[OverlapRegion],
    reference: Sequence[OverlapRegion],
    *,
    resolution: float = 0.02,
) -> dict[str, float | None]:
    """Frame F1/Jaccard for detected overlap regions."""
    points = {
        round(region.start / resolution)
        for region in [*predicted, *reference]
    } | {
        round(region.end / resolution)
        for region in [*predicted, *reference]
    }
    if not points:
        return {"precision": None, "recall": None, "f1": None, "iou": None}
    last = max(points)
    frames = last + 1

    def raster(regions: Sequence[OverlapRegion]) -> np.ndarray:
        output = np.zeros(frames, dtype=np.bool_)
        for region in regions:
            left = max(0, round(region.start / resolution))
            right = min(frames, round(region.end / resolution))
            output[left:right] = True
        return output

    hyp = raster(predicted)
    ref = raster(reference)
    true_positive = int(np.count_nonzero(hyp & ref))
    precision = true_positive / max(int(np.count_nonzero(hyp)), 1)
    recall = true_positive / max(int(np.count_nonzero(ref)), 1)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    union = int(np.count_nonzero(hyp | ref))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": true_positive / union if union else None,
        "true_positive_frames": true_positive,
        "hypothesis_overlap_frames": int(np.count_nonzero(hyp)),
        "reference_overlap_frames": int(np.count_nonzero(ref)),
        "union_frames": union,
    }


def _write_summary(
    path: Path,
    *,
    metrics: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> None:
    def rate(value: Any) -> str:
        return "N/A" if value is None else f"{100 * float(value):.2f}%"

    evaluation = metrics.get("evaluation", {})
    overlap = metrics.get("overlap_cer", {})
    non_overlap = metrics.get("non_overlap_cer", {})
    diarization = metrics.get("diarization_metrics", {})
    gss_rows = metrics.get("gss_windows", [])
    lines = [
        "# AliMeeting：重叠检测 + GSS + SenseVoice + cpCER",
        "",
        f"- 音频：`{metadata.get('audio', {}).get('path', '')}`",
        f"- 片段：{metadata.get('audio', {}).get('slice_start_seconds')}–"
        f"{metadata.get('audio', {}).get('slice_end_seconds')} 秒",
        f"- 日志模式：{metadata.get('diarization', {}).get('mode')}",
        "",
        "## 主结果",
        "",
        "| 指标 | 结果 |",
        "| --- | ---: |",
        f"| **cpCER** | **{rate(evaluation.get('cpcer'))}** |",
        f"| 编辑错误 / 参考字符 | {evaluation.get('errors')} / "
        f"{evaluation.get('reference_characters')} |",
        f"| 重叠区间 CER | {rate(overlap.get('cer'))} |",
        f"| 非重叠区间 CER | {rate(non_overlap.get('cer'))} |",
        f"| 重叠检测 F1 | "
        f"{rate(metrics.get('overlap_detection', {}).get('f1'))} |",
        f"| 帧级 DER（近似） | {rate(diarization.get('frame_der'))} |",
        f"| JER | {rate(diarization.get('jer'))} |",
        f"| GSS 失败窗口 | {metadata.get('gss', {}).get('failures')} / "
        f"{metadata.get('gss', {}).get('windows_processed')} |",
        f"| 总 RTF | {metadata.get('timing', {}).get('rtf')} |",
        "",
        "## GSS 窗口",
        "",
        "| 窗口 | 时间 | 状态 | 耗时 s |",
        "| ---: | --- | --- | ---: |",
    ]
    for row in gss_rows:
        lines.append(
            f"| {row.get('index')} | {row.get('start')}–{row.get('end')} | "
            f"{row.get('status')} | {row.get('elapsed_seconds', '')} |"
        )
    lines.extend(
        [
            "",
            "## 口径",
            "",
            "cpCER 对匿名说话人标签做全局排列匹配，分母是全部参考中文字符；",
            "分离或识别失败的说话人保留为空输出，其删除错误计入分母。",
            "重叠/非重叠区间 CER 使用同一个全局 speaker 映射，按字符时间中点筛选。",
            "帧级 DER 是多标签活动的近似值，不替代标准 DER 工具；主指标是 cpCER。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(config: AliMeetingPipelineConfig) -> dict[str, Any]:
    """Run the full pipeline and persist reproducible experiment artifacts."""
    config.validate()
    _prepare_output(config.out)
    total_began = time.perf_counter()
    audio, sample_rate, slice_start, slice_end, audio_meta = _read_audio_slice(
        config.audio,
        start=config.start,
        end=config.end,
    )
    if sample_rate != config.gss.sample_rate:
        raise ValueError(
            f"当前 GSS 路径要求 {config.gss.sample_rate} Hz，"
            f"实际为 {sample_rate} Hz。"
        )
    duration = audio.shape[1] / sample_rate

    reference_intervals: list[TextInterval] | None = None
    if config.textgrid is not None:
        reference_intervals = clip_intervals(
            parse_textgrid(config.textgrid),
            start=slice_start,
            end=slice_end,
        )
        write_json(
            config.out / "reference_intervals.json",
            [item.to_dict() for item in reference_intervals],
        )

    if config.diarization == "reference":
        assert reference_intervals is not None
        turn_rows, diarization_meta = _reference_diarization(reference_intervals)
    else:
        print("运行 sherpa-onnx 自动说话人日志……", flush=True)
        turn_rows, diarization_meta = _run_sherpa_diarization(
            audio,
            sample_rate=sample_rate,
            config=config,
        )
    turns = normalize_turns(turn_rows, duration=duration)
    if not turns:
        raise RuntimeError("没有有效说话人轮次，无法继续。")
    separation_turns = list(turns)
    independent_overlap_meta: dict[str, Any] = {
        "enabled": False,
        "reason": "reference 日志模式直接使用 TextGrid 轮次。",
    }
    predicted_overlaps: list[OverlapRegion] | None = None
    if config.diarization == "auto" and config.independent_overlap_detection:
        print("运行 pyannote powerset 独立重叠检测……", flush=True)
        raw_overlaps, independent_overlap_meta = detect_powerset_overlaps(
            audio,
            sample_rate=sample_rate,
            config=PowerSetOverlapConfig(
                model=config.overlap_detector_model,
                channels=config.overlap_detector_channels,
            ),
        )
        turn_overlaps = detect_overlap_regions(
            turns,
            duration=duration,
            min_duration=config.min_overlap,
            padding=config.overlap_padding,
            merge_gap=config.overlap_merge_gap,
        )
        assigned = assign_overlap_speakers(
            raw_overlaps,
            turns,
            duration=duration,
        )
        predicted_overlaps = merge_overlap_sets(
            turn_overlaps,
            assigned,
            gap=config.overlap_merge_gap,
        )
        separation_turns = augment_turns_for_overlaps(
            turns,
            predicted_overlaps,
        )
        independent_overlap_meta.update(
            enabled=True,
            assigned_regions=len(assigned),
            diarization_regions=len(turn_overlaps),
            combined_regions=len(predicted_overlaps),
        )
    diarization_meta["overlap_detector"] = independent_overlap_meta
    speakers = sorted({turn.speaker for turn in separation_turns})
    write_json(config.out / "diarization.json", [turn.to_dict() for turn in turns])
    write_json(
        config.out / "separation_turns.json",
        [turn.to_dict() for turn in separation_turns],
    )

    began = time.perf_counter()
    overlaps = (
        predicted_overlaps
        if predicted_overlaps is not None
        else detect_overlap_regions(
            turns,
            duration=duration,
            min_duration=config.min_overlap,
            padding=config.overlap_padding,
            merge_gap=config.overlap_merge_gap,
        )
    )
    windows = build_gss_windows(
        overlaps,
        duration=duration,
        context=config.gss_context,
        max_duration=config.gss_max_window,
    )
    overlap_detection_seconds = time.perf_counter() - began
    write_json(
        config.out / "overlap_regions.json",
        [region.to_dict() for region in overlaps],
    )
    write_json(
        config.out / "gss_windows.json",
        [window.to_dict() for window in windows],
    )
    activity = activity_statistics(turns, overlaps, duration=duration)

    channels = _select_speaker_channels(
        audio,
        separation_turns,
        speakers,
        sample_rate=sample_rate,
    )
    streams = {
        speaker: np.zeros(audio.shape[1], dtype=np.float32)
        for speaker in speakers
    }
    _insert_direct_speech(
        streams,
        audio,
        turns=separation_turns,
        overlaps=overlaps,
        channels=channels,
        sample_rate=sample_rate,
    )
    gss_rows, gss_meta = _separate_overlap_windows(
        audio,
        streams,
        turns=separation_turns,
        overlaps=overlaps,
        windows=windows,
        sample_rate=sample_rate,
        output_dir=config.out,
        config=config,
    )
    write_json(config.out / "gss_windows_run.json", gss_rows)
    gss_meta["selected_speaker_channels"] = channels
    gss_meta["gss_failures_are_silent"] = True
    write_json(config.out / "gss_run.json", gss_meta)

    stream_paths: dict[str, Path] = {}
    stream_dir = config.out / "speaker_streams"
    for speaker, waveform in streams.items():
        path = stream_dir / f"{speaker}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, waveform, sample_rate, subtype="PCM_16")
        stream_paths[speaker] = path

    hyp_texts, hyp_spans, asr_meta, asr_run = _run_voice_activity_asr(
        stream_paths,
        config=config,
        output_dir=config.out,
    )
    write_json(config.out / "hypothesis.json", hyp_texts)

    evaluation: dict[str, Any]
    overlap_eval: dict[str, Any] = {
        "cer": None,
        "errors": 0,
        "reference_characters": 0,
    }
    non_overlap_eval = dict(overlap_eval)
    diarization_eval: dict[str, Any] = {"frame_der": None, "jer": None}
    overlap_metrics: dict[str, Any] = {}
    if reference_intervals is not None:
        ref_texts = reference_streams(reference_intervals)
        write_json(config.out / "reference.json", ref_texts)
        evaluation = cpcer(ref_texts, hyp_texts)
        reference_spans = reference_token_spans(reference_intervals)
        mapping = {
            str(hypothesis): str(reference)
            for hypothesis, reference in evaluation["speaker_mapping"].items()
        }
        overlap_intervals = [
            (region.start, region.end) for region in overlaps
        ]
        overlap_eval = region_cer(
            reference_spans,
            hyp_spans,
            mapping,
            overlap_intervals,
        )
        speech_intervals = merge_intervals(
            (turn.start, turn.end) for turn in turns
        )
        non_overlap_intervals = complement_regions(
            speech_intervals,
            overlap_intervals,
        )
        non_overlap_eval = region_cer(
            reference_spans,
            hyp_spans,
            mapping,
            non_overlap_intervals,
        )
        ref_turns = _turns_from_dicts(
            [turn.to_dict() for turn in reference_turns(reference_intervals)]
        )
        diarization_eval = diarization_frame_metrics(
            ref_turns,
            turns,
            duration=duration,
        )
        reference_overlaps = detect_overlap_regions(
            ref_turns,
            duration=duration,
            min_duration=config.min_overlap,
            padding=config.overlap_padding,
            merge_gap=config.overlap_merge_gap,
        )
        overlap_metrics = overlap_detection_metrics(
            overlaps,
            reference_overlaps,
        )
        write_json(config.out / "reference_turns.json", [
            turn.to_dict() for turn in ref_turns
        ])
    else:
        evaluation = {
            "cpcer": None,
            "errors": None,
            "reference_characters": None,
            "reason": "未提供 TextGrid，不能计算 cpCER。",
        }

    total_elapsed = time.perf_counter() - total_began
    timing = {
        "overlap_detection_seconds": round(overlap_detection_seconds, 3),
        "gss_seconds": gss_meta.get("elapsed_seconds", 0.0),
        "asr_seconds": asr_run["elapsed_seconds"],
        "total_seconds": round(total_elapsed, 3),
        "audio_seconds": round(duration, 3),
        "rtf": round(total_elapsed / duration, 6) if duration else None,
    }
    metrics = {
        "pipeline": "alimeeting_overlap_gss_sensevoice_cpcer",
        "evaluation": evaluation,
        "overlap_cer": overlap_eval,
        "non_overlap_cer": non_overlap_eval,
        "overlap_detection": overlap_metrics,
        "diarization_metrics": diarization_eval,
        "activity": activity,
        "timing": timing,
        "asr": asr_meta,
        "asr_run": asr_run,
        "gss": gss_meta,
        "gss_windows": gss_rows,
    }
    metadata = {
        "audio": audio_meta,
        "diarization": diarization_meta,
        "activity": activity,
        "timing": timing,
        "gss": gss_meta,
        "speakers": speakers,
        "hypothesis_characters": {
            speaker: len(normalized_text(text))
            for speaker, text in hyp_texts.items()
        },
    }
    write_json(config.out / "metrics.json", metrics)
    write_json(config.out / "run.json", metadata)
    _write_summary(config.out / "summary.md", metrics=metrics, metadata=metadata)
    print(
        f"完成：cpCER={evaluation.get('cpcer')}，"
        f"GSS 失败={gss_meta['failures']}，输出={config.out.resolve()}",
        flush=True,
    )
    return metrics
