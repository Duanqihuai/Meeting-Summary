"""Independent overlapped-speech detection from pyannote powerset logits."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from overlap_gss.activity import OverlapRegion, SpeakerTurn, merge_intervals


@dataclass(frozen=True)
class PowerSetOverlapConfig:
    model: Path
    channels: int = 4
    batch_size: int = 8
    cpu_threads: int = 4
    min_duration: float = 0.08
    merge_gap: float = 0.12
    edge_trim_frames: int = 1

    def validate(self) -> None:
        if not self.model.is_file():
            raise FileNotFoundError(f"找不到重叠检测模型：{self.model}")
        if self.channels <= 0:
            raise ValueError("overlap detector channels 必须大于 0。")
        if self.batch_size <= 0:
            raise ValueError("overlap detector batch_size 必须大于 0。")
        if self.cpu_threads <= 0:
            raise ValueError("overlap detector cpu_threads 必须大于 0。")


def powerset_mapping(
    *,
    num_classes: int,
    num_speakers: int,
    powerset_max_classes: int,
) -> np.ndarray:
    """Reproduce pyannote's class-to-speaker-slot mapping."""
    mapping = np.zeros((num_classes, num_speakers), dtype=np.int8)
    class_index = 1
    for cardinality in range(1, powerset_max_classes + 1):
        if cardinality == 1:
            for speaker in range(num_speakers):
                mapping[class_index, speaker] = 1
                class_index += 1
        elif cardinality == 2:
            for first in range(num_speakers):
                for second in range(first + 1, num_speakers):
                    mapping[class_index, first] = 1
                    mapping[class_index, second] = 1
                    class_index += 1
        else:
            raise ValueError(
                f"不支持的 powerset_max_classes={powerset_max_classes}"
            )
    if class_index != num_classes:
        raise ValueError(
            f"powerset 映射类别数不符：{class_index} != {num_classes}"
        )
    return mapping


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    values = np.asarray(mask, dtype=np.bool_)
    if values.ndim != 1:
        raise ValueError("runs 需要一维掩码。")
    padded = np.pad(values.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=-1, keepdims=True)


def detect_powerset_overlaps(
    audio: np.ndarray,
    *,
    sample_rate: int,
    config: PowerSetOverlapConfig,
) -> tuple[list[OverlapRegion], dict[str, object]]:
    """Run pyannote segmentation and return all multi-speaker frames.

    The final diarization result selects only top speakers per frame, which can
    erase short overlaps. This function decodes the original 7-class powerset
    logits before clustering and is therefore an independent overlap detector.
    """
    config.validate()
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("缺少 onnxruntime，无法运行重叠检测。") from exc
    mixture = np.asarray(audio, dtype=np.float32)
    if mixture.ndim != 2 or mixture.shape[1] == 0:
        raise ValueError("重叠检测需要非空多通道音频。")
    options = ort.SessionOptions()
    options.intra_op_num_threads = config.cpu_threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(config.model),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    metadata = session.get_modelmeta().custom_metadata_map
    model_sample_rate = int(metadata["sample_rate"])
    if sample_rate != model_sample_rate:
        raise ValueError(
            f"重叠检测模型要求 {model_sample_rate} Hz，实际 {sample_rate} Hz。"
        )
    window_size = int(metadata["window_size"])
    receptive_shift = int(metadata["receptive_field_shift"])
    receptive_size = int(metadata["receptive_field_size"])
    num_classes = int(metadata["num_classes"])
    num_speakers = int(metadata["num_speakers"])
    max_classes = int(metadata["powerset_max_classes"])
    mapping = powerset_mapping(
        num_classes=num_classes,
        num_speakers=num_speakers,
        powerset_max_classes=max_classes,
    )

    energy = np.mean(np.square(mixture, dtype=np.float64), axis=1)
    channels = np.argsort(energy)[::-1][: min(config.channels, mixture.shape[0])]
    duration = mixture.shape[1] / sample_rate
    shift = max(1, int(round(0.1 * window_size)))
    if mixture.shape[1] <= window_size:
        chunk_starts = [0]
    else:
        chunk_starts = list(
            range(0, max(1, mixture.shape[1] - window_size + 1), shift)
        )
        if chunk_starts[-1] + window_size < mixture.shape[1]:
            chunk_starts.append(chunk_starts[-1] + shift)

    pairs = [
        (chunk_index, int(channel))
        for chunk_index in range(len(chunk_starts))
        for channel in channels
    ]
    probabilities: list[list[np.ndarray]] = [
        [] for _ in chunk_starts
    ]
    began = time.perf_counter()
    for left in range(0, len(pairs), config.batch_size):
        batch = pairs[left : left + config.batch_size]
        inputs = []
        for chunk_index, channel in batch:
            start = chunk_starts[chunk_index]
            waveform = mixture[channel, start : start + window_size]
            if waveform.size < window_size:
                waveform = np.pad(waveform, (0, window_size - waveform.size))
            inputs.append(waveform)
        logits = session.run(
            [session.get_outputs()[0].name],
            {
                session.get_inputs()[0].name: np.stack(inputs)[:, None, :],
            },
        )[0]
        for pair, row in zip(batch, logits):
            chunk_index, _ = pair
            probabilities[chunk_index].append(_softmax(row))

    frame_scale = receptive_shift / sample_rate
    frame_offset = 0.5 * receptive_size / sample_rate
    raw_intervals: list[tuple[float, float]] = []
    confidences: list[float] = []
    for chunk_index, rows in enumerate(probabilities):
        if not rows:
            continue
        average = np.mean(np.stack(rows, axis=0), axis=0)
        class_ids = np.argmax(average, axis=-1)
        labels = mapping[class_ids]
        overlap_frames = labels.sum(axis=-1) >= 2
        if config.edge_trim_frames and overlap_frames.size:
            trim = config.edge_trim_frames
            overlap_frames[:trim] = False
            overlap_frames[-trim:] = False
        chunk_time = chunk_starts[chunk_index] / sample_rate
        for start_frame, end_frame in _runs(overlap_frames):
            start = chunk_time + start_frame * frame_scale + frame_offset
            end = chunk_time + end_frame * frame_scale + frame_offset
            start = max(0.0, start)
            end = min(duration, end)
            if end > start:
                raw_intervals.append((start, end))
                confidences.append(
                    float(np.mean(average[start_frame:end_frame, 4:].max(axis=-1)))
                )
    merged = merge_intervals(
        raw_intervals,
        gap=config.merge_gap,
        min_duration=config.min_duration,
    )
    regions = [OverlapRegion(start, end, tuple()) for start, end in merged]
    return regions, {
        "backend": "pyannote-3.0 powerset",
        "model": str(config.model),
        "source_metadata": metadata,
        "selected_channels": channels.tolist(),
        "window_size_samples": window_size,
        "window_shift_samples": shift,
        "chunks": len(chunk_starts),
        "raw_regions": len(raw_intervals),
        "detected_regions": len(regions),
        "mean_raw_confidence": (
            float(np.mean(confidences)) if confidences else None
        ),
        "elapsed_seconds": round(time.perf_counter() - began, 3),
    }


def assign_overlap_speakers(
    overlaps: Sequence[OverlapRegion],
    turns: Sequence[SpeakerTurn],
    *,
    duration: float,
    neighbor_seconds: float = 2.0,
) -> list[OverlapRegion]:
    """Attach the two nearest active/anonymous diarization speakers."""
    output: list[OverlapRegion] = []
    all_speakers = sorted({turn.speaker for turn in turns})
    for region in overlaps:
        scores: dict[str, float] = {}
        for turn in turns:
            overlap = max(
                0.0,
                min(region.end, turn.end) - max(region.start, turn.start),
            )
            if overlap > 0:
                score = 1_000_000 + overlap
            else:
                distance = min(
                    abs(turn.end - region.start),
                    abs(turn.start - region.end),
                )
                if distance > neighbor_seconds:
                    continue
                score = -distance
            scores[turn.speaker] = max(scores.get(turn.speaker, -np.inf), score)
        if len(scores) < 2:
            # The model can isolate a short overlap while diarization merges
            # both sides into one turn. Fall back to the nearest two speakers.
            distances = []
            for speaker in all_speakers:
                speaker_turns = [turn for turn in turns if turn.speaker == speaker]
                distance = min(
                    (
                        min(
                            abs(turn.end - region.start),
                            abs(turn.start - region.end),
                        )
                        for turn in speaker_turns
                    ),
                    default=np.inf,
                )
                distances.append((distance, speaker))
            scores = {
                speaker: -distance
                for distance, speaker in sorted(distances)[:2]
            }
        chosen = tuple(
            sorted(
                speaker
                for speaker, _ in sorted(
                    scores.items(),
                    key=lambda item: (-item[1], item[0]),
                )[:2]
            )
        )
        start = max(0.0, min(duration, region.start))
        end = max(0.0, min(duration, region.end))
        if end > start and len(chosen) >= 2:
            output.append(OverlapRegion(start, end, chosen))
    return output


def augment_turns_for_overlaps(
    turns: Sequence[SpeakerTurn],
    overlaps: Sequence[OverlapRegion],
) -> list[SpeakerTurn]:
    """Mark all selected speakers active throughout each overlap region."""
    output = list(turns)
    for region in overlaps:
        for speaker in region.speakers:
            output.append(SpeakerTurn(region.start, region.end, speaker))
    return sorted(output, key=lambda turn: (turn.start, turn.end, turn.speaker))


def merge_overlap_sets(
    *groups: Sequence[OverlapRegion],
    gap: float = 0.12,
) -> list[OverlapRegion]:
    rows = sorted(
        (region.start, region.end, set(region.speakers))
        for group in groups
        for region in group
    )
    if not rows:
        return []
    merged = [rows[0]]
    for start, end, speakers in rows[1:]:
        previous_start, previous_end, previous_speakers = merged[-1]
        if start <= previous_end + gap:
            merged[-1] = (
                previous_start,
                max(previous_end, end),
                previous_speakers | speakers,
            )
        else:
            merged.append((start, end, speakers))
    return [
        OverlapRegion(start, end, tuple(sorted(speakers)))
        for start, end, speakers in merged
    ]
