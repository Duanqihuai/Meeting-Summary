"""Speaker activity, overlap detection, and GSS window construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, float | str]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "speaker": self.speaker,
        }


@dataclass(frozen=True)
class OverlapRegion:
    start: float
    end: float
    speakers: tuple[str, ...]

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, float | list[str]]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "speakers": list(self.speakers),
        }


@dataclass(frozen=True)
class GSSWindow:
    start: float
    end: float
    speakers: tuple[str, ...]

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, float | list[str]]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "speakers": list(self.speakers),
        }


def merge_intervals(
    intervals: Iterable[tuple[float, float]],
    *,
    gap: float = 0.0,
    min_duration: float = 0.0,
) -> list[tuple[float, float]]:
    """Merge overlapping or nearby intervals."""
    rows = sorted(
        (max(0.0, float(start)), max(0.0, float(end)))
        for start, end in intervals
        if float(end) > float(start)
    )
    if not rows:
        return []
    merged = [rows[0]]
    for start, end in rows[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end + gap:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return [
        (start, end)
        for start, end in merged
        if end - start >= min_duration
    ]


def intersect_intervals(
    left: Sequence[tuple[float, float]],
    right: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Intersect two collections of intervals."""
    a = merge_intervals(left)
    b = merge_intervals(right)
    output: list[tuple[float, float]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])
        if end > start:
            output.append((start, end))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return output


def subtract_intervals(
    interval: tuple[float, float],
    cuts: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Subtract cut intervals from one interval."""
    start, end = interval
    if end <= start:
        return []
    output: list[tuple[float, float]] = []
    cursor = start
    for cut_start, cut_end in merge_intervals(cuts):
        if cut_end <= cursor:
            continue
        if cut_start >= end:
            break
        if cut_start > cursor:
            output.append((cursor, min(cut_start, end)))
        cursor = max(cursor, min(cut_end, end))
        if cursor >= end:
            break
    if cursor < end:
        output.append((cursor, end))
    return output


def normalize_turns(
    turns: Iterable[dict[str, object]],
    *,
    duration: float,
) -> list[SpeakerTurn]:
    """Clip turns to a recording and discard empty or unnamed speaker turns."""
    output: list[SpeakerTurn] = []
    for row in turns:
        speaker = str(row.get("speaker") or "").strip()
        if not speaker:
            continue
        start = max(0.0, float(row["start"]))
        end = min(float(duration), float(row["end"]))
        if end - start >= 0.01:
            output.append(SpeakerTurn(start, end, speaker))
    return sorted(output, key=lambda item: (item.start, item.end, item.speaker))


def detect_overlap_regions(
    turns: Sequence[SpeakerTurn],
    *,
    duration: float,
    min_duration: float = 0.10,
    padding: float = 0.05,
    merge_gap: float = 0.10,
) -> list[OverlapRegion]:
    """Return regions where at least two distinct speakers are active."""
    events: list[tuple[float, int, str]] = []
    for turn in turns:
        start = max(0.0, min(duration, turn.start))
        end = max(0.0, min(duration, turn.end))
        if end <= start:
            continue
        events.append((start, 1, turn.speaker))
        events.append((end, -1, turn.speaker))
    # End events must run before start events at the same timestamp.
    events.sort(key=lambda item: (item[0], item[1]))

    active: set[str] = set()
    previous: float | None = None
    raw: list[tuple[float, float, tuple[str, ...]]] = []
    for timestamp, delta, speaker in events:
        if previous is not None and timestamp > previous and len(active) >= 2:
            raw.append((previous, timestamp, tuple(sorted(active))))
        if delta < 0:
            active.discard(speaker)
        else:
            active.add(speaker)
        previous = timestamp

    if not raw:
        return []
    padded = [
        (
            max(0.0, start - padding),
            min(duration, end + padding),
            speakers,
        )
        for start, end, speakers in raw
    ]
    merged = [padded[0]]
    for start, end, speakers in padded[1:]:
        previous_start, previous_end, previous_speakers = merged[-1]
        if start <= previous_end + merge_gap:
            merged[-1] = (
                previous_start,
                max(previous_end, end),
                tuple(sorted(set(previous_speakers) | set(speakers))),
            )
        else:
            merged.append((start, end, speakers))
    return [
        OverlapRegion(start, end, speakers)
        for start, end, speakers in merged
        if end - start >= min_duration
    ]


def build_gss_windows(
    overlaps: Sequence[OverlapRegion],
    *,
    duration: float,
    context: float = 2.0,
    max_duration: float = 20.0,
    merge_gap: float = 1.0,
) -> list[GSSWindow]:
    """Add context around overlaps and merge regions into bounded GSS jobs."""
    if max_duration < 1.0:
        raise ValueError("GSS 窗口 max_duration 必须至少为 1 秒。")
    padded = [
        (
            max(0.0, region.start - context),
            min(duration, region.end + context),
            set(region.speakers),
        )
        for region in overlaps
    ]
    if not padded:
        return []

    merged = [padded[0]]
    for start, end, speakers in padded[1:]:
        previous_start, previous_end, previous_speakers = merged[-1]
        candidate_end = max(previous_end, end)
        if (
            start <= previous_end + merge_gap
            and candidate_end - previous_start <= max_duration
        ):
            merged[-1] = (
                previous_start,
                candidate_end,
                previous_speakers | speakers,
            )
        else:
            merged.append((start, end, speakers))

    # A long dense overlap may still exceed the limit after padding.  Keep its
    # core overlap coverage while assigning any omitted protected samples to
    # the next window instead of silently losing them.
    windows: list[GSSWindow] = []
    for start, end, speakers in merged:
        cursor = start
        while end - cursor > max_duration:
            windows.append(
                GSSWindow(cursor, cursor + max_duration, tuple(sorted(speakers)))
            )
            cursor += max_duration
        if end - cursor > 0.01:
            windows.append(GSSWindow(cursor, end, tuple(sorted(speakers))))
    return windows


def activity_matrix(
    turns: Sequence[SpeakerTurn],
    speakers: Sequence[str],
    *,
    start: float,
    end: float,
    sample_rate: int,
    garbage_class: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Rasterize speaker turns into a ``(speakers, samples)`` boolean matrix.

    If enabled, the final row is an always-active garbage/noise class used by
    the official cACGMM implementation.
    """
    if end <= start:
        raise ValueError("活动矩阵区间必须为正长度。")
    labels = list(dict.fromkeys(str(speaker) for speaker in speakers))
    samples = max(1, round((end - start) * sample_rate))
    rows = len(labels) + (1 if garbage_class else 0)
    matrix = np.zeros((rows, samples), dtype=np.bool_)
    index = {speaker: i for i, speaker in enumerate(labels)}
    for turn in turns:
        row = index.get(turn.speaker)
        if row is None:
            continue
        overlap_start = max(start, turn.start)
        overlap_end = min(end, turn.end)
        if overlap_end <= overlap_start:
            continue
        left = max(0, min(samples, round((overlap_start - start) * sample_rate)))
        right = max(0, min(samples, round((overlap_end - start) * sample_rate)))
        if right > left:
            matrix[row, left:right] = True
    if garbage_class:
        matrix[-1, :] = True
    return labels, matrix


def activity_time_to_frequency(
    time_activity: np.ndarray,
    *,
    stft_size: int,
    stft_shift: int,
    fading: bool = True,
) -> np.ndarray:
    """Convert sample-level activity to STFT-frame activity.

    This mirrors ``activity_time_to_frequency`` from the official GSS code but
    uses a small NumPy implementation and therefore does not require Lhotse.
    """
    activity = np.asarray(time_activity, dtype=np.bool_)
    if activity.ndim < 1:
        raise ValueError("活动矩阵至少需要一个维度。")
    if fading:
        pad = stft_size - stft_shift
        activity = np.pad(activity, [(0, 0)] * (activity.ndim - 1) + [(pad, pad)])

    length = activity.shape[-1]
    if length < stft_size:
        activity = np.pad(
            activity,
            [(0, 0)] * (activity.ndim - 1) + [(0, stft_size - length)],
        )
        length = activity.shape[-1]
    remainder = (length - stft_size) % stft_shift
    if remainder:
        activity = np.pad(
            activity,
            [(0, 0)] * (activity.ndim - 1)
            + [(0, stft_shift - remainder)],
        )
    frames = (activity.shape[-1] - stft_size) // stft_shift + 1
    windows = np.lib.stride_tricks.sliding_window_view(
        activity,
        window_shape=stft_size,
        axis=-1,
    )[..., ::stft_shift, :]
    if windows.shape[-2] != frames:
        raise RuntimeError(
            f"活动帧数计算失败：{windows.shape[-2]} != {frames}"
        )
    return np.any(windows, axis=-1)


def activity_statistics(
    turns: Sequence[SpeakerTurn],
    overlaps: Sequence[OverlapRegion],
    *,
    duration: float,
) -> dict[str, float | list[str]]:
    speech = merge_intervals(
        ((turn.start, turn.end) for turn in turns),
        min_duration=0.0,
    )
    speech_duration = sum(end - start for start, end in speech)
    overlap_duration = sum(region.duration for region in overlaps)
    return {
        "duration_seconds": round(duration, 3),
        "speech_seconds": round(speech_duration, 3),
        "overlap_seconds": round(overlap_duration, 3),
        "overlap_ratio": round(
            overlap_duration / speech_duration if speech_duration else 0.0,
            6,
        ),
        "speakers": sorted({turn.speaker for turn in turns}),
    }
