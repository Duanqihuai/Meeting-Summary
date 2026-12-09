"""Character-permutated error rate and time-region CER helpers."""

from __future__ import annotations

import itertools
import unicodedata
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TokenSpan:
    token: str
    start: float
    end: float

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) / 2


def normalize_characters(text: str) -> list[str]:
    """NFKC-normalize and remove whitespace/punctuation, retaining chars."""
    normalized = unicodedata.normalize("NFKC", str(text or "")).lower()
    return [
        char
        for char in normalized
        if not char.isspace()
        and not unicodedata.category(char).startswith("P")
    ]


def normalized_text(text: str) -> str:
    return "".join(normalize_characters(text))


def char_spans(text: str, start: float, end: float) -> list[TokenSpan]:
    """Distribute normalized character spans uniformly inside a word/utterance."""
    chars = normalize_characters(text)
    if not chars:
        return []
    if end <= start:
        return [TokenSpan(char, max(0.0, start), max(0.0, start)) for char in chars]
    width = (end - start) / len(chars)
    return [
        TokenSpan(char, start + i * width, start + (i + 1) * width)
        for i, char in enumerate(chars)
    ]


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Levenshtein distance over normalized character tokens."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, 1):
        current = [i]
        for j, hyp_token in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (ref_token != hyp_token),
                )
            )
        previous = current
    return previous[-1]


def _minimum_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    size = int(cost.shape[0])
    if size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment

        rows, columns = linear_sum_assignment(cost)
        return sorted(zip(rows.tolist(), columns.tolist()))
    except ImportError:
        if size > 9:
            raise RuntimeError(
                "说话人数超过 9 且未安装 SciPy，无法搜索全局 speaker 排列。"
            )
        best_score = None
        best: list[tuple[int, int]] | None = None
        for permutation in itertools.permutations(range(size)):
            score = sum(
                float(cost[row, column])
                for row, column in enumerate(permutation)
            )
            if best_score is None or score < best_score:
                best_score = score
                best = list(enumerate(permutation))
        if best is None:
            raise RuntimeError("speaker 排列搜索失败。")
        return best


def cpcer(
    reference_streams: Mapping[str, str],
    hypothesis_streams: Mapping[str, str],
) -> dict[str, object]:
    """Compute global speaker-permutation CER.

    Missing or extra hypothesis speakers are represented by dummy empty
    streams, so a failed separator/ASR stream contributes deletion or insertion
    errors instead of being silently removed from the denominator.
    """
    reference_labels = sorted(reference_streams)
    hypothesis_labels = sorted(hypothesis_streams)
    reference_tokens = {
        label: normalize_characters(reference_streams[label])
        for label in reference_labels
    }
    hypothesis_tokens = {
        label: normalize_characters(hypothesis_streams[label])
        for label in hypothesis_labels
    }
    size = max(len(reference_labels), len(hypothesis_labels), 1)
    padded_refs = [
        reference_tokens.get(label, [])
        for label in reference_labels
    ] + [[] for _ in range(size - len(reference_labels))]
    padded_hyps = [
        hypothesis_tokens.get(label, [])
        for label in hypothesis_labels
    ] + [[] for _ in range(size - len(hypothesis_labels))]
    cost = np.zeros((size, size), dtype=np.int64)
    for row, ref_tokens in enumerate(padded_refs):
        for column, hyp_tokens in enumerate(padded_hyps):
            cost[row, column] = edit_distance(ref_tokens, hyp_tokens)

    assignment = _minimum_assignment(cost)
    mapping: dict[str, str | None] = {
        label: None for label in hypothesis_labels
    }
    errors = 0
    for row, column in assignment:
        errors += int(cost[row, column])
        if row < len(reference_labels) and column < len(hypothesis_labels):
            mapping[hypothesis_labels[column]] = reference_labels[row]

    denominator = sum(len(tokens) for tokens in reference_tokens.values())
    return {
        "cpcer": errors / denominator if denominator else None,
        "errors": errors,
        "reference_characters": denominator,
        "hypothesis_characters": sum(
            len(tokens) for tokens in hypothesis_tokens.values()
        ),
        "speaker_mapping": {
            speaker: target
            for speaker, target in mapping.items()
            if target is not None
        },
        "unmatched_hypothesis_speakers": sorted(
            speaker for speaker, target in mapping.items() if target is None
        ),
        "reference_characters_by_speaker": {
            speaker: len(tokens)
            for speaker, tokens in reference_tokens.items()
        },
        "hypothesis_characters_by_speaker": {
            speaker: len(tokens)
            for speaker, tokens in hypothesis_tokens.items()
        },
    }


def _tokens_in_regions(
    spans: Sequence[TokenSpan],
    regions: Sequence[tuple[float, float]],
) -> list[str]:
    return [
        span.token
        for span in spans
        if any(start <= span.midpoint < end for start, end in regions)
    ]


def region_cer(
    reference_spans: Mapping[str, Sequence[TokenSpan]],
    hypothesis_spans: Mapping[str, Sequence[TokenSpan]],
    speaker_mapping: Mapping[str, str],
    regions: Sequence[tuple[float, float]],
) -> dict[str, object]:
    """Compute fixed-mapping CER after midpoint filtering by time regions."""
    reverse_mapping = {
        reference: hypothesis
        for hypothesis, reference in speaker_mapping.items()
    }
    errors = 0
    denominator = 0
    per_speaker: dict[str, dict[str, int | float | None]] = {}
    for reference_label, spans in reference_spans.items():
        ref_tokens = _tokens_in_regions(spans, regions)
        if not ref_tokens:
            continue
        hypothesis_label = reverse_mapping.get(reference_label)
        hyp_tokens = (
            _tokens_in_regions(hypothesis_spans[hypothesis_label], regions)
            if hypothesis_label in hypothesis_spans
            else []
        )
        speaker_errors = edit_distance(ref_tokens, hyp_tokens)
        errors += speaker_errors
        denominator += len(ref_tokens)
        per_speaker[reference_label] = {
            "errors": speaker_errors,
            "reference_characters": len(ref_tokens),
            "cer": speaker_errors / len(ref_tokens),
            "mapped_hypothesis_speaker": hypothesis_label,
        }
    return {
        "cer": errors / denominator if denominator else None,
        "errors": errors,
        "reference_characters": denominator,
        "per_reference_speaker": per_speaker,
    }


def complement_regions(
    speech_regions: Sequence[tuple[float, float]],
    excluded: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Return speech intervals outside the excluded overlap regions."""
    from overlap_gss.activity import merge_intervals, subtract_intervals

    output: list[tuple[float, float]] = []
    cuts = merge_intervals(excluded)
    for interval in merge_intervals(speech_regions):
        output.extend(subtract_intervals(interval, cuts))
    return merge_intervals(output)
