"""AliMeeting TextGrid parsing and reference preparation."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from overlap_gss.activity import SpeakerTurn
from overlap_gss.cpcer import (
    TokenSpan,
    char_spans,
    normalize_characters,
    normalized_text,
)


@dataclass(frozen=True)
class TextInterval:
    tier: str
    start: float
    end: float
    text: str

    def to_dict(self) -> dict[str, object]:
        return {
            "tier": self.tier,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
        }


_QUOTED = re.compile(r'^"?(.*?)"?$')


def _quoted_value(line: str) -> str:
    raw = line.split("=", 1)[1].strip()
    match = _QUOTED.match(raw)
    if not match:
        return raw
    value = match.group(1)
    try:
        return str(ast.literal_eval(f'"{value}"'))
    except (SyntaxError, ValueError):
        return value


def parse_textgrid(path: str | Path) -> list[TextInterval]:
    """Parse the long-form Praat TextGrid used by AliMeeting."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    tier = ""
    current: dict[str, object] | None = None
    intervals: list[TextInterval] = []
    for raw_line in source.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if line.startswith("item ["):
            tier = ""
            current = None
        elif line.startswith("name ="):
            tier = _quoted_value(line)
        elif line.startswith("intervals ["):
            current = {}
        elif current is not None and line.startswith("xmin ="):
            current["start"] = float(line.split("=", 1)[1].strip())
        elif current is not None and line.startswith("xmax ="):
            current["end"] = float(line.split("=", 1)[1].strip())
        elif current is not None and line.startswith("text ="):
            current["text"] = _quoted_value(line)
            if all(key in current for key in ("start", "end", "text")):
                intervals.append(
                    TextInterval(
                        tier=tier,
                        start=float(current["start"]),
                        end=float(current["end"]),
                        text=str(current["text"]).strip(),
                    )
                )
            current = None
    if not intervals:
        raise ValueError(f"TextGrid 中没有解析到区间：{source}")
    return intervals


def clip_intervals(
    intervals: Sequence[TextInterval],
    *,
    start: float,
    end: float,
) -> list[TextInterval]:
    """Clip intervals to a global time slice and shift them to zero."""
    output: list[TextInterval] = []
    for item in intervals:
        left = max(start, item.start)
        right = min(end, item.end)
        if right - left < 0.01:
            continue
        text = item.text
        original_duration = max(item.end - item.start, 1e-8)
        if left > item.start or right < item.end:
            chars = normalize_characters(text)
            first_fraction = max(0.0, (left - item.start) / original_duration)
            last_fraction = min(1.0, (right - item.start) / original_duration)
            first = min(len(chars), int(np.floor(first_fraction * len(chars))))
            last = min(
                len(chars),
                max(first, int(np.ceil(last_fraction * len(chars)))),
            )
            text = "".join(chars[first:last])
        output.append(
            TextInterval(
                tier=item.tier,
                start=left - start,
                end=right - start,
                text=text,
            )
        )
    return output


def reference_turns(intervals: Sequence[TextInterval]) -> list[SpeakerTurn]:
    return sorted(
        (
            SpeakerTurn(item.start, item.end, item.tier)
            for item in intervals
            if item.text.strip() and item.end > item.start
        ),
        key=lambda turn: (turn.start, turn.end, turn.speaker),
    )


def reference_streams(intervals: Sequence[TextInterval]) -> dict[str, str]:
    grouped: dict[str, list[TextInterval]] = {}
    for item in intervals:
        if item.text.strip():
            grouped.setdefault(item.tier, []).append(item)
    return {
        speaker: "".join(
            item.text.strip()
            for item in sorted(rows, key=lambda item: (item.start, item.end))
        )
        for speaker, rows in sorted(grouped.items())
    }


def reference_token_spans(
    intervals: Sequence[TextInterval],
) -> dict[str, list[TokenSpan]]:
    grouped: dict[str, list[TokenSpan]] = {}
    for item in sorted(intervals, key=lambda row: (row.tier, row.start, row.end)):
        grouped.setdefault(item.tier, []).extend(
            char_spans(item.text, item.start, item.end)
        )
    return grouped


def gold_speaker_count(intervals: Sequence[TextInterval]) -> int:
    return len(
        {
            item.tier
            for item in intervals
            if item.text.strip() and normalized_text(item.text)
        }
    )
