"""Reference-based quality metrics for Chinese meeting transcription and summaries.

CER is character-level. WER uses jieba tokenization for Chinese text.
ROUGE-L is computed at character level so it works without language-specific
word tokenization. Metrics are only meaningful when the supplied references
belong to the same audio/meeting as the selected run.
"""
from __future__ import annotations

import re
from jiwer import cer, wer


def normalize(text: str) -> str:
    """Keep letters, digits and CJK characters; remove spaces/punctuation."""
    return re.sub(
        r"[^\w\u3400-\u4dbf\u4e00-\u9fff]",
        "",
        str(text).lower(),
        flags=re.UNICODE,
    ).replace("_", "")


def _tokens(text: str) -> list[str]:
    cleaned = str(text).lower()
    if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", cleaned):
        try:
            import jieba
        except ImportError as exc:
            raise ImportError(
                "中文 WER 需要 jieba，请执行：python -m pip install jieba"
            ) from exc
        values = jieba.lcut(cleaned)
        return [
            token.strip()
            for token in values
            if token.strip()
            and re.search(r"[\w\u3400-\u4dbf\u4e00-\u9fff]", token)
        ]
    return re.findall(r"[a-z0-9]+", cleaned)


def calculate_cer(reference: str, prediction: str) -> float:
    ref = normalize(reference)
    hyp = normalize(prediction)
    if not ref:
        raise ValueError("标准转写为空，无法计算 CER")
    return round(float(cer(ref, hyp)), 4)


def calculate_wer(reference: str, prediction: str) -> float:
    """Token error rate; Chinese is segmented with jieba."""
    ref = _tokens(reference)
    hyp = _tokens(prediction)
    if not ref:
        raise ValueError("标准转写为空，无法计算 WER")
    return round(float(wer(" ".join(ref), " ".join(hyp))), 4)


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Memory-efficient longest common subsequence length."""
    if len(a) < len(b):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, 1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def calculate_rouge_l(reference: str, prediction: str) -> dict[str, float]:
    """Character-level ROUGE-L precision, recall and F1."""
    ref = list(normalize(reference))
    hyp = list(normalize(prediction))
    if not ref:
        raise ValueError("参考摘要为空，无法计算 ROUGE-L")
    if not hyp:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    common = _lcs_length(ref, hyp)
    precision = common / len(hyp)
    recall = common / len(ref)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def calculate_quality(
    reference_transcript: str | None = None,
    predicted_transcript: str | None = None,
    reference_summary: str | None = None,
    predicted_summary: str | None = None,
) -> dict:
    """Calculate only the metrics supported by the references supplied."""
    result = {}
    if reference_transcript is not None:
        if predicted_transcript is None:
            raise ValueError("所选运行记录中没有可用的转写文本")
        result["cer"] = calculate_cer(reference_transcript, predicted_transcript)
        try:
            result["wer"] = calculate_wer(reference_transcript, predicted_transcript)
            result["wer_note"] = None
        except ImportError as exc:
            result["wer"] = None
            result["wer_note"] = str(exc)
    if reference_summary is not None:
        if predicted_summary is None:
            raise ValueError("所选运行记录中没有可用的摘要文本")
        result["rouge_l"] = calculate_rouge_l(
            reference_summary, predicted_summary
        )
    return result
