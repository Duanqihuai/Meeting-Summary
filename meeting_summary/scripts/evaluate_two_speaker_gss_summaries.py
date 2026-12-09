"""Compare GSS-off/on meeting minutes for all AliMeeting 2-speaker sessions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv

from common.client import Client
from common.core import write_json
from scripts.evaluate_three_speaker_gss_summary import (
    JUDGE_SYSTEM_PROMPT,
    SUMMARY_SYSTEM_PROMPT,
    _average_judge,
    _baseline_segments,
    _deterministic_stats,
    _expand_with_evidence,
    _gss_segments,
    _judge_once,
    _parse_json_response,
    _read_json,
    _reference_segments,
    _summary_markdown,
    _transcript_text,
    _validate_minutes,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent.parent
DEFAULT_MEETINGS = (
    "R8009_M8018",
    "R8009_M8019",
    "R8009_M8020",
)
DEFAULT_RESULT_ROOT = (
    WORKSPACE_ROOT
    / "outputs"
    / "gss_toggle_full_dual_dataset_20261209"
)
DEFAULT_TEXTGRID_ROOT = (
    WORKSPACE_ROOT
    / "data"
    / "raw"
    / "alimeeting_eval"
    / "Eval_Ali"
    / "Eval_Ali_far"
    / "textgrid_dir"
)

TWO_SPEAKER_SUMMARY_PROMPT = SUMMARY_SYSTEM_PROMPT.replace(
    "尽量覆盖三名说话人的主要观点",
    "尽量覆盖两名说话人的主要观点",
)

SCORE_FIELDS = (
    "key_point_completeness",
    "factual_precision",
    "speaker_view_accuracy",
    "task_action_accuracy",
    "evidence_support",
    "hallucination_rate",
    "overall",
)
COUNT_FIELDS = (
    "unsupported_claim_count",
    "missing_important_point_count",
)


def _summarize(
    client: Client,
    *,
    label: str,
    segments: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    allowed = {str(row["id"]) for row in segments}
    transcript = _transcript_text(segments)
    error = ""
    for attempt in range(1, 6):
        started = time.perf_counter()
        raw = client.text(
            TWO_SPEAKER_SUMMARY_PROMPT,
            transcript + error,
        )
        try:
            result = _validate_minutes(
                _parse_json_response(raw),
                allowed,
            )
            print(
                f"{label} 纪要完成：{time.perf_counter() - started:.1f}s，"
                f"尝试 {attempt}",
                flush=True,
            )
            return result
        except Exception as exc:
            error = (
                "\n\n上次输出无效，请重新输出完整 JSON。错误："
                + f"{type(exc).__name__}: {exc}"
            )
            print(f"{label} 第 {attempt} 次纪要格式无效：{exc}", flush=True)
    raise RuntimeError(f"{label} 连续五次未生成有效纪要")


def _cached_summary(
    client: Client,
    *,
    path: Path,
    label: str,
    segments: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if path.is_file():
        cached = _read_json(path)
        try:
            return _validate_minutes(
                cached,
                {str(row["id"]) for row in segments},
            )
        except Exception as exc:
            print(f"{label} 缓存无效，将重新生成：{exc}", flush=True)
    summary = _summarize(client, label=label, segments=segments)
    write_json(path, summary)
    return summary


def _judge_cache_valid(
    payload: Mapping[str, Any],
    expected_mapping: Mapping[str, str],
) -> bool:
    if payload.get("mapping") != dict(expected_mapping):
        return False
    for label in expected_mapping:
        scores = payload.get(label)
        if not isinstance(scores, Mapping):
            return False
        if not all(
            isinstance(scores.get(field), (int, float))
            for field in SCORE_FIELDS
        ):
            return False
    return True


def _cached_judge(
    client: Client,
    *,
    path: Path,
    reference_transcript: str,
    left_name: str,
    left_summary: Mapping[str, Any],
    right_name: str,
    right_summary: Mapping[str, Any],
) -> dict[str, Any]:
    expected_mapping = {"X": left_name, "Y": right_name}
    if path.is_file():
        cached = _read_json(path)
        if _judge_cache_valid(cached, expected_mapping):
            return cached
        print(f"评委缓存无效，将重新评分：{path.name}", flush=True)
    judge = _judge_once(
        client,
        reference_transcript=reference_transcript,
        left_name=left_name,
        left_summary=left_summary,
        right_name=right_name,
        right_summary=right_summary,
    )
    write_json(path, judge)
    return judge


def _transcript_stats(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "segments": len(rows),
        "characters": sum(len(str(row["text"])) for row in rows),
        "duration_seconds": max(float(row["end"]) for row in rows),
        "speakers": sorted({str(row["speaker"]) for row in rows}),
    }


def _asr_metrics(
    records: Sequence[Mapping[str, Any]],
    meeting: str,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    method_names = {
        "baseline": "latest_route1",
        "gss": "gss_auto",
    }
    for label, method in method_names.items():
        rows = [
            row
            for row in records
            if row.get("dataset") == "AliMeeting"
            and row.get("meeting") == meeting
            and row.get("method") == method
        ]
        if not rows:
            raise RuntimeError(f"{meeting} 缺少 {label} 的 ASR 评测记录")
        ordinary_errors = sum(
            int(row["ordinary_error"]["errors"]) for row in rows
        )
        reference_tokens = sum(
            int(row["ordinary_error"]["reference_tokens"]) for row in rows
        )
        cp_errors = sum(int(row["cp_error"]["errors"]) for row in rows)
        true_positive = sum(
            int(row["overlap_detection"]["true_positive_frames"])
            for row in rows
        )
        hypothesis_overlap = sum(
            int(row["overlap_detection"]["hypothesis_overlap_frames"])
            for row in rows
        )
        reference_overlap = sum(
            int(row["overlap_detection"]["reference_overlap_frames"])
            for row in rows
        )
        output[label] = {
            "chunks": len(rows),
            "duration_seconds": sum(
                float(row["duration_seconds"]) for row in rows
            ),
            "cer": ordinary_errors / reference_tokens,
            "cpcer": cp_errors / reference_tokens,
            "overlap_f1": (
                2 * true_positive / (hypothesis_overlap + reference_overlap)
                if hypothesis_overlap + reference_overlap
                else None
            ),
        }
    return output


def _rate(value: Any, *, percent: bool = True) -> str:
    if value is None:
        return "N/A"
    if percent:
        return f"{100 * float(value):.2f}%"
    return f"{float(value):.2f}"


def _meeting_report(
    path: Path,
    *,
    meeting: str,
    transcript_stats: Mapping[str, Mapping[str, Any]],
    asr_metrics: Mapping[str, Mapping[str, Any]],
    deterministic: Mapping[str, Mapping[str, Any]],
    judge: Mapping[str, Mapping[str, Any]],
    baseline: Mapping[str, Any],
    gss: Mapping[str, Any],
) -> None:
    speakers = transcript_stats["reference"]["speakers"]
    lines = [
        f"# AliMeeting 两人会议纪要对比：{meeting}",
        "",
        f"参会人数：{len(speakers)}（{', '.join(speakers)}）。"
        "两份纪要使用同一文本模型和提示词，唯一变量是 01 级联处理的 "
        "GSS 开关。",
        "",
        "## 评估口径",
        "",
        "准确性参考是数据集提供的 TextGrid 人工转录。两轮匿名评委直接"
        "对照完整转录评分；参考转录不进入纪要生成。两份 ASR 均使用同一套"
        "逐块参考说话人映射，属于受控评测设置。",
        "",
        "| 输入 | 分段数 | 字数 |",
        "| --- | ---: | ---: |",
    ]
    for label, key in (
        ("参考 TextGrid", "reference"),
        ("GSS 关闭 ASR", "baseline"),
        ("GSS 打开 ASR", "gss"),
    ):
        stats = transcript_stats[key]
        lines.append(
            f"| {label} | {stats['segments']} | {stats['characters']} |"
        )
    lines.extend(
        [
            "",
            "## ASR 与重叠检测背景",
            "",
            "| 指标 | GSS 关闭 | GSS 打开 |",
            "| --- | ---: | ---: |",
            (
                f"| CER | {_rate(asr_metrics['baseline']['cer'])} "
                f"| {_rate(asr_metrics['gss']['cer'])} |"
            ),
            (
                f"| cpCER | {_rate(asr_metrics['baseline']['cpcer'])} "
                f"| {_rate(asr_metrics['gss']['cpcer'])} |"
            ),
            (
                f"| 重叠检测 F1 | "
                f"{_rate(asr_metrics['baseline']['overlap_f1'])} | "
                f"{_rate(asr_metrics['gss']['overlap_f1'])} |"
            ),
            "",
            "## 会议纪要主结果",
            "",
            "| 指标 | GSS 关闭 | GSS 打开 |",
            "| --- | ---: | ---: |",
        ]
    )
    judge_fields = (
        ("要点完整性", "key_point_completeness"),
        ("事实准确性", "factual_precision"),
        ("说话人观点准确性", "speaker_view_accuracy"),
        ("任务准确性", "task_action_accuracy"),
        ("证据支持", "evidence_support"),
        ("幻觉率（越低越好）", "hallucination_rate"),
        ("未支持/错误声明数（两轮并集）", "unsupported_claim_count"),
        ("遗漏重要点数（两轮并集）", "missing_important_point_count"),
        ("总体", "overall"),
    )
    for label, key in judge_fields:
        lines.append(
            f"| {label} | "
            f"{_rate(judge['baseline'].get(key), percent=False)} | "
            f"{_rate(judge['gss'].get(key), percent=False)} |"
        )
    lines.extend(
        [
            "",
            "| 机械检查 | GSS 关闭 | GSS 打开 |",
            "| --- | ---: | ---: |",
        ]
    )
    for label, key in (
        ("证据编号有效性", "evidence_validity"),
        ("观点与引用说话人一致", "speaker_view_evidence_match"),
        ("任务负责人与引用一致", "task_owner_evidence_match"),
    ):
        lines.append(
            f"| {label} | "
            f"{_rate(deterministic['baseline'].get(key))} | "
            f"{_rate(deterministic['gss'].get(key))} |"
        )
    lines.extend(
        [
            "",
            "问题数是两轮评审文本的并集，近似重复项尚未做语义去重。"
            "大模型评委不能替代人工事实核查。",
            "",
        ]
    )
    lines.extend(_summary_markdown("GSS 关闭纪要", baseline))
    lines.extend(_summary_markdown("GSS 打开纪要", gss))
    path.write_text("\n".join(lines), encoding="utf-8")


def _run_meeting(
    client: Client,
    *,
    meeting: str,
    textgrid_root: Path,
    result_root: Path,
    out: Path,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    meeting_out = out / meeting
    meeting_out.mkdir(parents=True, exist_ok=True)
    textgrid = textgrid_root / f"{meeting}.TextGrid"
    reference = _reference_segments(textgrid)
    baseline = _baseline_segments(result_root, meeting)
    gss = _gss_segments(result_root, meeting)
    if not reference or not baseline or not gss:
        raise RuntimeError(f"{meeting} 参考或 ASR 转写为空")

    transcripts = {
        "reference": reference,
        "baseline": baseline,
        "gss": gss,
    }
    for name, rows in transcripts.items():
        write_json(meeting_out / f"{name}_segments.json", rows)

    reference_speakers = {
        str(row["speaker"]) for row in reference
    }
    if len(reference_speakers) != 2:
        raise RuntimeError(
            f"{meeting} 不是两人会议：{sorted(reference_speakers)}"
        )

    evidence = {
        name: {str(row["id"]): row for row in rows}
        for name, rows in transcripts.items()
    }
    baseline_summary = _cached_summary(
        client,
        path=meeting_out / "summary_baseline.json",
        label=f"{meeting} / GSS 关闭",
        segments=baseline,
    )
    gss_summary = _cached_summary(
        client,
        path=meeting_out / "summary_gss.json",
        label=f"{meeting} / GSS 打开",
        segments=gss,
    )
    deterministic = {
        "baseline": _deterministic_stats(
            baseline_summary,
            evidence["baseline"],
        ),
        "gss": _deterministic_stats(
            gss_summary,
            evidence["gss"],
        ),
    }
    reference_transcript = _transcript_text(reference)
    first = _cached_judge(
        client,
        path=meeting_out / "judge_order_1.json",
        reference_transcript=reference_transcript,
        left_name="gss",
        left_summary=_expand_with_evidence(gss_summary, evidence["gss"]),
        right_name="baseline",
        right_summary=_expand_with_evidence(
            baseline_summary,
            evidence["baseline"],
        ),
    )
    second = _cached_judge(
        client,
        path=meeting_out / "judge_order_2.json",
        reference_transcript=reference_transcript,
        left_name="baseline",
        left_summary=_expand_with_evidence(
            baseline_summary,
            evidence["baseline"],
        ),
        right_name="gss",
        right_summary=_expand_with_evidence(gss_summary, evidence["gss"]),
    )
    judge = _average_judge([first, second])
    transcript_stats = {
        name: _transcript_stats(rows) for name, rows in transcripts.items()
    }
    asr_metrics = _asr_metrics(records, meeting)
    result = {
        "meeting": meeting,
        "speaker_count": len(reference_speakers),
        "reference_basis": {
            "type": "TextGrid transcript",
            "description": (
                "Dataset-provided time- and speaker-annotated TextGrid "
                "transcript; direct factual reference for both judge rounds."
            ),
        },
        "speaker_identity_alignment": (
            "per-chunk reference permutation applied identically to both "
            "methods for controlled summary evaluation"
        ),
        "transcript_stats": transcript_stats,
        "asr_metrics": asr_metrics,
        "deterministic": deterministic,
        "llm_judge": judge,
        "limitations": [
            "The judge is same-provider and requires human verification.",
            "Issue counts are unions of two rounds without semantic deduplication.",
            "Speaker identity is controlled by reference mapping for evaluation.",
        ],
    }
    write_json(meeting_out / "metrics.json", result)
    _meeting_report(
        meeting_out / "report.md",
        meeting=meeting,
        transcript_stats=transcript_stats,
        asr_metrics=asr_metrics,
        deterministic=deterministic,
        judge=judge,
        baseline=baseline_summary,
        gss=gss_summary,
    )
    return result


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _aggregate(
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    methods = {
        "baseline": {},
        "gss": {},
    }
    for method in methods:
        scores = {
            field: [
                float(result["llm_judge"][method][field])
                for result in results
                if result["llm_judge"][method].get(field) is not None
            ]
            for field in SCORE_FIELDS
        }
        methods[method]["scores"] = {
            field: _mean(values) for field, values in scores.items()
        }
        methods[method]["issue_counts"] = {
            "unsupported_total": sum(
                int(
                    result["llm_judge"][method][
                        "unsupported_claim_count"
                    ]
                )
                for result in results
            ),
            "missing_total": sum(
                int(
                    result["llm_judge"][method][
                        "missing_important_point_count"
                    ]
                )
                for result in results
            ),
            "unsupported_mean_per_meeting": _mean([
                float(
                    result["llm_judge"][method][
                        "unsupported_claim_count"
                    ]
                )
                for result in results
            ]),
            "missing_mean_per_meeting": _mean([
                float(
                    result["llm_judge"][method][
                        "missing_important_point_count"
                    ]
                )
                for result in results
            ]),
        }
        methods[method]["speaker_view_items_total"] = sum(
            int(
                result["deterministic"][method]["speaker_view_items"]
            )
            for result in results
        )
        methods[method]["task_items_total"] = sum(
            int(
                result["deterministic"][method]["item_counts"][
                    "tasks"
                ]
            )
            for result in results
        )

    deltas = {
        field: (
            methods["gss"]["scores"][field]
            - methods["baseline"]["scores"][field]
        )
        for field in SCORE_FIELDS
        if methods["gss"]["scores"][field] is not None
        and methods["baseline"]["scores"][field] is not None
    }
    return {
        "meeting_count": len(results),
        "aggregation": "macro-average across meetings",
        "methods": methods,
        "delta_gss_minus_baseline": deltas,
    }


def _aggregate_report(
    path: Path,
    *,
    results: Sequence[Mapping[str, Any]],
    aggregate: Mapping[str, Any],
) -> None:
    total_minutes = sum(
        float(result["transcript_stats"]["reference"]["duration_seconds"])
        for result in results
    ) / 60
    lines = [
        "# AliMeeting 两人会议纪要：GSS 开关全量对比",
        "",
        f"覆盖 AliMeeting Eval 全部 {len(results)} 场两人会议，"
        f"共 {total_minutes:.2f} 分钟。",
        "",
        "主要准确性参考是各会议数据集的 TextGrid 人工转录。两轮匿名评委"
        "直接对照完整转录评分；参考转录不进入纪要生成。会议分数采用"
        "逐会议宏平均，不对条目做混合加权。",
        "",
        "## 总体结果",
        "",
        "| 指标 | GSS 关闭 | GSS 打开 | 差值（开-关） |",
        "| --- | ---: | ---: | ---: |",
    ]
    score_labels = (
        ("要点完整性", "key_point_completeness"),
        ("事实准确性", "factual_precision"),
        ("说话人观点准确性", "speaker_view_accuracy"),
        ("任务准确性", "task_action_accuracy"),
        ("证据支持", "evidence_support"),
        ("幻觉率（越低越好）", "hallucination_rate"),
        ("总体", "overall"),
    )
    for label, field in score_labels:
        baseline = aggregate["methods"]["baseline"]["scores"][field]
        gss = aggregate["methods"]["gss"]["scores"][field]
        delta = aggregate["delta_gss_minus_baseline"].get(field)
        lines.append(
            f"| {label} | {_rate(baseline, percent=False)} "
            f"| {_rate(gss, percent=False)} "
            f"| {delta:+.2f} |"
        )
    for label, field in (
        ("未支持/错误声明总数", "unsupported_total"),
        ("遗漏重要点总数", "missing_total"),
    ):
        baseline = aggregate["methods"]["baseline"]["issue_counts"][field]
        gss = aggregate["methods"]["gss"]["issue_counts"][field]
        lines.append(
            f"| {label} | {baseline} | {gss} | {gss - baseline:+d} |"
        )
    lines.extend(
        [
            "",
            f"问题总数是 {len(results)} 场会议两轮评审文本并集后的直接"
            "相加；近似重复问题尚未做跨会议语义去重。",
            "",
            "## 逐会议结果",
            "",
            "| 会议 | cpCER 关 / 开 | 观点准确性 关 / 开 "
            "| 任务准确性 关 / 开 | 总体 关 / 开 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for result in results:
        baseline_judge = result["llm_judge"]["baseline"]
        gss_judge = result["llm_judge"]["gss"]
        baseline_asr = result["asr_metrics"]["baseline"]
        gss_asr = result["asr_metrics"]["gss"]
        meeting = result["meeting"]
        lines.append(
            f"| [{meeting}]({meeting}/report.md) "
            f"| {_rate(baseline_asr['cpcer'])} / "
            f"{_rate(gss_asr['cpcer'])} "
            f"| {_rate(baseline_judge['speaker_view_accuracy'], percent=False)} / "
            f"{_rate(gss_judge['speaker_view_accuracy'], percent=False)} "
            f"| {_rate(baseline_judge['task_action_accuracy'], percent=False)} / "
            f"{_rate(gss_judge['task_action_accuracy'], percent=False)} "
            f"| {_rate(baseline_judge['overall'], percent=False)} / "
            f"{_rate(gss_judge['overall'], percent=False)} |"
        )

    baseline_overall = aggregate["methods"]["baseline"]["scores"]["overall"]
    gss_overall = aggregate["methods"]["gss"]["scores"]["overall"]
    overall_delta = gss_overall - baseline_overall
    gss_wins = sum(
        1
        for result in results
        if result["llm_judge"]["gss"]["overall"]
        > result["llm_judge"]["baseline"]["overall"]
    )
    baseline_wins = sum(
        1
        for result in results
        if result["llm_judge"]["gss"]["overall"]
        < result["llm_judge"]["baseline"]["overall"]
    )
    ties = len(results) - gss_wins - baseline_wins
    if overall_delta > 0:
        summary = "GSS 打开后的宏观总体分数更高，但需要结合逐会议结果判断一致性。"
    elif overall_delta < 0:
        summary = "GSS 打开后的宏观总体分数更低，说明逐人转写变好不一定带来更好的摘要。"
    else:
        summary = "两种方法的宏观总体分数相同，差异主要体现在分项和单场会议。"
    lines.extend(
        [
            "",
            "## 结论",
            "",
            f"- 宏观总体：GSS 关闭 {baseline_overall:.2f}，"
            f"GSS 打开 {gss_overall:.2f}，差值 {overall_delta:+.2f}。",
            f"- 逐会议胜负：GSS 打开 {gss_wins} 场，"
            f"GSS 关闭 {baseline_wins} 场，持平 {ties} 场。",
            f"- {summary}",
            "- cpCER 衡量全文逐字符和说话人错误；摘要评分只衡量被选出的"
            "语义要点，两者不能按同一尺度解释。",
            "- 评委来自同一模型提供商，结果为描述性证据，不能替代人工核查。",
            "",
            "## 复现与产物",
            "",
            "- 汇总指标：`metrics.json`",
            "- 每场完整纪要及证据编号：各会议子目录下的 `report.md`",
            "- 原始模型调用：`raw_calls.json`",
            "- 脚本：`meeting_summary/scripts/evaluate_two_speaker_gss_summaries.py`",
            "- 缓存可断点续跑；已存在的有效摘要和评委结果不会重复调用。",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _call_key(call: Mapping[str, Any]) -> str:
    request_id = call.get("request_id")
    if request_id:
        return f"id:{request_id}"
    return json.dumps(call, ensure_ascii=False, sort_keys=True)


def _merge_calls(
    existing: Sequence[Mapping[str, Any]],
    current: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for call in list(existing) + list(current):
        merged[_call_key(call)] = dict(call)
    return list(merged.values())


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--meetings",
        nargs="+",
        default=list(DEFAULT_MEETINGS),
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=DEFAULT_RESULT_ROOT,
    )
    parser.add_argument(
        "--textgrid-root",
        type=Path,
        default=DEFAULT_TEXTGRID_ROOT,
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    records = _read_json(args.result_root / "all_records.json")
    client = Client("TEXT")
    raw_calls_path = args.out / "raw_calls.json"
    existing_calls = (
        _read_json(raw_calls_path) if raw_calls_path.is_file() else []
    )
    results = []
    try:
        for index, meeting in enumerate(args.meetings, start=1):
            print(
                f"[{index}/{len(args.meetings)}] 开始 {meeting}",
                flush=True,
            )
            result = _run_meeting(
                client,
                meeting=meeting,
                textgrid_root=args.textgrid_root,
                result_root=args.result_root,
                out=args.out,
                records=records,
            )
            results.append(result)
            print(
                f"{meeting} 完成：总体 {result['llm_judge']['baseline']['overall']:.2f}"
                f" -> {result['llm_judge']['gss']['overall']:.2f}",
                flush=True,
            )
    finally:
        merged_calls = _merge_calls(existing_calls, client.calls)
        if merged_calls:
            write_json(raw_calls_path, merged_calls)
        elif not raw_calls_path.is_file():
            write_json(raw_calls_path, [])

    aggregate = _aggregate(results)
    metrics = {
        "dataset": "AliMeeting",
        "scope": "all two-speaker Eval sessions",
        "meetings": [result["meeting"] for result in results],
        "reference_basis": {
            "type": "TextGrid transcript",
            "description": (
                "Each dataset TextGrid transcript is used directly by both "
                "anonymous judge rounds and does not enter summary generation."
            ),
        },
        "summary_prompt": "two-speaker variant of the controlled GSS prompt",
        "aggregate": aggregate,
        "per_meeting": {
            result["meeting"]: result for result in results
        },
        "limitations": [
            "The same-provider LLM judge requires human verification.",
            "Scores are macro-averaged across only three two-speaker meetings.",
            "Speaker identity uses reference mapping for controlled evaluation.",
            "Issue counts are unions of two rounds without semantic deduplication.",
        ],
    }
    write_json(args.out / "metrics.json", metrics)
    _aggregate_report(
        args.out / "report.md",
        results=results,
        aggregate=aggregate,
    )
    print(f"完成：{args.out.resolve() / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
