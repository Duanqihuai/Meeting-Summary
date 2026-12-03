"""
MeetMind Gradio backend adapter.

The web UI delegates all processing to the project's existing run.py entry point.
It does not reimplement ASR, diarization, Qwen audio inference, or summarization.
"""
from __future__ import annotations

import json
import hashlib
import html
import os
import re
import subprocess
import sys
import time
import uuid
import wave
import zipfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "gradio_runs"
MANIFEST_ROOT = PROJECT_ROOT / "outputs" / "gradio_manifests"

load_dotenv(PROJECT_ROOT / ".env")

TASKS = ("联合转写与摘要", "仅转写", "仅摘要")


def _uploaded_file(value: str | os.PathLike | None, label: str) -> Path:
    if not value:
        raise ValueError(f"请先上传{label}")
    path = Path(str(value)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label}不存在或不是文件：{path}")
    return path


def _new_run_id(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def _audio_duration(path: Path | None) -> float | None:
    """Return measured duration where possible; never invent a duration."""
    if not path or not path.is_file():
        return None
    try:
        import soundfile as sf
        info = sf.info(str(path))
        if info.frames and info.samplerate:
            return round(float(info.frames) / float(info.samplerate), 3)
    except Exception:
        pass
    try:
        with wave.open(str(path), "rb") as audio:
            if audio.getframerate():
                return round(audio.getnframes() / audio.getframerate(), 3)
    except Exception:
        pass
    try:
        completed = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=15, check=True,
        )
        duration = float(completed.stdout.strip())
        return round(duration, 3) if duration > 0 else None
    except Exception:
        return None


def _segments_to_transcript(segments: Any) -> str:
    if not isinstance(segments, list):
        return ""
    lines = []
    for item in segments:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        start = item.get("start")
        end = item.get("end")
        speaker = item.get("speaker") or "未知说话人"
        if isinstance(start, (int, float)) and isinstance(end, (int, float)):
            lines.append(f"[{start:.2f}–{end:.2f} 秒] {speaker}: {text}")
        else:
            lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def _make_zip(run_dir: Path, run_id: str) -> str | None:
    if not run_dir.is_dir():
        return None
    archive = OUTPUT_ROOT / f"{run_id}.zip"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in run_dir.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(run_dir))
    return str(archive) if archive.is_file() else None


def _collect_result(
    run_dir: Path,
    run_id: str,
    route_name: str,
    command_log: str,
    return_code: int,
    audio_path: Path | None = None,
    cli_elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    summary_path = run_dir / "summary.md"
    transcript_path = run_dir / "transcript.txt"
    segments_path = run_dir / "segments.json"
    result_path = run_dir / "result.json"
    summary_json_path = run_dir / "summary.json"

    result_json = _read_json(result_path) if result_path.exists() else {}
    segments = _read_json(segments_path) if segments_path.exists() else None
    summary_json = (
        _read_json(summary_json_path) if summary_json_path.exists() else None
    )

    summary = (
        summary_path.read_text(encoding="utf-8", errors="replace")
        if summary_path.exists() else ""
    )
    if not summary and isinstance(result_json, dict):
        summary = str(result_json.get("summary") or "")

    transcript = (
        transcript_path.read_text(encoding="utf-8", errors="replace")
        if transcript_path.exists() else ""
    )
    if not transcript and isinstance(result_json, dict):
        transcript = str(result_json.get("transcript") or "")
    if not transcript:
        transcript = _segments_to_transcript(segments)

    metadata: dict[str, Any] = {
        "route_name": route_name,
        "run_id": run_id,
        "return_code": return_code,
        "output_directory": str(run_dir),
        "artifacts": sorted(p.name for p in run_dir.iterdir()) if run_dir.is_dir() else [],
    }
    for filename in ("run.json", "speech_run.json", "metrics.json", "result.json"):
        path = run_dir / filename
        if path.exists():
            data = _read_json(path)
            if data is not None:
                metadata[filename] = data

    run_meta = metadata.get("run.json", {})
    duration = None
    if isinstance(run_meta, dict):
        duration = (
            run_meta.get("audio_seconds")
            or run_meta.get("audio_duration_seconds")
        )
    if not duration and isinstance(result_json, dict):
        duration = (
            result_json.get("audio_seconds")
            or result_json.get("audio_duration_seconds")
        )
    if not duration:
        duration = _audio_duration(audio_path)
    metadata["audio_duration_seconds"] = duration
    metadata["cli_elapsed_seconds"] = cli_elapsed_seconds
    # Persist measured duration: uploaded Gradio temporary files may disappear.
    (run_dir / "gradio_metrics.json").write_text(json.dumps({
        "audio_duration_seconds": duration,
        "cli_elapsed_seconds": cli_elapsed_seconds,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata["artifacts"] = sorted(p.name for p in run_dir.iterdir())

    archive = _make_zip(run_dir, run_id)
    return {
        "status": f"✓ {route_name}处理完成，结果已保存。",
        "transcript": transcript,
        "summary": summary,
        "segments": segments if isinstance(segments, list) else [],
        "summary_json": summary_json if isinstance(summary_json, dict) else {},
        "metadata": metadata,
        "log": command_log[-30000:],
        "archive": archive,
    }


def _run_cli(
    route_name: str,
    run_id: str,
    args: list[str],
    timeout_seconds: int = 3600,
    audio_path: Path | None = None,
) -> dict[str, Any]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = OUTPUT_ROOT / run_id
    command = [sys.executable, "-u", str(PROJECT_ROOT / "run.py"), *args,
               "--out", str(run_dir)]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        raise RuntimeError(
            f"{route_name}运行超时（{timeout_seconds}秒）。\n"
            f"{stdout}\n{stderr}"
        ) from exc

    cli_elapsed = time.perf_counter() - started
    log = (
        f"$ {' '.join(command)}\n\n"
        f"===== STDOUT =====\n{completed.stdout or ''}\n"
        f"===== STDERR =====\n{completed.stderr or ''}"
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{route_name}运行失败，退出码：{completed.returncode}\n\n"
            f"{log[-20000:]}"
        )
    if not run_dir.is_dir():
        raise RuntimeError(
            f"{route_name}命令返回成功，但没有找到结果目录：{run_dir}\n{log[-12000:]}"
        )
    return _collect_result(
        run_dir, run_id, route_name, log, completed.returncode, audio_path, cli_elapsed
    )


def run_route1(
    audio_path: str,
    language: str = "zh",
    device: str = "cpu",
    no_diarization: bool = False,
) -> dict[str, Any]:
    audio = _uploaded_file(audio_path, "路线一音频")
    if language not in ("zh", "en", "auto"):
        raise ValueError("语言参数必须是 zh、en 或 auto")
    if device not in ("cpu", "cuda"):
        raise ValueError("设备参数必须是 cpu 或 cuda")

    run_id = _new_run_id("route1")
    args = [
        "--route", "1",
        "--audio", str(audio),
        "--asr-model", "sensevoice-small",
        "--device", device,
        "--language", language,
    ]
    if no_diarization:
        args.append("--no-diarization")
    return _run_cli(
        "01 级联处理", run_id, args, audio_path=audio
    )


def run_route2(audio_path: str, task: str = "联合转写与摘要") -> dict[str, Any]:
    audio = _uploaded_file(audio_path, "路线二音频")
    if task not in TASKS:
        raise ValueError(f"不支持的任务模式：{task}")
    run_id = _new_run_id("route2")
    args = [
        "--route", "2",
        "--audio", str(audio),
        "--task", task,
    ]
    return _run_cli(
        "02 原生语音大模型", run_id, args, audio_path=audio
    )


def run_route3(
    track_a_path: str,
    track_b_path: str,
    speaker_a: str = "SPEAKER_A",
    speaker_b: str = "SPEAKER_B",
    offset_a: float = 0.0,
    offset_b: float = 0.0,
    language: str = "zh",
    device: str = "cpu",
) -> dict[str, Any]:
    track_a = _uploaded_file(track_a_path, "参与者 A 录音")
    track_b = _uploaded_file(track_b_path, "参与者 B 录音")
    speaker_a = str(speaker_a).strip()
    speaker_b = str(speaker_b).strip()
    if not speaker_a or not speaker_b:
        raise ValueError("两条录音的说话人标签都不能为空")
    if speaker_a == speaker_b:
        raise ValueError("两条独立录音必须使用不同的说话人标签")
    offset_a, offset_b = float(offset_a), float(offset_b)
    if offset_a < 0 or offset_b < 0:
        raise ValueError("时间偏移必须大于或等于 0")
    if language not in ("zh", "en", "auto"):
        raise ValueError("语言参数必须是 zh、en 或 auto")
    if device not in ("cpu", "cuda"):
        raise ValueError("设备参数必须是 cpu 或 cuda")

    run_id = _new_run_id("route3")
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = MANIFEST_ROOT / f"{run_id}.json"
    manifest = {
        "recording_type": "independent_speaker_tracks",
        "tracks": [
            {"path": str(track_a), "speaker": speaker_a, "offset_seconds": offset_a},
            {"path": str(track_b), "speaker": speaker_b, "offset_seconds": offset_b},
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    args = [
        "--route", "3",
        "--manifest", str(manifest_path),
        "--asr-model", "sensevoice-small",
        "--device", device,
        "--language", language,
    ]
    return _run_cli("03 多音轨", run_id, args)




def _performance_records() -> list[dict[str, Any]]:
    """Load completed real runs for routes 1 and 2 only."""
    output_root = PROJECT_ROOT / "outputs"
    candidates: list[Path] = []
    seen: set[str] = set()

    for root in (output_root, OUTPUT_ROOT):
        if not root.is_dir():
            continue
        for child in root.iterdir():
            if not child.is_dir():
                continue
            if child.name in {"gradio_runs", "gradio_manifests", "evaluation"}:
                continue
            key = str(child.resolve()).casefold()
            if key not in seen:
                seen.add(key)
                candidates.append(child)

    records: list[dict[str, Any]] = []
    for run_dir in candidates:
        run_path = run_dir / "run.json"
        if not run_path.is_file():
            continue
        data = _read_json(run_path)
        if not isinstance(data, dict):
            continue

        route = str(data.get("route", ""))
        if route not in {"1", "2"}:
            continue
        if data.get("status") != "completed" or data.get("is_mock") is True:
            continue

        saved = _read_json(run_dir / "gradio_metrics.json") or {}
        result_data = _read_json(run_dir / "result.json") or {}

        duration = (
            data.get("audio_seconds")
            or data.get("audio_duration_seconds")
            or saved.get("audio_duration_seconds")
            or result_data.get("audio_seconds")
            or result_data.get("audio_duration_seconds")
        )
        if not duration:
            source = data.get("source") or result_data.get("source")
            if source:
                source_path = Path(str(source))
                if not source_path.is_absolute():
                    source_path = PROJECT_ROOT / source_path
                duration = _audio_duration(source_path)

        elapsed = (
            data.get("elapsed_seconds")
            or data.get("total_elapsed_seconds")
            or result_data.get("elapsed_seconds")
            or result_data.get("total_elapsed_seconds")
        )
        elapsed_basis = "run.json 端到端耗时"
        if not elapsed:
            elapsed = saved.get("cli_elapsed_seconds")
            elapsed_basis = "Gradio CLI 墙钟耗时（含启动开销）"

        try:
            duration_value = float(duration) if duration is not None else None
            elapsed_value = float(elapsed) if elapsed is not None else None
        except (TypeError, ValueError):
            duration_value, elapsed_value = None, None

        if duration_value is not None and duration_value <= 0:
            duration_value = None
        if elapsed_value is not None and elapsed_value <= 0:
            elapsed_value = None

        rtf = (
            elapsed_value / duration_value
            if elapsed_value is not None and duration_value is not None
            else None
        )

        diarization = data.get("diarization") or {}
        speakers = diarization.get("num_speakers_detected")
        if speakers is None:
            speakers = data.get("num_speakers_detected")
        if speakers is None and route == "1":
            speakers_text = (
                "未启用" if data.get("diarization_enabled") is False
                else "未记录"
            )
        elif speakers is None:
            speakers_text = "原生模型不提供"
        else:
            speakers_text = str(speakers)

        created = str(data.get("created_utc") or "")[:19].replace("T", " ")
        source_hash = (
            data.get("source_sha256")
            or result_data.get("source_sha256")
            or ""
        )
        model = (
            data.get("asr_model")
            or (data.get("asr") or {}).get("model_name")
            if route == "1"
            else data.get("audio_model") or data.get("model")
            or result_data.get("audio_model") or result_data.get("model")
        )
        records.append({
            "route": route,
            "route_name": "01 级联处理" if route == "1" else "02 原生语音大模型",
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "audio_seconds": duration_value,
            "elapsed_seconds": elapsed_value,
            "rtf": rtf,
            "elapsed_basis": elapsed_basis,
            "speakers": speakers_text,
            "created": created or "—",
            "source_sha256": str(source_hash),
            "model": str(model or "未记录"),
        })

    records.sort(key=lambda item: item["created"], reverse=True)
    return records


def _performance_table_rows(records: list[dict[str, Any]]) -> list[list[str]]:
    rows = []
    for item in records:
        duration = item["audio_seconds"]
        elapsed = item["elapsed_seconds"]
        rtf = item["rtf"]
        rows.append([
            item["route_name"],
            item["run_id"],
            f"{duration:.2f}" if duration is not None else "未记录",
            f"{elapsed:.2f}" if elapsed is not None else "未记录",
            f"{rtf:.4f}" if rtf is not None else "未记录",
            item["speakers"],
            item["model"],
            item["created"],
        ])
    return rows


def _mean(values: list[float]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return sum(clean) / len(clean) if clean else None


def _speed_dashboard_html(records: list[dict[str, Any]]) -> str:
    by_route = {
        route: [item for item in records if item["route"] == route]
        for route in ("1", "2")
    }
    stats = {}
    for route, items in by_route.items():
        stats[route] = {
            "count": len(items),
            "elapsed": _mean([
                item["elapsed_seconds"] for item in items
                if item["elapsed_seconds"] is not None
            ]),
            "rtf": _mean([
                item["rtf"] for item in items if item["rtf"] is not None
            ]),
        }

    # Only compare route speed directly when both routes processed the same
    # source audio (identified by SHA256).
    paired: dict[str, dict[str, list[float]]] = {}
    for item in records:
        source_hash = item["source_sha256"]
        if not source_hash or item["rtf"] is None:
            continue
        paired.setdefault(source_hash, {}).setdefault(item["route"], []).append(item["rtf"])
    paired_values = [
        (values["1"], values["2"])
        for values in paired.values()
        if values.get("1") and values.get("2")
    ]
    paired_rtf_1 = _mean([_mean(pair[0]) for pair in paired_values])
    paired_rtf_2 = _mean([_mean(pair[1]) for pair in paired_values])

    def fmt(value: float | None, suffix: str = "") -> str:
        return f"{value:.3f}{suffix}" if value is not None else "待积累"

    max_rtf = max(
        [v for v in (paired_rtf_1, paired_rtf_2) if v is not None] or [1.0]
    )
    width_1 = max(3, min(100, (paired_rtf_1 or 0) / max_rtf * 100))
    width_2 = max(3, min(100, (paired_rtf_2 or 0) / max_rtf * 100))

    if paired_values and paired_rtf_1 is not None and paired_rtf_2 is not None:
        if abs(paired_rtf_1 - paired_rtf_2) < 1e-9:
            winner = "两条路线的平均 RTF 相同"
        else:
            winner = (
                "路线一平均 RTF 更低"
                if paired_rtf_1 < paired_rtf_2
                else "路线二平均 RTF 更低"
            )
        paired_note = (
            f"已找到 {len(paired_values)} 组相同音频（SHA256 一致）的路线配对。"
            f"配对平均 RTF：路线一 {paired_rtf_1:.4f}，路线二 {paired_rtf_2:.4f}；{winner}。"
        )
        chart = f"""
        <div class="eval-chart">
          <div class="eval-chart-title">同一音频的平均实时率（RTF，越低越快）</div>
          <div class="eval-bar-row"><span>路线一</span><div class="eval-bar-track"><div class="eval-bar route-one" style="width:{width_1:.1f}%"></div></div><b>{paired_rtf_1:.4f}</b></div>
          <div class="eval-bar-row"><span>路线二</span><div class="eval-bar-track"><div class="eval-bar route-two" style="width:{width_2:.1f}%"></div></div><b>{paired_rtf_2:.4f}</b></div>
          <div class="eval-chart-note">{html.escape(paired_note)}</div>
        </div>
        """
    else:
        paired_note = (
            "尚未找到两条路线对同一音频的完整配对记录。"
            "请使用相同音频分别运行路线一和路线二；在配对完成前不判定哪条路线更快。"
        )
        chart = f"""
        <div class="eval-chart">
          <div class="eval-chart-title">同一音频的平均实时率（RTF）</div>
          <div class="eval-chart-note">{html.escape(paired_note)}</div>
        </div>
        """

    cards = []
    for route, title in (("1", "01 级联处理"), ("2", "02 原生语音大模型")):
        item = stats[route]
        cards.append(f"""
        <div class="eval-card">
          <div class="label">{title}</div>
          <div class="value">{item['count']} 次</div>
          <div class="sub">平均总耗时：{fmt(item['elapsed'], ' 秒')}</div>
          <div class="sub">平均 RTF：{fmt(item['rtf'])}</div>
        </div>
        """)
    return (
        '<div class="eval-cards">'
        + "".join(cards)
        + f"""
        <div class="eval-card">
          <div class="label">同音频配对数</div>
          <div class="value">{len(paired_values)}</div>
          <div class="sub">按输入音频 SHA256 匹配</div>
        </div>
        <div class="eval-card">
          <div class="label">速度评价口径</div>
          <div class="value">端到端</div>
          <div class="sub">总耗时 ÷ 音频时长 = RTF</div>
        </div>
        </div>
        """
        + chart
    )


def list_performance_runs() -> tuple[list[list[str]], str]:
    """Compatibility helper: completed route-1/route-2 runs only."""
    records = _performance_records()
    rows = _performance_table_rows(records)
    note = (
        f"读取到 {len(records)} 条路线一/路线二完整运行记录；路线三、演示记录和纯文本摘要记录已排除。"
        "总耗时优先读取 run.json 的端到端 elapsed_seconds；RTF=总耗时÷音频时长。"
        "质量指标不会凭空估算，需要在页面文本框中输入对应音频的人工参考转写和参考摘要。"
    )
    return rows, note


def performance_dashboard():
    records = _performance_records()
    rows = _performance_table_rows(records)
    note = (
        f"读取到 {len(records)} 条路线一/路线二完整运行记录。"
        "速度比较仅在两条路线输入音频 SHA256 一致时作直接结论；"
        "路线三、演示数据和纯文本摘要记录均不纳入统计。"
    )
    route1_choices = [
        (f"{item['run_id']} · {item['audio_seconds'] or '时长未知'} 秒", item["run_id"])
        for item in records if item["route"] == "1"
    ]
    route2_choices = [
        (f"{item['run_id']} · {item['audio_seconds'] or '时长未知'} 秒", item["run_id"])
        for item in records if item["route"] == "2"
    ]
    return (
        _speed_dashboard_html(records),
        rows,
        note,
        route1_choices,
        route2_choices,
    )


def _read_run_transcript(run_dir: Path) -> str:
    segments = _read_json(run_dir / "segments.json")
    if isinstance(segments, list):
        texts = [
            str(item.get("text", "")).strip()
            for item in segments
            if isinstance(item, dict) and str(item.get("text", "")).strip()
        ]
        if texts:
            return "".join(texts)

    result = _read_json(run_dir / "result.json")
    if isinstance(result, dict) and result.get("transcript"):
        return str(result["transcript"])

    path = run_dir / "transcript.txt"
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def _read_run_summary(run_dir: Path) -> str:
    summary = _read_json(run_dir / "summary.json")
    if isinstance(summary, dict):
        if isinstance(summary.get("summary"), str) and summary["summary"].strip():
            return summary["summary"].strip()
        parts = []
        if summary.get("overview"):
            parts.append(str(summary["overview"]))
        for key, heading in (
            ("decisions", "决策"),
            ("actions", "行动项"),
            ("risks", "风险与分歧"),
        ):
            values = summary.get(key) or []
            if isinstance(values, list):
                for item in values:
                    if isinstance(item, dict):
                        text = item.get("text")
                        if text:
                            parts.append(str(text))
                    elif item:
                        parts.append(str(item))
        if parts:
            return "\n".join(parts)

    result = _read_json(run_dir / "result.json")
    if isinstance(result, dict) and result.get("summary"):
        return str(result["summary"]).strip()

    path = run_dir / "summary.md"
    if path.is_file():
        text = path.read_text(encoding="utf-8", errors="replace")
        text = text.split("## 证据索引", 1)[0]
        text = re.sub(r"^\s*#\s*会议摘要\s*", "", text)
        return text.strip()
    return ""


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_selected_runs(
    route1_run_id: str | None,
    route2_run_id: str | None,
    reference_transcript: str | None,
    reference_summary: str | None,
) -> tuple[list[list[str]], str]:
    """Evaluate selected route outputs against reference text entered in the UI."""
    if not route1_run_id and not route2_run_id:
        raise ValueError("请至少选择一条路线的运行记录")

    ref_transcript = (reference_transcript or "").strip() or None
    ref_summary = (reference_summary or "").strip() or None
    if ref_transcript is None and ref_summary is None:
        raise ValueError("请至少在人工参考转写或人工参考摘要文本框中填写一项")

    records = {item["run_id"]: item for item in _performance_records()}
    selected = []
    for route, run_id in (("1", route1_run_id), ("2", route2_run_id)):
        if not run_id:
            continue
        item = records.get(str(run_id))
        if not item or item["route"] != route:
            raise ValueError(f"所选路线记录无效或已不存在：{run_id}")
        selected.append(item)

    if len(selected) == 2:
        hash_a, hash_b = selected[0]["source_sha256"], selected[1]["source_sha256"]
        if hash_a and hash_b and hash_a != hash_b:
            raise ValueError(
                "路线一和路线二选择的不是同一个音频文件（SHA256 不一致）。"
                "请重新选择同一音频的两条运行记录后再比较质量。"
            )

    # Store hashes of the exact text entered by the user; no temporary TXT files are created.
    transcript_hash = (
        hashlib.sha256(ref_transcript.encode("utf-8")).hexdigest()
        if ref_transcript is not None else None
    )
    summary_hash = (
        hashlib.sha256(ref_summary.encode("utf-8")).hexdigest()
        if ref_summary is not None else None
    )

    from route2_audio_llm.evaluation import calculate_quality

    rows = []
    saved_results = []
    for item in selected:
        run_dir = Path(item["run_dir"])
        transcript = _read_run_transcript(run_dir)
        summary = _read_run_summary(run_dir)
        metrics = calculate_quality(
            reference_transcript=ref_transcript,
            predicted_transcript=transcript if ref_transcript is not None else None,
            reference_summary=ref_summary,
            predicted_summary=summary if ref_summary is not None else None,
        )
        rouge = metrics.get("rouge_l") or {}
        rows.append([
            item["route_name"],
            item["run_id"],
            f"{metrics['cer']:.4f}" if metrics.get("cer") is not None else "—",
            f"{metrics['wer']:.4f}" if metrics.get("wer") is not None else "—",
            f"{rouge['f1']:.4f}" if rouge else "—",
        ])
        saved_results.append({
            "route": item["route"],
            "route_name": item["route_name"],
            "run_id": item["run_id"],
            "source_sha256": item["source_sha256"],
            "metrics": metrics,
        })

    evaluation_root = PROJECT_ROOT / "outputs" / "evaluation"
    evaluation_root.mkdir(parents=True, exist_ok=True)
    evaluation_id = f"quality_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    payload = {
        "evaluation_id": evaluation_id,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reference_transcript_sha256": transcript_hash,
        "reference_summary_sha256": summary_hash,
        "results": saved_results,
        "metric_notes": {
            "CER": "字符错误率，越低越好",
            "WER": "jieba 中文分词后的词错误率，越低越好",
            "ROUGE_L": "字符级 ROUGE-L F1，越高越好",
        },
    }
    (evaluation_root / f"{evaluation_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    note = (
        f"质量评估已保存：{evaluation_id}。"
        "CER/WER 越低越好；ROUGE-L F1 越高越好。"
        "请确认文本框中的人工参考内容确实对应所选音频。"
    )
    if any(
        result["metrics"].get("wer") is None
        and result["metrics"].get("wer_note")
        for result in saved_results
    ):
        note += " 当前环境缺少 jieba，中文 WER 未计算；安装 requirements 中的 jieba 后重试。"
    return rows, note
