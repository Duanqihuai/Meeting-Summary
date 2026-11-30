"""
MeetMind Gradio backend adapter.

The web UI delegates all processing to the project's existing run.py entry point.
It does not reimplement ASR, diarization, Qwen audio inference, or summarization.
"""
from __future__ import annotations

import json
import os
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


def _metric_row(run_dir: Path) -> list[str] | None:
    run_path = run_dir / "run.json"
    if not run_path.is_file():
        return None
    data = _read_json(run_path)
    if not isinstance(data, dict):
        return None

    if data.get("status") != "completed" or data.get("is_mock") is True:
        return None
    saved = _read_json(run_dir / "gradio_metrics.json") or {}
    route = str(data.get("route", ""))
    if route not in {"1", "2", "3"}:
        return None
    route_names = {
        "1": "01 级联处理",
        "2": "02 原生语音大模型",
        "3": "03 多音轨",
    }

    duration = (
        data.get("audio_seconds")
        or data.get("audio_duration_seconds")
        or saved.get("audio_duration_seconds")
    )
    if not duration:
        result_data = _read_json(run_dir / "result.json")
        if isinstance(result_data, dict):
            duration = (
                result_data.get("audio_seconds")
                or result_data.get("audio_duration_seconds")
            )
    if not duration:
        source = data.get("source")
        if source:
            source_path = Path(str(source))
            if not source_path.is_absolute():
                source_path = PROJECT_ROOT / source_path
            duration = _audio_duration(source_path)

    elapsed = (
        data.get("elapsed_seconds")
        or data.get("total_elapsed_seconds")
        or saved.get("cli_elapsed_seconds")
    )
    if not elapsed:
        result_data = _read_json(run_dir / "result.json")
        if isinstance(result_data, dict):
            elapsed = (
                result_data.get("total_elapsed_seconds")
            )

    rtf = float(elapsed) / float(duration) if elapsed and duration else None
    diarization = data.get("diarization") or {}
    speakers = diarization.get("num_speakers_detected")
    if speakers is None:
        speakers = data.get("num_speakers_detected")
    if speakers is None and isinstance(data.get("tracks"), list):
        speakers = len(data["tracks"])
    speakers_text = str(speakers) if speakers is not None else "—"

    created = str(data.get("created_utc") or "")[:19].replace("T", " ")
    return [
        route_names[route],
        run_dir.name,
        f"{float(duration):.2f}" if duration else "不可用",
        f"{float(elapsed):.2f}" if elapsed else "不可用",
        f"{rtf:.4f}" if rtf is not None else "不可用",
        speakers_text,
        created or "—",
    ]


def list_performance_runs() -> tuple[list[list[str]], str]:
    """List saved real route runs. Demo/text-only outputs are intentionally excluded."""
    output_root = PROJECT_ROOT / "outputs"
    candidates: list[Path] = []
    if output_root.is_dir():
        for child in output_root.iterdir():
            if child.is_dir() and child.name != "gradio_runs":
                candidates.append(child)
    if OUTPUT_ROOT.is_dir():
        candidates.extend(child for child in OUTPUT_ROOT.iterdir() if child.is_dir())

    rows = []
    for directory in candidates:
        row = _metric_row(directory)
        if row:
            rows.append(row)
    rows.sort(key=lambda item: item[6], reverse=True)
    note = (
        f"读取到 {len(rows)} 条已保存的路线运行记录。表格来自 outputs/**/run.json；"
        "演示数据和纯文本摘要记录已排除。CER/WER、ROUGE-L 及人工核查指标"
        "只有在提供对应参考标注并运行评测后才会显示，不会自动估算。"
    )
    return rows, note
