"""
MeetMind - 智能会议语音分析平台（Gradio UI）

启动：
    .\\.venv\\Scripts\\python.exe app_gradio.py

界面仅负责交互和展示，实际处理仍由现有 run.py 三条路线执行。
"""
from __future__ import annotations

import html
import json
import os
from typing import Any

import gradio as gr

from gradio_backend import (
    evaluate_selected_runs,
    performance_dashboard,
    run_route1,
    run_route1_gss,
    run_route2,
    run_route3,
)


CUSTOM_CSS = r"""
:root {
  --mm-orange: #f45b0b;
  --mm-orange-dark: #e94d00;
  --mm-orange-soft: #fff1e8;
  --mm-ink: #202b3a;
  --mm-muted: #7a8798;
  --mm-border: #e5e9ef;
  --mm-surface: #ffffff;
  --mm-page: #f5f6f8;
}
html, body, .gradio-container {
  background: var(--mm-page) !important;
  color: var(--mm-ink) !important;
}
.gradio-container {
  max-width: 1240px !important;
  margin: 0 auto !important;
  padding: 0 14px 32px !important;
}
#meetmind-shell {
  max-width: 1120px;
  margin: 0 auto;
  padding: 16px 0 30px;
}
#brand-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 4px 0 18px;
}
#brand-left { display:flex; align-items:center; gap:12px; }
#brand-mark {
  width:44px; height:44px; border-radius:12px;
  background:var(--mm-orange); display:flex; align-items:center;
  justify-content:center; color:#fff; flex:none;
  box-shadow:0 4px 10px rgba(244,91,11,.16);
}
#brand-name { font-size:24px; line-height:1.1; font-weight:750; letter-spacing:-.4px; }
#brand-subtitle { color:#6b7280; font-size:14px; margin-top:3px; }
#system-ready {
  display:flex; align-items:center; gap:7px;
  color:#718096; font-size:13px; white-space:nowrap;
}
#system-ready .dot { width:8px; height:8px; border-radius:50%; background:#16a34a; }
#main-tabs > .tab-nav {
  background:#fff !important; border:1px solid var(--mm-border) !important;
  border-radius:12px !important; padding:7px !important;
  gap:5px !important; box-shadow:none !important;
}
#main-tabs button[role="tab"] {
  border:0 !important; border-radius:8px !important;
  padding:10px 14px !important; color:#354052 !important;
  font-size:14px !important; font-weight:550 !important;
  background:transparent !important;
}
#main-tabs button[role="tab"][aria-selected="true"] {
  background:var(--mm-orange-soft) !important;
  color:var(--mm-orange) !important;
  box-shadow:none !important;
}
#main-tabs > .tabitem { padding-top:14px !important; }
.panel-card {
  background:#fff !important; border:1px solid var(--mm-border) !important;
  border-radius:12px !important; padding:15px !important;
  box-shadow:none !important; min-width:0;
}
.panel-title { font-size:15px; font-weight:650; color:#303b4b; margin:0 0 10px; }
.panel-hint { color:#8591a2; font-size:12px; line-height:1.6; margin-top:8px; }
#start-analysis button, #start-route2 button, #start-route3 button {
  width:100% !important; min-height:44px !important;
  background:var(--mm-orange) !important; border:1px solid var(--mm-orange) !important;
  color:#fff !important; border-radius:10px !important;
  font-weight:650 !important; font-size:15px !important;
  box-shadow:none !important;
}
#start-analysis button:hover, #start-route2 button:hover, #start-route3 button:hover {
  background:var(--mm-orange-dark) !important;
}
.kpi-cards {
  display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px;
  margin:12px 0 14px;
}
.kpi-card {
  background:#fff; border:1px solid var(--mm-border); border-radius:11px;
  padding:13px 15px; min-height:90px;
}
.kpi-label { color:#7a8798; font-size:13px; margin-bottom:8px; }
.kpi-value { color:#1f2937; font-size:25px; font-weight:730; line-height:1.15; }
.kpi-foot { color:#929cab; font-size:12px; margin-top:7px; }
.result-shell {
  background:#fff; border:1px solid var(--mm-border);
  border-radius:12px; padding:14px 15px;
}
.result-tabs .tab-nav, .result-tabs [role="tablist"] {
  border-bottom:1px solid var(--mm-border) !important;
  padding-bottom:8px !important; gap:12px !important;
  display:flex !important; flex-wrap:wrap !important;
}
.result-tabs button[role="tab"], .result-tabs .tab-nav > button {
  border:0 !important; background:transparent !important;
  color:#4b5563 !important; padding:9px 16px !important;
  margin-right:8px !important; white-space:nowrap !important; flex:0 0 auto !important;
  font-size:13px !important; border-radius:0 !important;
}
.result-tabs button[role="tab"][aria-selected="true"] {
  color:var(--mm-orange) !important;
  border-bottom:2px solid var(--mm-orange) !important;
}
.result-tabs .tabitem { padding-top:12px !important; }
.run-status { min-height:38px; box-sizing:border-box; border-radius:9px; padding:9px 12px; background:#f8fafc; color:#475569; font-size:13px; margin:8px 0; }
.timeline-list { display:flex; flex-direction:column; gap:8px; }
.timeline-item {
  display:grid; grid-template-columns:120px 1fr; gap:12px;
  padding:11px 12px; background:#f8fafc; border-radius:9px;
  border:1px solid #eef1f5;
}
.timeline-time { color:#8a96a7; font-size:12px; white-space:nowrap; }
.timeline-speaker { color:#4b86e8; font-size:12px; font-weight:650; text-align:right; }
.timeline-text { grid-column:2; color:#344054; font-size:13px; line-height:1.65; overflow-wrap:anywhere; }
.info-panel {
  background:#fff8f2; border:1px solid #ffeadb; color:#8a4b24;
  border-radius:10px; padding:14px; line-height:1.7; font-size:13px;
}
.eval-cards {
  display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px;
  margin:12px 0 16px;
}
.eval-card { background:#fff; border:1px solid var(--mm-border); border-radius:11px; padding:14px; }
.eval-card .label { color:#7a8798; font-size:12px; margin-bottom:8px; }
.eval-card .value { color:#1f2937; font-size:22px; font-weight:720; }
.eval-card .sub { color:#929cab; font-size:11px; margin-top:6px; }
.eval-chart {
  background:#fff; border:1px solid var(--mm-border); border-radius:12px;
  padding:16px; margin:8px 0 18px;
}
.eval-chart-title { color:var(--mm-ink); font-weight:700; margin-bottom:14px; }
.eval-bar-row {
  display:grid; grid-template-columns:72px minmax(80px,1fr) 72px;
  align-items:center; gap:12px; margin:10px 0; color:#586579; font-size:13px;
}
.eval-bar-track { height:12px; background:#f0f2f5; border-radius:20px; overflow:hidden; }
.eval-bar { height:100%; border-radius:20px; }
.eval-bar.route-one { background:#f45b0b; }
.eval-bar.route-two { background:#344b68; }
.eval-chart-note { color:#7a8798; font-size:12px; line-height:1.7; margin-top:12px; }
.eval-section-title { margin:20px 0 8px; color:var(--mm-ink); font-weight:700; }
footer { display:none !important; }

/* Keep viewport and audio layout stable when waveform mounts/resizes. */
html { overflow-y: scroll !important; scrollbar-gutter: stable; }
body { margin: 0; max-width: 100%; }
.gradio-container, #meetmind-shell, #main-tabs {
  box-sizing: border-box !important;
  width: 100% !important;
  min-width: 0 !important;
}
#meetmind-shell { align-self: center !important; }
#main-tabs .tabitem { min-width: 0 !important; max-width: 100% !important; }
.mm-audio-row { width: 100% !important; min-width: 0 !important; box-sizing: border-box; }
.mm-audio-row > .panel-card {
  flex: 1 1 0% !important;
  min-width: 0 !important;
  max-width: 100% !important;
  box-sizing: border-box !important;
}
.mm-audio {
  width: 100% !important;
  max-width: 100% !important;
  min-width: 0 !important;
  box-sizing: border-box !important;
  contain: inline-size;
}
.mm-audio > div { min-width: 0 !important; max-width: 100% !important; }
@media (max-width: 760px) {
  .mm-audio-row { flex-wrap: wrap !important; }
  .mm-audio-row > .panel-card { flex: 1 1 100% !important; }
}

@media (max-width: 760px) {
  .gradio-container { padding:0 8px 24px !important; }
  #meetmind-shell { padding-top:10px; }
  #brand-name { font-size:21px; }
  #system-ready { font-size:11px; }
  #main-tabs button[role="tab"] { padding:9px 10px !important; font-size:12px !important; }
  .kpi-cards { grid-template-columns:1fr; }
  .eval-cards { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .timeline-item { grid-template-columns:1fr; gap:5px; }
  .timeline-text { grid-column:1; }
  .timeline-speaker { text-align:left; }
}

/* Route 1 only: prevent nested settings and waveform intrinsic sizes
   from redistributing the two main columns. */
#route1-input-row {
  display: grid !important;
  grid-template-columns: minmax(0, 56fr) minmax(0, 44fr) !important;
  gap: 16px !important;
  align-items: start !important;
}
#route1-input-row > .panel-card {
  width: 100% !important;
  min-width: 0 !important;
  max-width: 100% !important;
}
#route1-settings-row {
  display: grid !important;
  grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
  min-width: 0 !important;
  width: 100% !important;
}
#route1-settings-row > * { min-width: 0 !important; max-width: 100% !important; }
@media (max-width: 900px) {
  #route1-input-row { grid-template-columns: minmax(0, 1fr) !important; }
}
@media (max-width: 480px) {
  #route1-settings-row { grid-template-columns: minmax(0, 1fr) !important; }
}

"""


def _empty_result():
    return (
        "等待上传音频并开始分析。",
        _kpi_html(None, "1"),
        "",
        "运行完成后将在这里显示会议摘要。",
        _timeline_html([], "1"),
        "",
        {},
        None,
    )


def _kpi_html(result: dict[str, Any] | None, route: str, state: str = "idle") -> str:
    metadata = (result or {}).get("metadata") or {}
    run = metadata.get("run.json") or {}
    result_json = metadata.get("result.json") or {}
    duration = (
        metadata.get("audio_duration_seconds")
        or run.get("audio_seconds")
        or run.get("audio_duration_seconds")
        or result_json.get("audio_seconds")
    )
    elapsed = (
        run.get("elapsed_seconds")
        or run.get("total_elapsed_seconds")
        or result_json.get("total_elapsed_seconds")
        or metadata.get("cli_elapsed_seconds")
    )
    rtf = None
    if elapsed is not None and duration:
        try:
            rtf = float(elapsed) / float(duration)
        except (TypeError, ValueError, ZeroDivisionError):
            rtf = None

    if route == "1":
        speech = metadata.get("speech_run.json") or {}
        diarization = run.get("diarization") or speech.get("diarization") or {}
        speakers = diarization.get("num_speakers_detected")
        if speakers is None:
            speakers = "未启用" if run.get("diarization_enabled") is False else "未记录"
    elif route == "3":
        tracks = run.get("tracks") or []
        speakers = len(tracks) if tracks else "未记录"
    else:
        speakers = "不支持"

    elapsed_text = f"{float(elapsed):.2f} s" if elapsed is not None else "未记录"
    rtf_text = f"{rtf:.4f}" if rtf is not None else "未记录"
    speakers_text = str(speakers)
    if result is None:
        elapsed_text = rtf_text = "计算中" if state == "running" else "--"
        speakers_text = "不支持" if route == "2" else (
            "分析中" if state == "running" else "--"
        )
    return f"""
    <div class="kpi-cards">
      <div class="kpi-card"><div class="kpi-label">处理耗时</div>
        <div class="kpi-value">{html.escape(elapsed_text)}</div><div class="kpi-foot">Latency · 端到端记录</div></div>
      <div class="kpi-card"><div class="kpi-label">实时率</div>
        <div class="kpi-value">{html.escape(rtf_text)}</div><div class="kpi-foot">RTF · 处理耗时 / 音频时长</div></div>
      <div class="kpi-card"><div class="kpi-label">说话人数 / 轨道数</div>
        <div class="kpi-value">{html.escape(speakers_text)}</div><div class="kpi-foot">Speakers · 按路线实际能力显示</div></div>
    </div>
    """


def _timeline_html(segments: list[dict[str, Any]] | None, route: str) -> str:
    if not segments:
        if route == "2":
            message = (
                "路线二当前输出为整段音频级转写，没有生成独立词级时间戳。"
                "为避免误导，这里不生成虚假的发言时间轴。"
            )
        else:
            message = "本次运行没有保存可展示的分段时间戳。"
        return f'<div class="info-panel">{html.escape(message)}</div>'

    cards = []
    for item in segments:
        if not isinstance(item, dict):
            continue
        start, end = item.get("start"), item.get("end")
        text = html.escape(str(item.get("text") or ""))
        speaker = html.escape(str(item.get("speaker") or "未知说话人"))
        if isinstance(start, (int, float)) and isinstance(end, (int, float)):
            time_label = f"{start:07.2f}s – {end:07.2f}s"
        else:
            time_label = "时间戳不可用"
        cards.append(
            '<div class="timeline-item">'
            f'<div class="timeline-time">{html.escape(time_label)}</div>'
            f'<div class="timeline-speaker">{speaker}</div>'
            f'<div class="timeline-text">{text}</div>'
            '</div>'
        )
    if not cards:
        return '<div class="info-panel">没有可展示的分段记录。</div>'
    return '<div class="timeline-list">' + "".join(cards) + "</div>"


def _safe_call(fn, route: str, *args):
    yield (
        "正在处理音频，请稍候……", _kpi_html(None, route, "running"),
        *(gr.skip() for _ in range(6)),
    )
    try:
        result = fn(*args)
        yield (
            result.get("status", "处理完成"),
            _kpi_html(result, route),
            result.get("transcript", ""),
            result.get("summary", ""),
            _timeline_html(result.get("segments"), route),
            result.get("log", ""),
            result.get("metadata", {}),
            result.get("archive"),
        )
    except Exception as exc:
        message = f"处理失败：{type(exc).__name__}: {exc}"
        yield (
            message,
            _kpi_html(None, route),
            "",
            "本次运行未生成摘要。",
            _timeline_html([], route),
            str(exc),
            {},
            None,
        )


def _toggle_gss_controls(enabled: bool):
    return (
        gr.update(visible=bool(enabled)),
        gr.update(
            value=True,
            interactive=not bool(enabled),
        ),
        gr.update(
            value="cuda" if enabled else "cpu",
            interactive=not bool(enabled),
        ),
    )


def route1_callback(
    audio,
    language,
    device,
    enable_diarization,
    gss_enabled,
    gss_num_speakers,
):
    if not audio:
        yield (
            "请先上传会议音频。",
            _kpi_html(None, "1"),
            "", "等待分析结果。", _timeline_html([], "1"), "", {}, None,
        )
        return
    if gss_enabled:
        yield from _safe_call(
            run_route1_gss,
            "1",
            audio,
            language,
            "cuda",
            gss_num_speakers,
        )
    else:
        yield from _safe_call(
            run_route1, "1", audio, language, device, not enable_diarization
        )


def route2_callback(audio, task):
    if not audio:
        yield (
            "请先上传会议音频。",
            _kpi_html(None, "2"),
            "", "等待分析结果。", _timeline_html([], "2"), "", {}, None,
        )
        return
    yield from _safe_call(run_route2, "2", audio, task)


def route3_callback(
    audio_a, audio_b, speaker_a, speaker_b,
    offset_a, offset_b, language, device,
):
    if not audio_a or not audio_b:
        yield (
            "路线三需要上传两条独立参与者录音。",
            _kpi_html(None, "3"),
            "", "等待分析结果。", _timeline_html([], "3"), "", {}, None,
        )
        return
    yield from _safe_call(
        run_route3, "3", audio_a, audio_b, speaker_a, speaker_b,
        offset_a, offset_b, language, device,
    )


def _result_panel(route: str):
    kpi = gr.HTML(_kpi_html(None, route))
    with gr.Column(elem_classes=["result-shell"]):
        status = gr.Markdown("等待运行。", elem_classes=["run-status"])
        with gr.Tabs(elem_id=f"result-tabs-{route}", elem_classes=["result-tabs"]):
            with gr.Tab("会议转写"):
                transcript = gr.Textbox(
                    label="识别文本", lines=12, max_lines=28,
                    placeholder="运行完成后显示识别文本……",
                    buttons=["copy"],
                )
            with gr.Tab("智能摘要"):
                summary = gr.Markdown("运行完成后显示会议摘要。")
            with gr.Tab("发言时间轴"):
                timeline = gr.HTML(_timeline_html([], route))
            with gr.Tab("运行日志"):
                log = gr.Textbox(
                    label="控制台日志", lines=12, max_lines=28,
                    placeholder="模型加载、推理和保存日志将在这里显示……",
                    buttons=["copy"],
                )
        with gr.Accordion("运行详情与原始元数据", open=False):
            metadata = gr.JSON(label="运行元数据")
        with gr.Row():
            archive = gr.File(label="下载本次完整结果（ZIP）", scale=2)
            gr.Markdown(
                '<div class="panel-hint">ZIP 包含本次运行实际生成的 JSON、转写、摘要和运行记录。</div>'
            )
    return status, kpi, transcript, summary, timeline, log, metadata, archive


def refresh_evaluation():
    dashboard, rows, note, route1_choices, route2_choices = performance_dashboard()
    return (
        dashboard,
        rows,
        note,
        gr.update(
            choices=route1_choices,
            value=route1_choices[0][1] if route1_choices else None,
        ),
        gr.update(
            choices=route2_choices,
            value=route2_choices[0][1] if route2_choices else None,
        ),
    )


def evaluate_quality_callback(
    reference_transcript,
    reference_summary,
    route1_run_id,
    route2_run_id,
):
    try:
        rows, note = evaluate_selected_runs(
            route1_run_id,
            route2_run_id,
            reference_transcript,
            reference_summary,
        )
        return rows, note
    except Exception as exc:
        return [], f"质量评估未完成：{type(exc).__name__}: {exc}"


BRAND_HEADER = """
<div id="brand-header">
  <div id="brand-left">
    <div id="brand-mark" aria-hidden="true">
      <svg width="26" height="26" viewBox="0 0 26 26" fill="none">
        <path d="M4 11v4M8 7v12M12 10v6M16 4v18M20 9v8M24 11v4"
          stroke="white" stroke-width="2.2" stroke-linecap="round"/>
      </svg>
    </div>
    <div>
      <div id="brand-name">MeetMind</div>
      <div id="brand-subtitle">智能会议语音分析平台</div>
    </div>
  </div>
  <div id="system-ready"><span class="dot"></span>System Ready</div>
</div>
"""


APP_THEME = gr.themes.Soft(
    primary_hue="orange",
    secondary_hue="slate",
    neutral_hue="slate",
    radius_size="lg",
)

with gr.Blocks(
    title="MeetMind - 智能会议语音分析平台",
) as demo:
    with gr.Column(elem_id="meetmind-shell"):
        gr.HTML(BRAND_HEADER)

        with gr.Tabs(elem_id="main-tabs"):
            # =========================================================
            # 01 级联处理：SenseVoice + VAD + diarization + DeepSeek
            # =========================================================
            with gr.Tab("01 级联处理"):
                with gr.Row(equal_height=False, elem_id="route1-input-row", elem_classes=["mm-audio-row"]):
                    with gr.Column(scale=1, min_width=0, elem_classes=["panel-card"]):
                        gr.HTML('<div class="panel-title">音频输入</div>')
                        audio1 = gr.Audio(
                            label="拖拽或选择音频",
                            sources=["upload"],
                            type="filepath",
                            format="wav",
                            elem_classes=["mm-audio"], min_width=0,
                            waveform_options=gr.WaveformOptions(
                                waveform_color="#fb8b50",
                                waveform_progress_color="#f45b0b",
                            ),
                        )
                        gr.Markdown(
                            "支持 WAV / MP3。建议使用清晰的单场会议录音。",
                            elem_classes=["panel-hint"],
                        )
                    with gr.Column(scale=1, min_width=0, elem_classes=["panel-card"]):
                        gr.HTML('<div class="panel-title">模型配置</div>')
                        asr1 = gr.Dropdown(
                            choices=["SenseVoiceSmall"],
                            value="SenseVoiceSmall",
                            label="ASR 模型",
                            interactive=False,
                        )
                        llm1 = gr.Dropdown(
                            choices=["DeepSeek Flash"],
                            value="DeepSeek Flash",
                            label="文本大模型",
                            interactive=False,
                        )
                        enable_diarization = gr.Checkbox(
                            value=True,
                            label="说话人分离",
                            elem_classes=["mm-checkbox"],
                        )
                        gss_enable = gr.Checkbox(
                            value=False,
                            label="启用 GSS 全自动增强（AliMeeting 多通道）",
                            info=(
                                "默认关闭。打开后使用多通道重叠检测、"
                                "GSS 分离、逐人 SenseVoice 和 CUDA；"
                                "全自动运行不需要 TextGrid。"
                            ),
                            elem_classes=["mm-checkbox"],
                        )
                        with gr.Group(
                            visible=False,
                            elem_id="gss-options",
                        ) as gss_options:
                            gss_num_speakers = gr.Number(
                                value=-1,
                                precision=0,
                                minimum=-1,
                                label="已知参会人数（-1 自动估计）",
                            )
                            gr.Markdown(
                                "GSS 模式要求 16 kHz 多通道 WAV。"
                                "运行完全不读取 TextGrid：日志、重叠检测、"
                                "分离和 ASR 均只使用音频。",
                                elem_classes=["panel-hint"],
                            )
                        with gr.Row(elem_id="route1-settings-row"):
                            language1 = gr.Dropdown(
                                choices=[("中文", "zh"), ("English", "en"), ("自动", "auto")],
                                value="zh", label="识别语言", min_width=0,
                            )
                            device1 = gr.Dropdown(
                                choices=["cpu", "cuda"], value="cpu", label="计算设备", min_width=0,
                            )
                        gr.Markdown(
                            "处理链路：本地 ASR → 说话人日志与词级对齐 → DeepSeek 结构化摘要。",
                            elem_classes=["panel-hint"],
                        )
                run1 = gr.Button("◉  开始智能分析", variant="primary", elem_id="start-analysis")
                gr.Markdown(
                    "结果将保存到 outputs/gradio_runs；模型初始化时间计入端到端耗时。",
                    elem_classes=["panel-hint"],
                )
                out1 = _result_panel("1")
                gss_enable.change(
                    _toggle_gss_controls,
                    inputs=[gss_enable],
                    outputs=[
                        gss_options,
                        enable_diarization,
                        device1,
                    ],
                    queue=False,
                    show_progress="hidden",
                )
                run1.click(
                    route1_callback,
                    inputs=[
                        audio1,
                        language1,
                        device1,
                        enable_diarization,
                        gss_enable,
                        gss_num_speakers,
                    ],
                    outputs=list(out1),
                    show_progress="hidden",
                    scroll_to_output=False,
                    trigger_mode="once",
                    concurrency_id="meetmind_analysis",
                    concurrency_limit=1,
                )

            # =========================================================
            # 02 原生语音大模型：Qwen Omni
            # =========================================================
            with gr.Tab("02 原生语音大模型"):
                with gr.Row(equal_height=True, elem_classes=["mm-audio-row"]):
                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.HTML('<div class="panel-title">音频输入</div>')
                        audio2 = gr.Audio(
                            label="拖拽或选择会议音频",
                            sources=["upload"],
                            type="filepath",
                            format="wav",
                            elem_classes=["mm-audio"], min_width=0,
                            waveform_options=gr.WaveformOptions(
                                waveform_color="#fb8b50",
                                waveform_progress_color="#f45b0b",
                            ),
                        )
                        gr.Markdown(
                            "当前接口支持 WAV / MP3；音频直接发送给原生语音模型。",
                            elem_classes=["panel-hint"],
                        )
                    with gr.Column(scale=1, elem_classes=["panel-card"]):
                        gr.HTML('<div class="panel-title">模型配置</div>')
                        audio_model = gr.Dropdown(
                            choices=["Qwen3.8-Omni-Flash"],
                            value="Qwen3.8-Omni-Flash",
                            label="原生语音模型",
                            interactive=False,
                        )
                        task2 = gr.Radio(
                            choices=["联合转写与摘要", "仅转写", "仅摘要"],
                            value="联合转写与摘要",
                            label="处理任务",
                        )
                        gr.HTML(
                            '<div class="info-panel">本路线直接理解音频，不调用文本大模型。'
                            '当前输出为整段音频级结果，不提供独立词级时间戳。</div>'
                        )
                run2 = gr.Button("◉  开始原生语音分析", variant="primary", elem_id="start-route2")
                out2 = _result_panel("2")
                run2.click(
                    route2_callback,
                    inputs=[audio2, task2],
                    outputs=list(out2),
                    show_progress="hidden",
                    scroll_to_output=False,
                    trigger_mode="once",
                    concurrency_id="meetmind_analysis",
                    concurrency_limit=1,
                )

            # =========================================================
            # 03 多音轨：已知轨道身份，不冒充自动 diarization
            # =========================================================
            with gr.Tab("03 多音轨"):
                gr.Markdown(
                    "为每位参与者上传独立录音。说话人标签来自轨道元数据，"
                    "不是自动声纹识别；普通立体声左右声道不能直接当作两位参与者的独立录音。"
                )
                with gr.Row(equal_height=True, elem_classes=["mm-audio-row"]):
                    with gr.Column(elem_classes=["panel-card"]):
                        gr.HTML('<div class="panel-title">参与者 A 音轨</div>')
                        audio3a = gr.Audio(
                            label="上传 A 的独立录音",
                            sources=["upload"], type="filepath", format="wav",
                            elem_classes=["mm-audio"], min_width=0,
                        )
                        speaker3a = gr.Textbox(value="SPEAKER_A", label="参与者标签")
                        offset3a = gr.Number(value=0, minimum=0, label="相对共同起点偏移（秒）")
                    with gr.Column(elem_classes=["panel-card"]):
                        gr.HTML('<div class="panel-title">参与者 B 音轨</div>')
                        audio3b = gr.Audio(
                            label="上传 B 的独立录音",
                            sources=["upload"], type="filepath", format="wav",
                            elem_classes=["mm-audio"], min_width=0,
                        )
                        speaker3b = gr.Textbox(value="SPEAKER_B", label="参与者标签")
                        offset3b = gr.Number(value=0, minimum=0, label="相对共同起点偏移（秒）")
                with gr.Row(elem_classes=["panel-card"]):
                    language3 = gr.Dropdown(
                        choices=[("中文", "zh"), ("English", "en"), ("自动", "auto")],
                        value="zh", label="识别语言",
                    )
                    device3 = gr.Dropdown(
                        choices=["cpu", "cuda"], value="cpu", label="计算设备",
                    )
                    gr.Markdown(
                        "SenseVoiceSmall 逐轨识别 + DeepSeek Flash 摘要；保留不同参与者的重叠时间区间。",
                        elem_classes=["panel-hint"],
                    )
                run3 = gr.Button("◉  开始多音轨分析", variant="primary", elem_id="start-route3")
                out3 = _result_panel("3")
                run3.click(
                    route3_callback,
                    inputs=[
                        audio3a, audio3b, speaker3a, speaker3b,
                        offset3a, offset3b, language3, device3,
                    ],
                    outputs=list(out3),
                    show_progress="hidden",
                    scroll_to_output=False,
                    trigger_mode="once",
                    concurrency_id="meetmind_analysis",
                    concurrency_limit=1,
                )

            # =========================================================
            # 04 性能评估：只比较路线一与路线二
            # =========================================================
            with gr.Tab("04 性能评估"):
                gr.Markdown(
                    "### 双路线性能评估中心\n"
                    "只比较 01 级联处理与 02 原生语音大模型。"
                    "速度指标来自真实完整运行记录；质量指标必须使用人工参考答案。"
                )
                eval_dashboard = gr.HTML(
                    '<div class="eval-chart-note">正在读取路线一和路线二的运行记录……</div>'
                )
                with gr.Row():
                    refresh_btn = gr.Button("↻  刷新运行数据", variant="primary")
                    eval_note = gr.Markdown("自动读取 outputs 中已完成的真实运行记录。")
                eval_table = gr.Dataframe(
                    headers=[
                        "处理路线", "运行记录", "音频时长（秒）",
                        "端到端耗时（秒）", "RTF", "检测说话人数",
                        "模型", "运行时间（UTC）",
                    ],
                    value=[],
                    datatype=["str", "str", "str", "str", "str", "str", "str", "str"],
                    interactive=False,
                    wrap=True,
                    show_search=True,
                    max_height=420,
                )

                gr.Markdown("### 生成质量评估")
                gr.Markdown(
                    "选择同一音频分别运行路线一和路线二的记录，然后直接在下方文本框输入或粘贴该音频对应的人工参考转写和人工参考摘要。"
                    "两份参考文本会同时用于评估所选路线；没有填写的参考文本，对应指标将不计算。"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        route1_eval_run = gr.Dropdown(
                            label="路线一运行记录",
                            choices=[],
                            value=None,
                            interactive=True,
                            allow_custom_value=False,
                        )
                    with gr.Column(scale=1):
                        route2_eval_run = gr.Dropdown(
                            label="路线二运行记录",
                            choices=[],
                            value=None,
                            interactive=True,
                            allow_custom_value=False,
                        )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        reference_transcript = gr.Textbox(
                            label="人工参考转写",
                            placeholder="请在这里输入或粘贴人工校对后的完整会议转写……",
                            lines=9,
                            max_lines=20,
                        )
                    with gr.Column(scale=1):
                        reference_summary = gr.Textbox(
                            label="人工参考摘要",
                            placeholder="请在这里输入或粘贴人工整理的会议摘要……",
                            lines=9,
                            max_lines=20,
                        )
                quality_btn = gr.Button("计算生成质量指标", variant="primary")
                quality_table = gr.Dataframe(
                    headers=["处理路线", "运行记录", "CER ↓", "WER ↓", "ROUGE-L F1 ↑"],
                    value=[],
                    datatype=["str", "str", "str", "str", "str"],
                    interactive=False,
                    wrap=True,
                )
                quality_note = gr.Markdown(
                    "等待质量评估。CER/WER 越低越好；ROUGE-L F1 越高越好。"
                )
                refresh_btn.click(
                    refresh_evaluation,
                    inputs=[],
                    outputs=[
                        eval_dashboard, eval_table, eval_note,
                        route1_eval_run, route2_eval_run,
                    ],
                    show_progress="hidden",
                    scroll_to_output=False,
                )
                quality_btn.click(
                    evaluate_quality_callback,
                    inputs=[
                        reference_transcript, reference_summary,
                        route1_eval_run, route2_eval_run,
                    ],
                    outputs=[quality_table, quality_note],
                    show_progress="minimal",
                    scroll_to_output=False,
                )
                gr.Markdown(
                    """
#### 指标口径

- **端到端耗时**：从路线启动到转写和摘要结果生成完成；两条路线均优先读取各自 `run.json` 的总耗时。
- **RTF** = 端到端耗时 ÷ 音频时长；越低越快。只有输入音频 SHA256 相同的记录才用于直接判断两条路线谁更快。
- **CER**：字符错误率；**WER**：基于 jieba 中文分词的词错误率，二者越低越好。
- **ROUGE-L F1**：生成摘要与人工参考摘要的字符级最长公共子序列指标，越高越好。
- 说话人数只适用于路线一；路线二的原生语音模型不提供该项，因此显示为“不提供”，不视为缺失。
- 质量评估结果会保存到 `outputs/evaluation/`。请确保参考转写和参考摘要对应所选的同一段音频。
                    """
                )

        gr.Markdown(
            '<div class="panel-hint" style="text-align:center;padding-top:14px">'
            'MeetMind · 智能会议语音分析平台 · 处理结果以实际模型输出和运行记录为准'
            '</div>'
        )

    demo.load(
        refresh_evaluation,
        inputs=[],
        outputs=[
            eval_dashboard, eval_table, eval_note,
            route1_eval_run, route2_eval_run,
        ],
        show_progress="hidden",
        scroll_to_output=False,
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=os.environ.get("MEETMIND_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("MEETMIND_SERVER_PORT", "7860")),
        share=False,
        inbrowser=os.environ.get("MEETMIND_OPEN_BROWSER", "0") == "1",
        theme=APP_THEME,
        css=CUSTOM_CSS,
    )
