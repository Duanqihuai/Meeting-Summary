"""CLI for AliMeeting overlap detection, GSS, SenseVoice, and cpCER."""

from __future__ import annotations

import argparse
from pathlib import Path

from overlap_gss.gss_backend import GSSConfig
from overlap_gss.pipeline import (
    AliMeetingPipelineConfig,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OVERLAP_MODEL,
    DEFAULT_SEGMENTATION_MODEL,
    run_pipeline,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "AliMeeting 多通道远场音频：重叠检测 → 官方 GSS → "
            "SenseVoiceSmall 逐人识别 → cpCER。"
        )
    )
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--textgrid", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float)
    parser.add_argument(
        "--diarization",
        choices=["reference", "auto"],
        default="auto",
        help=(
            "reference 用 TextGrid 的轮次只评估分离+ASR；"
            "auto 用 sherpa-onnx 自动日志。"
        ),
    )
    parser.add_argument("--num-speakers", type=int, default=-1)
    parser.add_argument(
        "--segmentation-model",
        type=Path,
        default=DEFAULT_SEGMENTATION_MODEL,
    )
    parser.add_argument(
        "--embedding-model",
        type=Path,
        default=DEFAULT_EMBEDDING_MODEL,
    )
    parser.add_argument("--diarization-threshold", type=float, default=0.5)
    parser.add_argument("--diarization-threads", type=int, default=4)
    parser.add_argument(
        "--overlap-detector-model",
        type=Path,
        default=DEFAULT_OVERLAP_MODEL,
    )
    parser.add_argument("--overlap-detector-channels", type=int, default=4)
    parser.add_argument(
        "--no-independent-overlap-detection",
        action="store_true",
        help="auto 模式仅用最终日志轮次相交检测重叠。",
    )
    parser.add_argument("--overlap-padding", type=float, default=0.08)
    parser.add_argument("--overlap-merge-gap", type=float, default=0.12)
    parser.add_argument("--min-overlap", type=float, default=0.10)
    parser.add_argument("--gss-context", type=float, default=2.0)
    parser.add_argument("--gss-max-window", type=float, default=20.0)
    parser.add_argument("--max-gss-windows", type=int)
    parser.add_argument("--gss-iterations", type=int, default=20)
    parser.add_argument("--gss-post-iterations", type=int, default=1)
    parser.add_argument("--frequency-chunk-size", type=int, default=64)
    parser.add_argument("--no-wpe", action="store_true")
    parser.add_argument("--asr-model", default="sensevoice-small")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--no-save-gss-window-audio",
        action="store_true",
        help="不保存每个重叠窗口的中间音轨，只保留最终逐人音轨。",
    )
    parser.add_argument(
        "--use-itn",
        action="store_true",
        help="默认关闭逆文本规范化，避免数字格式与中文 TextGrid 不一致。",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = AliMeetingPipelineConfig(
        audio=args.audio,
        textgrid=args.textgrid,
        out=args.out,
        start=args.start,
        end=args.end,
        diarization=args.diarization,
        num_speakers=args.num_speakers,
        segmentation_model=args.segmentation_model,
        embedding_model=args.embedding_model,
        overlap_detector_model=args.overlap_detector_model,
        independent_overlap_detection=not args.no_independent_overlap_detection,
        overlap_detector_channels=args.overlap_detector_channels,
        diarization_threshold=args.diarization_threshold,
        diarization_threads=args.diarization_threads,
        overlap_padding=args.overlap_padding,
        overlap_merge_gap=args.overlap_merge_gap,
        min_overlap=args.min_overlap,
        gss_context=args.gss_context,
        gss_max_window=args.gss_max_window,
        max_gss_windows=args.max_gss_windows,
        asr_model=args.asr_model,
        language=args.language,
        device=args.device,
        use_itn=args.use_itn,
        save_gss_window_audio=not args.no_save_gss_window_audio,
        gss=GSSConfig(
            wpe=not args.no_wpe,
            bss_iterations=args.gss_iterations,
            bss_iterations_post=args.gss_post_iterations,
            frequency_chunk_size=args.frequency_chunk_size,
        ),
    )
    run_pipeline(config)


if __name__ == "__main__":
    main()
