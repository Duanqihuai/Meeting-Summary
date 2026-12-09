
"""
统一命令行入口：
路线一：ASR + 文本大模型
路线二：Qwen 原生语音大模型
路线三：多音轨会议处理
以及离线演示和文本摘要模式。
"""

import argparse
from datetime import datetime, timezone
import time
from pathlib import Path

from common.core import (
    SUMMARY_SCHEMA_VERSION,
    read_json,
    write_json,
    digest,
    summarize,
    save_result,
    validate_segments,
)


def main():

    p = argparse.ArgumentParser(
        description="结合大模型的会议语音摘要"
    )

    p.add_argument(
        "--route",
        choices=["demo", "text", "1", "2", "3"],
        default="demo"
    )

    p.add_argument("--audio")

    p.add_argument(
        "--transcript",
        default="data/demo/segments.json"
    )

    p.add_argument("--manifest")
    p.add_argument("--out", default="outputs/demo")

    p.add_argument(
        "--asr-model",
        default="sensevoice-small",
        help="SenseVoiceSmall 别名或本地模型目录"
    )

    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    p.add_argument(
        "--language",
        default="zh",
        help="zh/en/auto"
    )

    p.add_argument(
        "--chunk-seconds",
        type=int,
        default=60
    )

    p.add_argument(
        "--budget",
        type=int,
        default=12000
    )

    # 路线二任务模式
    p.add_argument(
        "--task",
        choices=[
            "联合转写与摘要",
            "仅转写",
            "仅摘要"
        ],
        default="联合转写与摘要"
    )

    model_root = (
        Path(__file__).parent
        / "models/diarization"
    )

    p.add_argument(
        "--no-diarization",
        action="store_true",
        help="路线一关闭说话人日志，复现旧基线"
    )

    p.add_argument(
        "--segmentation-model",
        default=str(model_root / "model.onnx")
    )

    p.add_argument(
        "--embedding-model",
        default=str(
            model_root / "nemo_en_titanet_small.onnx"
        )
    )

    p.add_argument(
        "--num-speakers",
        type=int,
        default=-1,
        help="已知人数可指定；-1按阈值自动估计"
    )

    p.add_argument(
        "--cluster-threshold",
        type=float,
        default=0.5
    )

    p.add_argument(
        "--diarization-threads",
        type=int,
        default=4
    )

    p.add_argument(
        "--resume-summary",
        action="store_true",
        help="仅路线一：复用已保存语音结果"
    )

    p.add_argument(
        "--skip-final-review",
        action="store_true",
        help="关闭路线一的全文证据复核"
    )

    p.add_argument(
        "--final-review",
        action="store_true",
        help="文本/GSS 摘要时启用全文证据复核"
    )

    args = p.parse_args()

    # ==============================
    # 参数检查
    # ==============================

    if args.budget < 1000:
        p.error("--budget 至少为 1000")

    if args.route in ("1", "2") and not args.audio:
        p.error("此路线需要 --audio")

    if args.route == "3" and not args.manifest:
        p.error("路线三需要 --manifest")

    if (
        args.num_speakers == 0
        or args.num_speakers < -1
        or args.diarization_threads < 1
    ):
        p.error(
            "说话人数应为-1或正整数；"
            "线程数应为正整数"
        )

    # ==============================
    # 加载环境变量
    # ==============================

    try:
        from dotenv import load_dotenv

        load_dotenv(
            Path(__file__).parent / ".env"
        )

    except ImportError:
        pass

    started = time.perf_counter()

    meta = {
        "route": args.route,
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "budget_chars": args.budget,
        "status": "running"
    }

    out = Path(args.out)

    if args.resume_summary and args.route != "1":
        p.error("--resume-summary 仅支持路线一")

    if (
        out.exists()
        and any(out.iterdir())
        and not args.resume_summary
    ):
        p.error(
            "输出目录非空，请使用新的 --out 目录"
        )

    out.mkdir(parents=True, exist_ok=True)

    clients = []

    try:

        # =====================================
        # 路线二：Qwen 原生语音大模型
        # 不初始化文本大模型
        # =====================================

        if args.route == "2":

            from route2_audio_llm import run_native

            result = run_native(
                audio_path=args.audio,
                task=args.task
            )

            transcript = (
                result.get("transcript") or ""
            )

            summary_text = (
                result.get("summary") or ""
            )

            meta.update({
                "route_name": "原生语音大模型",
                "model": result.get("model"),
                "audio_model": result.get("model"),
                "task": args.task,
                "source": str(args.audio),
                "source_sha256": digest(args.audio),
                "audio_filename": result.get(
                    "audio_filename"
                ),
                "input_kind": "audio",
                "is_mock": result.get("is_mock"),
                "uses_text_llm": False,
                "api_elapsed_seconds": result.get(
                    "api_elapsed_seconds"
                ),
                "total_elapsed_seconds": result.get(
                    "total_elapsed_seconds"
                ),
                "evidence_precision": result.get(
                    "evidence_precision"
                ),
                "summary_format": "free_text",
                "status": "completed",
                "elapsed_seconds": round(
                    time.perf_counter() - started,
                    3
                )
            })

            # 保存完整结果
            write_json(
                out / "result.json",
                {
                    **result,
                    **meta
                }
            )

            # 保存摘要 JSON
            write_json(
                out / "summary.json",
                {
                    "model": result.get("model"),
                    "task": args.task,
                    "summary_format": "free_text",
                    "summary": summary_text
                }
            )

            # 保存转写文本
            (out / "transcript.txt").write_text(
                transcript,
                encoding="utf-8"
            )

            # 保存 Markdown 摘要
            (out / "summary.md").write_text(
                "# 会议摘要\n\n"
                + (
                    summary_text
                    if summary_text
                    else "本次任务未生成会议摘要。"
                ),
                encoding="utf-8"
            )

            # 保存运行记录
            write_json(
                out / "run.json",
                meta
            )

            print("=" * 60)
            print("路线二：原生语音大模型")
            print("=" * 60)

            print("模型：", result.get("model"))
            print("任务：", args.task)

            print(
                "API 耗时：",
                result.get("api_elapsed_seconds"),
                "秒"
            )

            print(
                "处理总耗时：",
                result.get("total_elapsed_seconds"),
                "秒"
            )

            print("模拟模式：", result.get("is_mock"))
            print("结果目录：", out.resolve())

            print(
                "已生成：",
                out.resolve() / "result.json"
            )

            return

        # =====================================
        # 离线演示
        # =====================================

        if args.route == "demo":

            segments = validate_segments(
                read_json(args.transcript)
            )

            fixture = (
                Path(__file__).parent
                / "data/demo/segments.json"
            )

            if segments != read_json(fixture):
                raise ValueError(
                    "离线演示仅支持附带示例；"
                    "真实文本请用 --route text"
                )

            summary = read_json(
                Path(__file__).parent
                / "data/demo/summary.json"
            )

            meta["notice"] = (
                "人工编写的演示样例，"
                "不调用 ASR/大模型，不是实验结果"
            )

        else:

            from common.client import Client

            text_client = Client("TEXT")
            clients.append(text_client)

            # ==============================
            # 文本摘要模式
            # ==============================

            if args.route == "text":

                segments = read_json(
                    args.transcript
                )

                extra = {
                    "input_kind": (
                        "人工逐字稿或外部转写；"
                        "不代表完整音频流程"
                    )
                }

            # ==============================
            # 路线一：ASR + LLM
            # ==============================

            elif args.route == "1":

                if args.resume_summary:

                    extra = read_json(
                        out / "speech_run.json"
                    )

                    if (
                        extra.get("source_sha256")
                        != digest(args.audio)
                    ):
                        raise ValueError(
                            "恢复失败：原音频哈希缺失"
                            "或与当前输入不一致"
                        )

                    segments = read_json(
                        out / "segments.json"
                    )

                    validate_segments(segments)

                    meta[
                        "speech_stages_reused"
                    ] = True

                else:

                    from route1_asr_llm.pipeline import run

                    segments, extra = run(args)

            # ==============================
            # 路线三：多音轨会议处理
            # ==============================

            else:

                from route3_multitrack.pipeline import run

                segments, extra = run(args)

            meta.update(extra)

            write_json(
                out / "segments.json",
                segments
            )

            write_json(
                out / "run.json",
                meta
            )

            meta.update(
                text_model=text_client.model,
                text_base_url=text_client.base
            )

            meta["full_transcript_review"] = (
                (
                    args.route == "1"
                    and not args.skip_final_review
                )
                or (
                    args.route in ("text", "3")
                    and args.final_review
                )
            )

            summary = summarize(
                segments,
                text_client,
                args.budget,
                final_review=meta[
                    "full_transcript_review"
                ]
            )

        meta["summary_schema"] = SUMMARY_SCHEMA_VERSION

        # =====================================
        # 保存原有路线结果
        # =====================================

        source = (
            args.audio
            if args.route == "1"
            else args.manifest
            if args.route == "3"
            else args.transcript
        )

        meta.update(
            source=str(source),
            source_sha256=digest(source),
            status="completed",
            elapsed_seconds=(
                time.perf_counter() - started
            )
        )

        if args.resume_summary:

            meta[
                "summary_resume_elapsed_seconds"
            ] = meta["elapsed_seconds"]

            meta["elapsed_seconds"] += (
                meta.get(
                    "asr_seconds_including_load", 0
                )
                + meta.get(
                    "diarization", {}
                ).get("elapsed_seconds", 0)
            )

            meta["elapsed_definition"] = (
                "成功语音阶段耗时＋本次摘要恢复耗时，"
                "不含先前失败与人工调试等待"
            )

        save_result(
            out,
            segments,
            summary,
            meta,
            [
                call
                for c in clients
                for call in c.calls
            ]
        )

        print(
            f"已生成：{out.resolve() / 'summary.md'}"
        )

    except Exception as exc:

        meta.update(
            status="failed",
            error_type=type(exc).__name__,
            elapsed_seconds=(
                time.perf_counter() - started
            )
        )

        write_json(
            out / "run.json",
            meta
        )

        write_json(
            out / "raw_calls.json",
            [
                call
                for c in clients
                for call in c.calls
            ]
        )

        raise


if __name__ == "__main__":
    main()
