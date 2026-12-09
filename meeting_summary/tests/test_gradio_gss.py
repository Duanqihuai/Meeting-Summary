import json
import tempfile
import unittest
from pathlib import Path

from gradio_backend import (
    _gss_segments,
    _read_run_summary,
    _summary_failure_markdown,
)


class GradioGSSBackendTests(unittest.TestCase):
    def test_gss_asr_segments_are_converted_to_common_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            asr_dir = run_dir / "asr"
            asr_dir.mkdir()
            (asr_dir / "SPEAKER_02.json").write_text(
                json.dumps({
                    "speaker": "SPEAKER_02",
                    "segments": [
                        {"start": 2.0, "end": 3.0, "text": "第二段"},
                    ],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            (asr_dir / "SPEAKER_01.json").write_text(
                json.dumps({
                    "speaker": "SPEAKER_01",
                    "segments": [
                        {"start": 0.5, "end": 1.5, "text": "第一段"},
                    ],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            rows = _gss_segments(run_dir)
        self.assertEqual([row["id"] for row in rows], ["s00001", "s00002"])
        self.assertEqual(rows[0]["speaker"], "SPEAKER_01")
        self.assertEqual(rows[1]["text"], "第二段")

    def test_summary_failure_never_claims_summary_succeeded(self):
        markdown = _summary_failure_markdown(
            {
                "evaluation": {"cpcer": 0.25},
                "overlap_cer": {"cer": 0.5},
                "gss": {"failures": 0},
            },
            "APIConnectionError",
        )
        self.assertIn("摘要未成功生成", markdown)
        self.assertIn("cpCER：25.00%", markdown)
        self.assertNotIn("摘要已完成", markdown)

    def test_new_structured_summary_is_read_for_quality_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / "summary.json").write_text(
                json.dumps({
                    "overview": "会议概述",
                    "key_points": [
                        {"point": "确认方案", "evidence_ids": ["s1"]}
                    ],
                    "speaker_views": [
                        {
                            "speaker": "SPEAKER_01",
                            "viewpoint": "支持方案",
                            "evidence_ids": ["s1"],
                        }
                    ],
                    "tasks": [
                        {
                            "task": "完成测试",
                            "owner": "SPEAKER_01",
                            "deadline": None,
                            "evidence_ids": ["s1"],
                        }
                    ],
                    "risks_or_disagreements": [],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            text = _read_run_summary(run_dir)
        self.assertIn("会议要点：确认方案", text)
        self.assertIn("说话人观点：SPEAKER_01：支持方案", text)
        self.assertIn("任务：完成测试", text)


if __name__ == "__main__":
    unittest.main()
