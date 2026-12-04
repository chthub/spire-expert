"""仅临时合成数据核验终版生成器：600唯一键、嵌套审计、前四行；不发布实际评测报告。"""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import report


class ReportTests(unittest.TestCase):
    def fixture(self):
        jobs = [
            {
                "key": f"fixture-{role}-{level}-{index}",
                "character": role,
                "ascension": level,
            }
            for role in report.CHARACTERS
            for level in (0, 5, 10)
            for index in range(20)
        ]
        rows = [
            {
                "job": job,
                "key": job["key"],
                "arm": arm,
                "win": False,
                "complete": True,
                "floor": 1,
                "strategic_requests": 1,
                "combat_model_requests": 8,
                "usage": {"total_tokens": 100},
                "wall_seconds": 2.0,
                "missing_usage": 0,
                "unmetered_fallback_battles": [],
                "failure": None,
            }
            for arm in ("llm", "llm+rollout")
            for job in jobs
        ]
        summary = {
            arm: {
                "games": 300,
                "wins": 0,
                "fallback": 0,
                "combat_count": 300,
                "battle_groups": {},
                "fallback_reasons": {},
            }
            for arm in ("llm", "llm+rollout")
        }
        metrics = {
            "rows": rows,
            "summary": summary,
            "paired": {
                "fixture": {"left_only": 0, "right_only": 0, "exact_mcnemar_p": 1.0}
            },
        }
        refs = [
            {"job": job, "alphadefect": {"win": False}, "teacher": {"win": False}}
            for job in jobs
        ]
        audit = {
            "complete": True,
            "counts": {
                "pages": 300,
                "page_equal": 300,
                "result_compared": 300,
                "result_equal": 98,
            },
        }
        return metrics, refs, audit

    def generate(self, folder, metrics, refs, audit):
        for name, value in [("metrics", metrics), ("refs", refs), ("audit", audit)]:
            (folder / f"{name}.json").write_text(json.dumps(value))
        output = folder / "fixture-report.md"
        args = [
            "report.py",
            "--metrics",
            str(folder / "metrics.json"),
            "--references",
            str(folder / "refs.json"),
            "--audit",
            str(folder / "audit.json"),
            "--out",
            str(output),
        ]
        with patch.object(sys, "argv", args):
            report.main()
        return output

    def test_nested_audit_and_four_opening_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.generate(Path(directory), *self.fixture())
            lines = path.read_text().splitlines()
            for line, prefix in zip(
                lines[:4],
                ["回合页：", "战斗退回：", "胜率：", "每局开销："],
                strict=True,
            ):
                self.assertTrue(line.startswith(prefix))
            self.assertIn("300/300", lines[0])
            self.assertIn("98/300", lines[0])

    def test_duplicate_key_refuses_publication(self):
        metrics, refs, audit = self.fixture()
        metrics["rows"][-1] = copy.deepcopy(metrics["rows"][300])
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(RuntimeError, "评测键不完整或重复"),
        ):
            self.generate(Path(directory), metrics, refs, audit)

    def test_incomplete_collection_refuses_publication(self):
        metrics, refs, audit = self.fixture()
        metrics["rows"].pop()
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(RuntimeError, "还未收齐600局"),
        ):
            self.generate(Path(directory), metrics, refs, audit)


if __name__ == "__main__":
    unittest.main()
