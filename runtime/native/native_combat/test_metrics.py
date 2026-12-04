"""配对统计、压缩读取与未知usage的最小回归。"""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from metrics import game, paired, paired_rows, records, wilson


class MetricTests(unittest.TestCase):
    def test_wilson_empty_and_extremes(self):
        self.assertIsNone(wilson(0, 0))
        for w in (0, 20):
            interval = wilson(w, 20)
            assert interval is not None
            lo, hi = interval
            self.assertTrue(-1e-12 <= lo <= hi <= 1 + 1e-12)

    def test_paired_exact(self):
        result = paired([True] * 10, [False] * 10)
        self.assertEqual(result["left_only"], 10)
        self.assertAlmostEqual(result["exact_mcnemar_p"], 2 / 1024)

    def test_paired_rows_by_key(self):
        rows = [
            {"arm": "llm", "key": "b", "win": False},
            {"arm": "rollout", "key": "a", "win": False},
            {"arm": "llm", "key": "a", "win": True},
            {"arm": "rollout", "key": "b", "win": True},
            {"arm": "rollout", "key": "unpaired", "win": True},
        ]
        result = paired_rows(rows, "llm", "rollout")
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(result["left_only"], 1)
        self.assertEqual(result["right_only"], 1)
        with self.assertRaisesRegex(ValueError, "重复开局"):
            paired_rows(rows + [rows[0]], "llm", "rollout")

    def test_initialization_failure_has_no_model_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            result = {
                "job": {"key": "fixture"},
                "arm": "llm+rollout",
                "complete": True,
                "win": False,
                "wall_seconds": 1,
                "combat_records": [
                    {
                        "battle": 0,
                        "fallback": True,
                        "reason": "import failed",
                        "requests": 0,
                    }
                ],
            }
            (folder / "panel-result.json").write_text(json.dumps(result))
            row = game(folder)
            self.assertEqual(row["unmetered_fallback_battles"], [])
            self.assertEqual(row["pre_model_fallback_battles"], [0])
            self.assertEqual(row["combat_model_requests"], 0)
            # 有worker目录却没有meter时，不据此推断无调用。
            (folder / "combat-worker/000").mkdir(parents=True)
            row = game(folder)
            self.assertEqual(row["unmetered_fallback_battles"], [0])
            self.assertEqual(row["pre_model_fallback_battles"], [])

    def test_gzip_and_null_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            worker = folder / "combat-worker/000"
            worker.mkdir(parents=True)
            result = {
                "job": {"key": "fixture", "ascension": 0, "character": "DEFECT"},
                "arm": "llm",
                "complete": True,
                "win": False,
                "floor": 2,
                "wall_seconds": 1,
                "model_requests": 1,
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 2,
                    "total_tokens": 9,
                },
                "combat_records": [
                    {"battle": 0, "fallback": True, "reason": "fixture"}
                ],
            }
            (folder / "panel-result.json").write_text(json.dumps(result))
            with gzip.open(worker / "model-attempts.jsonl.gz", "wt") as stream:
                stream.write(
                    json.dumps(
                        {
                            "usage": {
                                "prompt_tokens": 11,
                                "completion_tokens": 3,
                                "total_tokens": 14,
                                "reasoning_tokens": None,
                            }
                        }
                    )
                    + "\n"
                )
            self.assertEqual(len(list(records(worker / "model-attempts.jsonl"))), 1)
            row = game(folder)
            self.assertEqual(row["combat_model_requests"], 1)
            self.assertEqual(row["usage"]["total_tokens"], 23)
            self.assertEqual(row["unknown_usage_fields"]["reasoning_tokens"], 1)
            self.assertEqual(row["unmetered_fallback_battles"], [])


if __name__ == "__main__":
    unittest.main()
