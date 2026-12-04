"""公开数据统计的最小回归。"""

import csv
import json
import unittest
from pathlib import Path

from cross_cards import timeline
from render_pages import cost_text, intent_text
from summarize_eval import stats


class CrossCardsTests(unittest.TestCase):
    def test_rollback(self):
        rows = [
            {"time": 1, "version": 1},
            {"time": 2, "version": 2},
            {"time": 3, "version": 1},
        ]
        self.assertEqual([r["version"] for r in timeline(rows)], [1])

    def test_costs(self):
        self.assertEqual(cost_text([1, 0, -1], 19), '费用1')
        self.assertEqual(cost_text([0, 1, -1], 20), '费用X')
        self.assertEqual(cost_text([0, 2, -1], 20), '费用0|辉星费用X')
        self.assertEqual(cost_text([1, 0, 3], 20), '费用1|辉星费用3')

    def test_intents(self):
        self.assertEqual(intent_text([8, 2, [1, 1, 0, 0, 0, 0, 0]]), '攻击8×2 + 增益')
        self.assertEqual(intent_text([0, 0, [0, 0, 0, 0, 1, 0, 0]]), '治疗／召唤')
        self.assertEqual(intent_text([0, 0, [1, 0, 0, 0, 0, 0, 0]]), '攻击类')

    def test_reward_table(self):
        root = Path(__file__).resolve().parents[1]
        with (root / 'out/card_rewards_all.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 603 * 3)
        self.assertTrue(all(int(r['picked']) <= int(r['offered']) for r in rows))

    def test_distribution(self):
        self.assertEqual(stats([1, 2, 3, 4, 5]), {
            "min": 1, "p25": 2.0, "median": 3, "p75": 4.0, "max": 5, "mean": 3,
        })

    def test_public_counts(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "out/cross_cards.json").read_text())
        self.assertEqual(data["missing_vocab"], [])
        self.assertEqual(sum(data["pools"].values()), 603)
        for row in data["characters"].values():
            self.assertEqual(row["runs"], 4608)
            self.assertLessEqual(row["cross_picked"], row["cross_offered"])


if __name__ == "__main__":
    unittest.main()
