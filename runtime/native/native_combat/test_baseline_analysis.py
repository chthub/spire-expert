"""600局补充分析的分母与拒绝不完整数据回归；仅合成夹具。"""

import unittest

from baseline_analysis import analyze, category, markdown


class BaselineAnalysisTests(unittest.TestCase):
    def fixture(self):
        rows = []
        for arm in ("llm", "llm+rollout"):
            for index in range(300):
                rows.append(
                    {
                        "arm": arm,
                        "key": str(index),
                        "win": index == 0 or (arm == "llm+rollout" and index == 1),
                        "fallback_count": int(index == 0),
                        "fallback_reasons": ["RuntimeError:ImportFailure:test"]
                        if index == 0
                        else [],
                        "strategic_requests": 1,
                        "combat_model_requests": 2,
                        "wall_seconds": 3,
                        "usage": {"total_tokens": 4},
                        "missing_usage": 0,
                        "unmetered_fallback_battles": [],
                    }
                )
        return {"rows": rows, "complete_600": True}

    def test_denominators_and_costs(self):
        result = analyze(self.fixture())
        right = result["arms"]["llm+rollout"]
        self.assertEqual(right["games"], 300)
        self.assertEqual(right["fallback_game_wins"], 1)
        self.assertEqual(right["no_fallback_game_wins"], 1)
        self.assertEqual(right["requests"], 900)
        self.assertEqual(result["paired"]["right_only"], 1)
        self.assertIn("|llm+rollout|1/300|1/1|1/300|", markdown(result))

    def test_reject_incomplete(self):
        fixture = self.fixture()
        fixture["rows"].pop()
        with self.assertRaises(ValueError):
            analyze(fixture)

    def test_error_categories(self):
        self.assertEqual(
            category("RuntimeError:ModelCallError:APIConnectionError"), "模型调用异常"
        )
        self.assertEqual(category("ValueError:matches=[]"), "本体动作绑定")
        self.assertEqual(category("选择屏没有唯一确认候选"), "选择屏")


if __name__ == "__main__":
    unittest.main()
