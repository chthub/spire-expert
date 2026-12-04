"""不启动宿主或网络，核验回合停点、兜底阈值与模型开销先记账。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import worker
from harness.policies import Reply


class FakeGame:
    def __init__(self):
        self.terminal = False
        self.segment = 1
        self.choice_calls = 0
        self.board = SimpleNamespace(
            page=SimpleNamespace(text=lambda *a, **kw: "当前公开回合页"),
            choice_kind=None,
            legal=[],
        )

    def label(self):
        return "玩家回合"

    def outcome(self):
        return {"won": True}

    def advance(self, key):
        assert key[0] == "choose"
        self.choice_calls += 1
        self.board.choice_kind = None


class ProtocolTests(unittest.TestCase):
    def run_fake(self, returns, *, choice=False):
        game = FakeGame()
        sent = []
        if choice:
            game.board.choice_kind = "card"
            game.board.legal = [("choose", (0,))]
        with tempfile.TemporaryDirectory() as folder:
            config = {
                "board": {},
                "context": {},
                "out": folder,
                "scripted": True,
                "mode": "llm",
            }
            reply = Reply({"role": "assistant", "content": "测试"}, ("查看", {}))

            def dispatch(g, name, args):
                if name == "结束回合":
                    g.terminal = True
                    g.segment += 1
                    return "战斗结束", "战斗结束", [1]
                return returns

            with (
                patch.object(worker, "NativeCombat", return_value=game),
                patch.object(worker, "script_policy", return_value=(reply, {})),
                patch.object(worker, "dispatch", side_effect=dispatch),
                patch.object(worker, "send", side_effect=sent.append),
            ):
                result = worker.fight(config)
            return result, sent, game

    def test_six_invalid_forces_end(self):
        result, _, _ = self.run_fake(("动作非法", "非法动作", []))
        self.assertEqual(result["requests"], 6)
        self.assertEqual(result["forced"][0]["reason"], "连续6次不合法")

    def test_queries_hit_thirty_request_limit(self):
        result, _, _ = self.run_fake(("合法查询", "查询", []))
        self.assertEqual(result["requests"], 30)
        self.assertEqual(result["forced"][0]["reason"], "单回合30次请求上限")

    def test_pending_choice_before_forced_end(self):
        result, _, game = self.run_fake(("动作非法", "非法动作", []), choice=True)
        self.assertEqual(game.choice_calls, 1)
        self.assertTrue(result["forced"][0]["applied"])

    def test_model_usage_survives_host_failure(self):
        game = FakeGame()
        reply = Reply(
            {"role": "assistant", "content": "测试"},
            ("出牌", {"序列": [1]}),
            usage={"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
        )
        with tempfile.TemporaryDirectory() as folder:
            config = {
                "board": {},
                "context": {},
                "out": folder,
                "scripted": False,
                "mode": "llm",
                "key_file": str(Path(folder) / "key"),
                "model": "fixture",
                "endpoint": "http://invalid",
            }
            Path(config["key_file"]).write_text("fixture-key")
            with (
                patch.object(worker, "NativeCombat", return_value=game),
                patch("eval.llm_client.OpenAIClient"),
                patch.object(
                    worker, "OpenAIPolicy", return_value=lambda *a: (reply, {})
                ),
                patch.object(
                    worker, "dispatch", side_effect=RuntimeError("宿主绑定失败")
                ),
                self.assertRaisesRegex(RuntimeError, "宿主绑定失败"),
            ):
                worker.fight(config)
            attempts = [
                json.loads(line)
                for line in (Path(folder) / "model-attempts.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(len(attempts), 1)
            self.assertEqual(attempts[0]["usage"]["total_tokens"], 14)


if __name__ == "__main__":
    unittest.main()
