"""无网络回归：同源页面、非法返回、安全动作排序及预留后端。"""

import gzip
import json
import unittest
from types import SimpleNamespace

import live_env as env
from combat_backends import ModelCombatBackend, ModelSimulationBackend
from eval.strategic_tool_harness import StrategicToolHarness
from live_actions import as_call, safe_indices
from live_summary import exact, wilson
from sim.native_strategic import NativeStrategicAdapter
from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_tools import INVALID, TOOLS, conforms


class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = "DEFECT-A10-J6RAY87EX9"
        with gzip.open(
            env.W / "out/baseline" / cls.key / "decisions.jsonl.gz", "rt"
        ) as f:
            cls.row = json.loads(next(f))
        cls.adapter = NativeStrategicAdapter(
            env.W / "out/game/res/localization/zhs",
            vocabulary=tuple(
                (env.W / "out/strategic-host-v8/native/catalog/vocab.txt")
                .read_text()
                .splitlines()
            ),
        )

    def fixture(self):
        game = NativeStrategicGame(None, self.adapter, lambda step: self.row)
        harness = StrategicToolHarness(game, lambda messages: 0, 32768, 768)
        harness.conversation.system_prompt = ""
        return game, harness

    def test_first_page_matches_recorded_request(self):
        _, h = self.fixture()
        request = h.request()
        assert request is not None
        with (env.W / "out/llm" / self.key / "requests.jsonl").open() as f:
            recorded = json.loads(next(f))
        self.assertEqual(request["messages"], recorded["messages"])
        self.assertEqual(request["tools"], recorded["tools"])
        self.assertEqual(request["messages"][0], {"role": "system", "content": ""})

    def test_invalid_preserves_state_and_returns_original(self):
        g, h = self.fixture()
        h.request()
        before = json.dumps(g.row, sort_keys=True)
        result = h.call("不存在的工具", {})
        self.assertEqual(result.reason, INVALID)
        self.assertEqual(before, json.dumps(g.row, sort_keys=True))
        self.assertEqual(h.conversation.messages[-1]["content"], result.text())
        self.assertIsNotNone(h.request())

    def test_bad_json_keeps_original_call(self):
        from live_messages import parsing_failure

        g, h = self.fixture()
        h.request()
        calls = [
            {
                "id": "bad1",
                "type": "function",
                "function": {"name": "选择", "arguments": "{bad"},
            }
        ]
        result = parsing_failure(
            h, g, {"content": "", "tool_calls": calls}, "参数不是合法JSON"
        )
        self.assertEqual(h.conversation.messages[-2]["tool_calls"], calls)
        self.assertEqual(h.conversation.messages[-1]["tool_call_id"], "bad1")
        self.assertEqual(h.conversation.messages[-1]["content"], result.text())

    def test_script_call_conforms(self):
        g, _ = self.fixture()
        for i in range(len(g.surface().actions)):
            name, args = as_call(g, i)
            spec = next(
                t["function"]["parameters"]
                for t in TOOLS
                if t["function"]["name"] == name
            )
            self.assertTrue(conforms(args, spec))

    def test_safe_order_and_future_backends(self):
        s = SimpleNamespace(
            actions=[
                {"action": "move"},
                {"action": "leave_shop"},
                {"action": "skip_relic"},
            ]
        )
        self.assertEqual(safe_indices(s), [1, 2, 0])
        for backend in [ModelCombatBackend(), ModelSimulationBackend()]:
            with self.assertRaises(NotImplementedError):
                backend.choose(None, {})

    def test_native_observation_preserves_world_mode(self):
        import numpy as np
        from native_legacy_combat import bind_action, observation
        from sts2env.protocol import Obs

        data = json.loads(
            (
                env.W / "out/diagnostics/mode-switch-proof/diagnostic-stop.json"
            ).read_text()
        )
        cached = data["cached"]
        world = Obs(
            header=np.array(cached["header"], dtype=np.int32),
            tok_ints=np.array(cached["tok_ints"], dtype=np.int32),
            tok_feats=np.array(cached["tok_feats"], dtype=np.float32),
            tok_priv=np.zeros((len(cached["tok_ints"]), 2), dtype=np.float32),
            cand_ints=np.array(cached["cand_ints"], dtype=np.int32),
            cand_feats=np.array(cached["cand_feats"], dtype=np.float32),
            labels=data["cached_labels"],
        )
        host = SimpleNamespace(last_observation=world)
        native, indices, current = observation(host)
        self.assertIs(host.last_observation, world)
        self.assertEqual(world.num_actions, 6)
        self.assertEqual(native.num_actions, 5)
        for name in ["header", "tok_ints", "tok_feats", "cand_ints", "cand_feats"]:
            self.assertTrue(
                np.array_equal(
                    getattr(native, name),
                    np.asarray(data["native"][name], dtype=getattr(native, name).dtype),
                ),
                name,
            )
        self.assertEqual(native.labels, data["native_labels"])
        self.assertEqual(bind_action(4, indices, current), 4)

    def test_full_belt_shop_not_automatic_leave(self):
        surface = SimpleNamespace(
            terminal=False,
            phase="shop",
            rewards=[],
            actions=[
                {"action": "leave_shop"},
                {"action": "discard_potion", "potion_slot": 0},
            ],
            target_roots=[],
            inventory={("potions", 0): {"stock": True, "gold": True}},
        )

        class Game:
            def surface(self):
                return surface

            def follow_plan(self):
                return None

            def submit(self, action):
                raise AssertionError("商店仍可弃瓶后购买，不应自动离开")

        harness = StrategicToolHarness(Game(), lambda messages: 0, 32768, 768)
        harness.automatic()
        self.assertEqual(harness.trace, [])

    def test_paired_statistics(self):
        self.assertEqual(exact(0, 0), 1)
        self.assertAlmostEqual(exact(0, 4), 0.125)
        interval = wilson(2, 4)
        assert interval is not None
        low, high = interval
        self.assertTrue(low < 0.5 < high)


if __name__ == "__main__":
    unittest.main()
