"""原生公开投影不变量；不依赖本体进程、Rust或网络。"""

import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path

from native_public import snapshot


class NativePublicTests(unittest.TestCase):
    def fixture(self):
        return {
            "round": 2,
            "energy": 1,
            "player": {"hp": 31, "max_hp": 70},
            "hand": [
                {"index": 0, "id": "CARD.UNKNOWN_NATIVE", "cost": 0, "can_play": True}
            ],
            "draw_pile": [{"index": 0, "id": "CARD.Z"}, {"index": 1, "id": "CARD.A"}],
            "enemies": [
                {
                    "index": 0,
                    "hp": 9,
                    "ai": {"next_move": "private"},
                    "intents": [{"type": "Attack", "damage": 7, "hits": 2}],
                }
            ],
            "rng": {"seed": "private"},
            "private_future": "private",
        }

    def test_unknown_order_and_rng_invariance(self):
        raw = self.fixture()
        changed = copy.deepcopy(raw)
        changed["draw_pile"].reverse()
        changed["rng"] = {"seed": "another_private"}
        changed["enemies"][0]["ai"] = {"next_move": "another_private"}
        self.assertEqual(snapshot(raw), snapshot(changed))
        self.assertNotIn("private", json.dumps(snapshot(raw)))

    def test_native_values_and_unsupported_card_survive(self):
        result = snapshot(self.fixture())
        self.assertEqual(result["hand"][0]["id"], "CARD.UNKNOWN_NATIVE")
        self.assertEqual(result["enemies"][0]["intents"][0]["damage"], 7)
        self.assertNotIn("cards_exhausted_this_turn", result["player"])

    def test_no_mutation_and_explicit_pins_only(self):
        raw = self.fixture()
        before = copy.deepcopy(raw)
        self.assertNotIn("known_top", snapshot(raw))
        self.assertEqual(raw, before)
        raw["known_top"] = [{"id": "CARD.Z"}]
        self.assertEqual(snapshot(raw)["known_top"], [{"id": "CARD.Z"}])

    def test_choice_order_does_not_leak_draw_order(self):
        raw = self.fixture()
        raw["native_choice"] = {"cards": raw["draw_pile"], "selected": [0]}
        before = snapshot(raw)
        raw["native_choice"] = {
            "cards": list(reversed(raw["draw_pile"])),
            "selected": [1],
        }
        self.assertEqual(snapshot(raw), before)
        self.assertTrue(
            all("index" not in card for card in before["native_choice"]["cards"])
        )

    def test_no_simulator_import(self):
        code = """
import importlib.abc, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'sts2_rs','sim','harness','scripts','import_state'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from native_public import snapshot
assert snapshot({'player': {}})['player']['relics'] == []
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).parent,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
