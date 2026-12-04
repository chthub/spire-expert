"""状态差、引用续接与同源工具的CPU最小回归。"""

import copy
import json
import unittest

from bridge import NativeCombat
from delta_events import events
from harness.tools import dispatch
from identity import preserve_hand
from import_state import NATIVE_HOME, imported


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.point = json.loads((NATIVE_HOME / "first-point.json").read_text())

    def game(self):
        calls = []

        def execute(action):
            calls.append(action)
            return {"board": self.point["after"], "terminal": False}

        return NativeCombat(
            copy.deepcopy(self.point["before"]), self.point["context"], execute
        ), calls

    def test_page_exact(self):
        g, _ = self.game()
        direct = imported(self.point["before"], self.point["context"])
        self.assertEqual(
            g.board.page.text(g.label(), opening=True),
            direct.board.page.text(direct.label(), opening=True),
        )

    def test_query_does_not_execute(self):
        g, calls = self.game()
        _, reason, actions = dispatch(g, "查看", {"对象": "抽牌堆"})
        self.assertEqual(reason, "查询")
        self.assertEqual(actions, [])
        self.assertEqual(calls, [])

    def test_invalid_does_not_execute(self):
        g, calls = self.game()
        _, reason, actions = dispatch(g, "出牌", {"序列": [999]})
        self.assertIn("不合法", reason)
        self.assertEqual(actions, [])
        self.assertEqual(calls, [])

    def test_original_hand_reference_survives_position_change(self):
        card = lambda name, index: {"id": name, "upgraded": False, "stable_idx": index}
        old = {"deck": {"hand": [card("A", 0), card("B", 1)], "draw_pile": []}}
        new = {"deck": {"hand": [card("B", 0)]}}
        preserve_hand(old, new, ("play", 0, None))
        self.assertEqual(new["deck"]["hand"][0]["stable_idx"], 1)

    def test_position_change_is_not_card_draw(self):
        g, _ = self.game()
        a = copy.deepcopy(g.board.raw)
        b = copy.deepcopy(a)
        b["deck"]["hand"] = b["deck"]["hand"][1:]
        for i, c in enumerate(b["deck"]["hand"]):
            c["stable_idx"] = i
        result = events(a, b, ("play", 0, None))
        self.assertFalse(any(e["kind"] == "card_drawn" for e in result))


if __name__ == "__main__":
    unittest.main()
