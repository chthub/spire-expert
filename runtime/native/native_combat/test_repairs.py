"""真实本体重放的熵停点和两张选牌回归，无网络。"""

import json
import unittest

from audit import logical
from binding import selection_sequence
from bridge import NativeCombat
from import_state import NATIVE_HOME as ROOT


class Repairs(unittest.TestCase):
    def test_selection_sequence(self):
        choice = {
            "cards": [{}, {}, {}],
            "min_select": 2,
            "max_select": 2,
            "selected": [],
        }
        self.assertEqual(selection_sequence(choice, [2]), [2])
        self.assertEqual(selection_sequence({**choice, "selected": [2]}, [0]), [0])
        self.assertEqual(
            selection_sequence({**choice, "min_select": 1}, [2]), [2, None]
        )
        self.assertEqual(selection_sequence({**choice, "min_select": 0}, []), [None])

    def test_charge_two_incremental_selections(self):
        rows = json.loads((ROOT / "repair-charge-fixture.json").read_text())
        tape = iter(rows)
        game = NativeCombat(
            rows[0]["before"],
            rows[0]["context"],
            lambda action: {"board": next(tape)["after"], "terminal": False},
        )
        game.advance(logical(rows[0]))
        chosen = rows[1]["native_action"]
        game.advance(("choose", (chosen,)))
        self.assertNotIn(("choose", (chosen,)), game.board.legal)
        game.advance(next(k for k in game.board.legal if k[0] == "choose"))
        self.assertIsNone(game.board.choice_kind)

    def test_entropy_turn_start(self):
        count = 0
        points = json.loads((ROOT / "repair-entropy-fixture-v1.json").read_text())
        for point in points:
            choice = point["after"].get("native_choice") or {}
            if choice.get("source_model") != "ENTROPY_POWER" or point["before"].get(
                "native_choice"
            ):
                continue
            with self.subTest(step=point["native_step"]):
                game = NativeCombat(
                    point["before"],
                    point["context"],
                    lambda action, p=point: {
                        "board": p["after"],
                        "terminal": False,
                    },
                )
                game.advance(logical(point))
                self.assertEqual(game.board.choice_kind, "entropy_transform")
            count += 1
        self.assertEqual(count, 12)


if __name__ == "__main__":
    unittest.main()
