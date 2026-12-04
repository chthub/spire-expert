"""同源纯排版：禁止加载Rust，以及和现有页面逐字比较。"""

from __future__ import annotations

from release_config import path as release_path

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from layout_source import load

PACKAGED = Path(__file__).resolve().parents[2] / "out/native-combat"
HOME = Path(
    os.environ.get(
        "NATIVE_COMBAT_HOME",
        str(PACKAGED if PACKAGED.is_dir() else release_path('TEST_LAYOUT_SOURCE_LOCAL_NATIVE_COMBAT', 'local/native-combat')),
    )
)
SOURCE = HOME / "render-source"


class LayoutSourceTests(unittest.TestCase):
    def test_no_simulator_import(self):
        code = """import sys
from pathlib import Path
from collections import Counter
class Deny:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('sts2_rs', 'sts2_hint', 'sim.', 'harness.', 'scripts.')):
            raise AssertionError('纯排版试图导入模拟器模块:'+fullname)
sys.meta_path.insert(0,Deny())
from layout_source import load
layout=load(Path(sys.argv[1]))
page=layout.Page('标题',{'玩家':'10/10'}, {}, ['防御'], {'抽牌（无序）':Counter(), '弃牌':Counter(), '消耗':Counter()})
assert page.text('第1回合',opening=True).startswith('标题\\n第1回合|本场已掉0血')
assert layout.face({'name':'打击','cost':1,'description':'造成6点伤害。'}, {})=='打击（1费）造成6点伤害。'
assert not any(name.startswith('sts2_rs') for name in sys.modules)
"""
        subprocess.run(
            [sys.executable, "-c", code, str(SOURCE)],
            check=True,
            cwd=Path(__file__).parent,
        )

    def test_existing_board_text(self):
        from bridge import NativeCombat
        from scripts.combat_turn_preview import face

        row = json.loads((HOME / "first-point.json").read_text())

        def execute(action):
            raise AssertionError("排版检查不可执行动作")

        game = NativeCombat(row["before"], row["context"], execute)
        layout = load(SOURCE)
        page = layout.Page(**vars(game.board.page))
        for label in ("第1回合", "第2回合", "第2回合（额外）"):
            for opening in (False, True):
                self.assertEqual(
                    page.text(label, opening=opening),
                    game.board.page.text(label, opening=opening),
                )
        for card in game.board.view["hand"]:
            self.assertEqual(
                layout.face(card, game.board.slots), face(card, game.board.slots)
            )


if __name__ == "__main__":
    unittest.main()
