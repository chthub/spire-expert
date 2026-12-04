"""老师回放重放已录制的AlphaDefect贪心战斗；不重新搜索或改招。"""

import gzip
import json

from combat_backends import CombatDecision


class RecordedAlphaDefect:
    executor = "AlphaDefect录制回放"

    def __init__(self, path):
        self.battles = []
        previous = False
        with gzip.open(path, "rt") as stream:
            next(stream)
            for line in stream:
                row = json.loads(line)
                combat = bool(row["combat"])
                if combat:
                    if not previous:
                        self.battles.append([])
                    self.battles[-1].append(row)
                previous = combat
        self.battle = -1
        self.cursor = 0

    def begin_battle(self):
        if self.battle >= 0 and self.cursor != len(self.battles[self.battle]):
            raise RuntimeError("前一场老师战斗动作尚未重放完")
        self.battle += 1
        self.cursor = 0
        if self.battle >= len(self.battles):
            raise RuntimeError("老师战斗记录已用尽")

    def choose(self, observation, context):
        rows = self.battles[self.battle]
        if self.cursor >= len(rows):
            raise RuntimeError("当前老师战斗动作提前用尽")
        row = rows[self.cursor]
        if int(observation.decision) != row["d"]:
            raise RuntimeError("老师战斗选择停点与原生当前阶段不同")
        if not 0 <= row["a"] < observation.num_actions:
            raise RuntimeError("老师战斗动作不在当前候选表")
        self.cursor += 1
        return CombatDecision(
            row["a"],
            self.executor,
            {"source_battle": self.battle, "source_combat_step": self.cursor - 1},
        )

    def verify_complete(self):
        if self.battle != len(self.battles) - 1 or self.cursor != len(
            self.battles[self.battle]
        ):
            raise RuntimeError("老师战斗未全部重放")
