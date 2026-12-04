"""解包运行时实际执行8×4诚实推演，验证评分不调用真实宿主；无模型网络请求。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ["NATIVE_INDEPENDENT_ROOT"])
sys.path.insert(0, str(ROOT / "ours/native_combat"))


def main():
    from bridge import NativeCombat
    from harness.tools import REGISTRY
    from worker import SYSTEM, rollout, script_policy

    fixture = json.loads((ROOT / "out/native-combat/first-point.json").read_text())

    def execute(action):
        raise AssertionError("评分错误调用了真实宿主")

    game = NativeCombat(fixture["before"], fixture["context"], execute)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": game.board.page.text(game.label(), opening=True)},
    ]
    schemas = [schema for schema, _ in REGISTRY.values()]
    out = ROOT / "out/independent-rollout"
    out.mkdir(parents=True, exist_ok=True)
    reply, wire = rollout(
        game,
        lambda messages, tools, number: script_policy(game, number),
        messages,
        schemas,
        1,
        out,
    )
    worlds = wire["proposal_worlds"]
    assert len(worlds) == 8 and all(len(values) == 4 for values in worlds.values())
    result = {
        "complete": True,
        "proposals": len(worlds),
        "worlds_per_proposal": 4,
        "real_host_calls": 0,
        "chosen": wire["chosen"],
        "scores": wire["proposal_scores"],
        "call": reply.call,
    }
    (out / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
