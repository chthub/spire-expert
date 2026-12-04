"""已有三项推演缺口的说明回归，不创建游戏或增加夹具范围。"""
from __future__ import annotations

import pytest

from datagen.knowledge.batch2 import monster_source as source
from datagen.knowledge.batch2.monster_full import pending_for
from datagen.knowledge.batch2.monster_text import enemy_name


@pytest.mark.parametrize(("ident", "move", "words"), [
    ("BYGONE_EFFIGY", "SLEEP", ("没有正常初始入口", "均已执行")),
    ("TEST_SUBJECT", "RESPAWN", ("回合内部结算", "两次复活", "第三阶段")),
    ("THIEVING_HOPPER", "STUNNED_MOVE", ("振翅", "非致死穿透攻击", "缺口")),
])
def test_pending_reasons_identify_actual_missing_conditions(ident: str, move: str, words: tuple[str, ...]) -> None:
    graph = source.graph(ident)
    assert graph["nodes"][move]["type"] == "move"
    entity = {"entity_id": ident, "name": enemy_name(ident), "audit": {
        "unexecuted_moves": [move], "unexecuted_condition_targets": [],
        "unverified_innate_powers": [], "engine_errors": [],
    }}
    row = pending_for(entity)
    assert row is not None
    assert row["status"] == "partial"
    assert all(word in row["reason"] for word in words)
    if ident == "BYGONE_EFFIGY":
        assert move not in graph["initial_literals"]
        assert not any(n.get("next") == move or any(b["target"] == move for b in n.get("branches", [])) for n in graph["nodes"].values())
    elif ident == "THIEVING_HOPPER":
        from datagen.knowledge.batch2.powers import verified_rules
        assert graph["nodes"][move]["next"] == "ESCAPE_MOVE"
        assert any("层数耗尽" in fact and "眩晕" in fact for fact in verified_rules("FLUTTER"))
