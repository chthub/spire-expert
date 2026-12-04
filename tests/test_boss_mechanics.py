"""首领特殊机制专题：原生对局实验的关键结论、源码核对全部一致、训练与题库局面不重叠。"""

from __future__ import annotations

from functools import cache
from typing import Any

from datagen.knowledge import boss_mechanics as bm
from datagen.knowledge.boss_cases import obs_insatiable, obs_knowledge, obs_waterfall


@cache
def _all() -> tuple[Any, ...]:
    obs = bm.observe(workers=1)
    secs = bm.sections(obs)
    qa, ex = bm.rows(secs)
    return obs, secs, qa, ex


def test_insatiable_sandpit_kills_and_frantic_escape():
    o = obs_insatiable(0)
    assert [x["after"] for x in o["timeline"]] == [4, 3, 2, 1, None]
    assert (
        o["timeline"][-1]["phase"] == "Defeat" and o["lizard_tail"]["phase"] == "Defeat"
    )
    pd = o["play_detail"]
    assert pd["after"]["sandpit"] == pd["sandpit"] + 1
    assert pd["after"]["energy"] == pd["energy"] - 1
    assert max(pd["after"]["fe"]["discard_pile"]) == 2


def test_knowledge_demon_curse_options():
    o = obs_knowledge(0)
    assert o["curse"]["0"]["choices"] == [
        ["DISINTEGRATION", "MIND_ROT"],
        ["DISINTEGRATION", "SLOTH_STATUS"],
        ["DISINTEGRATION", "WASTE_AWAY"],
    ]


def test_waterfall_explosion_equals_steam_at_death():
    o = obs_waterfall(0)
    for k in o["kills"]:
        assert k["hp_after"] == 999999999
        assert k["explode_plain"]["phase"] == "Victory"
        assert k["explode_plain"]["hits"][0]["dmg"] == k["steam_at_kill"]


def test_all_checks_pass_and_splits_disjoint():
    _, secs, qa, ex = _all()
    assert len(secs) == 24
    assert [c.item for s in secs for c in s.checks if not c.ok] == []
    assert [c for s in secs for c in s.confirm] == []
    train = {(r["metadata"]["boss_mechanic"], r["metadata"]["situation"]) for r in qa}
    exam = {(r["metadata"]["boss_mechanic"], r["metadata"]["situation"]) for r in ex}
    assert not train & exam
    tq = {bm._norm(r["prompt"][1]["content"]) for r in qa}
    assert not [r for r in ex if bm._norm(r["question"]) in tq]
    names = " ".join(s.title + "".join(s.moves) for s in secs)
    assert "Decimillipede" not in names and "（第1段）" not in names


def test_handcrafted_rows_are_engine_scenarios():
    _, secs, qa, ex = _all()
    hq = [r for r in qa if r["metadata"].get("handcrafted")]
    he = [r for r in ex if r["metadata"].get("handcrafted")]
    assert len(hq) > 100 and len(he) > 30
    assert all(r["metadata"].get("intent") for r in hq + he)
    bosses = {s.enc for s in secs if s.room == "首领"}
    per = {
        e: sum(1 for r in hq + he if r["metadata"]["boss_mechanic"] == e)
        for e in bosses
    }
    assert min(per.values()) >= 8, per
