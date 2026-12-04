"""第二批敌人样例的真实引擎、源码漂移与训练/闭卷分离回归。"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from hashlib import sha256
from itertools import pairwise
from typing import Any

import pytest

from datagen.knowledge import source
from datagen.knowledge.batch2 import monster_support as s
from datagen.knowledge.batch2 import monsters as m

Record = dict[str, Any]


@pytest.fixture(scope="module")
def batch() -> Record:
    return m.generate()


@pytest.fixture(scope="module")
def entities(batch: Record) -> dict[str, Record]:
    return {r["entity_id"]: r for r in batch["entities"]}


def test_inventory_is_real_roster_and_probe_does_not_mislabel_samples(
    batch: Record,
) -> None:
    inventory = set(batch["inventory"])
    assert len(inventory) == 116
    assert set(s.database()) <= inventory
    assert inventory - set(s.database()) == {"DENSE_VEGETATION_WRIGGLER"}
    assert not inventory & s.TEST_FIXTURES
    assert set(batch["inventory"]) == set(m.SPECS) | {
        r["entity_id"] for r in batch["pending"]
    }
    probes = batch["inventory_audit"]["results"]
    assert len(probes) == len(s.inventory_variants()) == 121
    assert all(r["spawned"] for r in probes), [r for r in probes if not r["spawned"]]
    assert all(r["turns_executed"] == 3 or r["combat_ended"] for r in probes)
    demon = next(r for r in probes if r["entity_id"] == "KNOWLEDGE_DEMON")
    assert demon["choices_resolved"], "知识恶魔须真的解决战斗选择后再继续"
    assert all(r["status"] == "not_sampled" for r in batch["pending"])
    assert all(
        r["reason_category"] == "fixture_not_implemented" for r in batch["pending"]
    )
    assert batch["inventory_audit"]["cannot_simulate"] == []
    json.dumps(batch, ensure_ascii=False, allow_nan=False)


@pytest.mark.parametrize("ident", m.SPECS)
def test_plain_chinese_documents_and_independent_questions(
    entities: dict[str, Record], ident: str
) -> None:
    r = entities[ident]
    assert r["category"] == "monsters"
    assert "```rust\n" in r["document"]
    assert "v0.111.0" in r["document"]
    assert 4 <= len({qa["fact_id"] for qa in r["qa"]}) <= 10
    assert len(r["qa"]) == len({qa["question"] for qa in r["qa"]})
    by_fact: dict[str, list[Record]] = {}
    for qa in r["qa"]:
        by_fact.setdefault(qa["fact_id"], []).append(qa)
        assert not re.search(r"[A-Za-z_]", qa["question"] + qa["answer"])
        assert "只输出" not in qa["question"]
    assert all(len(rows) == 3 for rows in by_fact.values())
    train_questions = {qa["question"] for qa in r["qa"]}
    for q in r["exams"]:
        assert q["question"] not in train_questions
        assert not re.search(r"[A-Za-z_]", q["question"])
        if "options" in q:
            assert len(q["options"]) == len(set(q["options"])) == 4
            assert q["answer"] in "ABCD"
            assert all(not re.search(r"[A-Za-z_]", text) for text in q["options"])
        else:
            assert isinstance(q["answer"], int)
    evidence = [e for e in r["evidence"] if e.get("kind") == "engine_execution"]
    assert all(e["seed"] >= 20 and e["version"] == "v0.111.0" for e in evidence)
    assert r["audit"]["ascensions_checked"] == list(range(11))


@pytest.mark.parametrize("ident", m.SPECS)
def test_rephrasing_changes_sentences_without_losing_conditions(
    entities: dict[str, Record], ident: str
) -> None:
    grouped: dict[str, list[Record]] = {}
    for qa in entities[ident]["qa"]:
        grouped.setdefault(qa["fact_id"], []).append(qa)
    names = {row["name"]["zhs"] for row in s.database().values()}
    named_terms = names | {
        "未升级愤怒",
        "愤怒",
        "甲虫冲锋",
        "为了女王",
        "跺地",
        "横冲直撞",
        "黏液",
        "黏糊射击",
        "猛砸",
        "易伤孢子",
        "脆弱孢子",
    }
    for fact, rows in grouped.items():
        assert [row["question_variant"] for row in rows] == [0, 1, 2]
        assert len({row["answer"] for row in rows}) == 1
        original = rows[0]["question"]
        for row in rows[1:]:
            rewritten = row["question"]
            assert original not in rewritten, "不能只在完整原题前后加套话"
            assert Counter(re.findall(r"\d+", original)) == Counter(
                re.findall(r"\d+", rewritten)
            )
            assert all(term in rewritten for term in named_terms if term in original)
            assert not rewritten.startswith(("请说明：", "换个说法问，"))
        for row in rows:
            question = row["question"]
            if fact.startswith("turn_"):
                assert "不出牌" in question and "结束回合" in question
                assert "开战" in question
                assert re.search(r"未受攻击|没有被攻击|没有挨过攻击", question)
            if fact == "next_intent":
                assert "空过" in question and "开战" in question
                assert re.search(r"未受攻击|没受攻击", question)
            if fact.startswith("calculation_"):
                parameters = row["parameters"]
                assert f"进阶{parameters['ascension']}" in question
                assert re.search(
                    rf"力量恰(?:为|好){parameters['strength']}(?:点)?", question
                )
                assert f"有{parameters['block']}点格挡" in question
                assert re.search(r"无状态|没有状态", question)
                assert re.search(r"所有牌堆(?:都|均)?为空", question)
                assert re.search(r"只结算这次攻击|仅这次攻击|只算这一次", question)
            if fact.startswith("special_"):
                if "本场没用过甲虫冲锋" in original:
                    assert "本场" in question
                    assert re.search(
                        r"没用过甲虫冲锋|尚未使用甲虫冲锋|从未用过甲虫冲锋", question
                    )
                if "无其他增减益" in original:
                    assert re.search(
                        r"无其他增减益|不存在其他增减益|没有其他增减益", question
                    )
                if "同一个玩家回合" in original:
                    assert "同一个玩家回合" in question
                    assert re.search(r"三次愤怒.*(?:分别|每次)|三次愤怒分别", question)
                    assert "生命" in question
                if "都存活" in original:
                    assert re.search(r"都存活|都还活着|全部存活", question)
                    assert re.search(r"从前到后|从前往后", question)


def test_unknown_rephrasing_or_dropped_conditions_fail_closed() -> None:
    with pytest.raises(ValueError, match="独立问法模板"):
        m.question_variants("只给一个名字就改写。", "unknown")
    with pytest.raises(ValueError, match="独立问法模板"):
        m.question_variants(
            "进阶0的小啃兽从开战起始终没有被攻击。第3次敌方行动是哪招？", "turn_3"
        )


@pytest.mark.parametrize("ident", m.SPECS)
@pytest.mark.parametrize("ascension", range(11))
def test_all_ascensions_replay_real_spireenv(
    entities: dict[str, Record], ident: str, ascension: int
) -> None:
    # 新种子独立重放，不只检查生成器保存的常量或同一对象。
    live = s.trace(ident, ascension, seed=31)
    m.validate_trace(ident, live)
    low, high = s.hp_bounds(ident, ascension)
    assert low <= live["opening"]["enemies"][0]["max_hp"] <= high
    assert entities[ident]["audit"]["hp_bounds"][str(ascension)] == [low, high]
    saved = next(
        e
        for e in entities[ident]["evidence"]
        if e.get("kind") == "engine_execution"
        and "steps" in e
        and e["ascension"] == ascension
        and e["seed"] == 20
    )
    if not m.SPECS[ident].get("random"):
        for actual, recorded in zip(live["steps"], saved["steps"], strict=True):
            a, b = actual["before"]["enemies"][0], recorded["before"]["enemies"][0]
            assert a["move"] == b["move"]
            assert a["intents"] == b["intents"]
            assert a["powers"] == b["powers"]
    assert (
        live["opening"]["enemies"][0]["hp"] == live["opening"]["enemies"][0]["max_hp"]
    )


@pytest.mark.parametrize(
    "ident", [ident for ident, spec in m.SPECS.items() if not spec.get("random")]
)
def test_temporal_answers_include_actual_action_numbers(
    entities: dict[str, Record], ident: str
) -> None:
    live = s.trace(ident, seed=37)
    temporal = [
        qa
        for qa in entities[ident]["qa"]
        if qa["fact_id"].startswith("turn_") or qa["fact_id"] == "next_intent"
    ]
    if len(m.special_cases(ident)) < 3:
        assert temporal
    for qa in temporal:
        assert qa["ascension"] == 0
        step = live["steps"][qa["enemy_turn"] - 1]
        enemy = step["before"]["enemies"][0]
        numbers = qa["action_numbers"]
        assert numbers == m.action_numbers(step)
        assert m.action_detail(step) in qa["answer"]
        if strength := enemy["powers"].get("STRENGTH", 0):
            assert f"本次行动前力量为{strength}点" in qa["answer"]
        else:
            assert "本次行动前力量为0点" not in qa["answer"]
        assert "能力层数无变化" not in qa["answer"]
        assert "敌人格挡为0点" not in qa["answer"]
        attacks = [i for i in enemy["intents"] if i["kind"] == "Attack"]
        for attack in attacks:
            assert (
                f"每段基础伤害{attack['amount']}点，共{attack.get('times', 1)}段"
                in qa["answer"]
            )
        if not attacks:
            for change in (
                numbers["enemy_power_changes"] + numbers["player_power_changes"]
            ):
                assert m.labels()[change["power"]] in qa["answer"]
                assert str(change["before"]) in qa["answer"]
                assert str(change["after"]) in qa["answer"]
            for card, count in numbers["new_cards"].items():
                assert f"{count}张{m.labels()[card]}" in qa["answer"]


def test_action_details_do_not_confuse_status_hp_loss_with_attacks() -> None:
    # 第四轮重斩前有5力量；前轮灼伤在玩家回合末另扣血，整轮损血大于40攻击。
    step = s.trace("MECHA_KNIGHT")["steps"][3]
    enemy = step["before"]["enemies"][0]
    assert enemy["intents"][0]["amount"] == 35
    assert enemy["powers"]["STRENGTH"] == 5
    assert step["hp_loss"] > 40
    text = m.action_detail(step)
    assert "每段基础伤害35点，共1段" in text
    assert "力量为5点" in text
    assert f"{step['hp_loss']}点" not in text
    tainted = copy.deepcopy(step)
    tainted["hp_loss"] = 99999
    tainted["before"]["player_hp"] = 99999
    tainted["after"]["player_hp"] = 1
    assert m.action_detail(tainted) == text
    # 非攻击招式也要给实际数量：吸入加7力量，感染新增3张感染。
    inhale = s.trace("FUZZY_WURM_CRAWLER")["steps"][1]
    assert "力量从0点变为7点" in m.action_detail(inhale)
    infect = s.trace("PHROG_PARASITE")["steps"][2]
    assert "新增3张感染" in m.action_detail(infect)


@pytest.mark.parametrize("ident", m.SPECS)
def test_calculations_are_executed_and_exam_values_are_held_out(
    entities: dict[str, Record], ident: str
) -> None:
    r = entities[ident]
    calculations = [e for e in r["evidence"] if "observed" in e and "base_damage" in e]
    assert len(calculations) == 4
    for row in calculations:
        setup = row["setup"]
        replay = m.calculation(
            ident,
            row["ascension"],
            row["seed"],
            setup["enemy_strength"],
            setup["player_block"],
        )
        assert replay["observed"] == row["expected"] == row["observed"]
        assert replay["observed"] == max(
            0,
            (replay["base_damage"] + setup["enemy_strength"]) * replay["hits"]
            - setup["player_block"],
        )
    assert {
        (c["setup"]["enemy_strength"], c["setup"]["player_block"])
        for c in calculations[:3]
    }.isdisjoint(
        {
            (
                calculations[-1]["setup"]["enemy_strength"],
                calculations[-1]["setup"]["player_block"],
            )
        }
    )
    exam = next(q for q in r["exams"] if q.get("group_id") == "attack_damage")
    assert exam["answer"] == calculations[-1]["observed"]


@pytest.mark.parametrize("ascension", range(11))
def test_health_boundaries_waking_and_positions_really_execute(ascension: int) -> None:
    for ident in (
        "CEREMONIAL_BEAST",
        "FROG_KNIGHT",
        "LAGAVULIN_MATRIARCH",
        "SLUMBERING_BEETLE",
        "NIBBIT",
    ):
        assert m.special_cases(ident, ascension)
    # 同场站位带来的错位循环在真实动作后保留，不能把全部敌人按单独出现的顶撞处理。
    env = s.fixture(["NIBBIT", "NIBBIT"], ascension, seed=32)
    s.end_turn(env)
    assert [e["move_state"] for e in s.wire(env)["encounter"]] == ["HISS", "BUTT"]
    assert s.powers(s.wire(env)["encounter"][1])["STRENGTH"] == (
        2 if ascension < 9 else 3
    )


def test_exact_random_rules_come_from_source_not_sample_frequencies() -> None:
    code = s.function(s.CONTENT + "monsters/act1_weak.rs", "create_leaf_slime_s_ai")[
        "code"
    ]
    assert code.count("weight: 1.0") == 2
    assert code.count("MoveRepeatType::CannotRepeat") == 2
    code = s.function(s.CONTENT + "monsters/act1_overgrowth.rs", "create_flyconid_ai")[
        "code"
    ]
    assert 'br_cd("VULNERABLE_SPORES", MoveRepeatType::CannotRepeat, 3)' in code
    assert 'br_cd("FRAIL_SPORES", MoveRepeatType::CannotRepeat, 2)' in code
    fallback = s.function(s.CORE + "monster_ai.rs", "resolve_random_branch")["code"]
    assert "if total <= 0.0" in fallback and ".first()" in fallback
    # 这些历史使所有正常有效权重都为零，真实执行印证首分支兜底能突破冷却。
    r = s.trace("FLYCONID", seed=22, turns=8)
    moves = [step["before"]["enemies"][0]["move"] for step in r["steps"]]
    assert moves[:5] == [
        "SMASH",
        "VULNERABLE_SPORES",
        "FRAIL_SPORES",
        "SMASH",
        "VULNERABLE_SPORES",
    ]
    assert moves[4] == moves[1], "间隔三轮仍在三轮冷却范围内，来自零权重兜底"
    assert all(a != b for a, b in pairwise(moves))
    # 不以19个种子的出现次数写概率；只要求实际可观察到两种开局。
    starts = {
        s.trace("LEAF_SLIME_S", seed=seed, turns=1)["opening"]["enemies"][0]["move"]
        for seed in range(20, 39)
    }
    assert starts == {"BUTT", "GOOP"}


def test_version_specific_111_enemy_overrides_execute() -> None:
    env = s.fixture("MECHA_KNIGHT", ascension=9)
    s.end_turn(env)
    intents = s.wire(env)["encounter"][0]["intents"]
    assert intents[0]["kind"] == "Attack" and intents[0]["amount"] == 12
    s.end_turn(env)
    assert s.cards(s.wire(env))["BURN"] == 4
    assert s.wire(s.fixture("ENTOMANCER", ascension=8))["encounter"][0]["max_hp"] == 165
    assert s.wire(s.fixture("AEONGLASS"))["encounter"][0]["intents"][0]["amount"] == 22


def test_fixture_rejects_reserved_seeds() -> None:
    with pytest.raises(ValueError, match="种子"):
        s.fixture("NIBBIT", seed=19)


@pytest.mark.parametrize(
    ("path", "digest"),
    [
        (
            s.CONTENT + "monsters/act1_weak.rs",
            "f5c3c9d3b86fca9e285d4fe10bf2d40a01efebda9596428e61ddacdd48179aae",
        ),
        (
            s.CONTENT + "monsters/act1_overgrowth.rs",
            "b55466d2a4b3e02d20afdf5ad9542380fa5a4c0ba9b4bf85b351d33c630c2ec0",
        ),
        (
            s.CONTENT + "monsters/act1_underdocks.rs",
            "ea32a3b27c3229878d1a74ce3c65edea52b56db655e46a9390c569f890367adb",
        ),
        (
            s.CONTENT + "monsters/act2_hive.rs",
            "8d48184c9406e9a5da4a53b6d5e51b51e1cbb14debd7375d1777b1b6dbc00221",
        ),
        (
            s.CONTENT + "monsters/act3_glory.rs",
            "2725e25d1ff7c5553f23f8a5b62354003d73923c4b843bb7668bb9d5dc778a0c",
        ),
        (
            s.CONTENT + "ascension_scaling.rs",
            "038914ef8ff88fe26da0a5d1c334356b803c14d0c76f4f7370f949c1b8c3df36",
        ),
        (
            s.CORE + "monster_ai.rs",
            "7b2e2879b55d789cf81ed13843e73e21f602ad5a193f102573530ed9987bba07",
        ),
        (
            s.CORE + "monsters.rs",
            "dbab167b80c57cba3a24d1d346365fe6e3af5e79dfef9d33be73d096f66a7e86",
        ),
    ],
)
def test_reviewed_production_source_has_not_drifted(path: str, digest: str) -> None:
    assert sha256((s.ROOT / path).read_bytes()).hexdigest() == digest, (
        "源码改变后必须复审中文规则"
    )


def test_extracted_source_is_production_only(entities: dict[str, Record]) -> None:
    for entity in entities.values():
        for evidence in entity["evidence"]:
            if "code" not in evidence:
                continue
            code = evidence["code"]
            assert source.strip_comments(code) == code
            try:
                source._pairs(source._tokens(code))
            except ValueError:
                # 已核对能力教材保留生产切片，切片可以跨函数边界；重读实际源码复现。
                from datagen.knowledge.batch2.power_catalog import fragment

                assert (
                    evidence.get("layout") == "production_indentation_and_line_breaks"
                )
                assert (
                    fragment(
                        evidence["path"], evidence["start_line"], evidence["end_line"]
                    )["code"]
                    == code
                )
            else:
                assert source.strip_tests(code) == code
            assert "#[test]" not in code and "#[cfg(test)]" not in code
            assert "V0_113_0" not in code
            assert evidence["start_line"] <= evidence["end_line"]
