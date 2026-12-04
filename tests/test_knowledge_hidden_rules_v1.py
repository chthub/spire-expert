"""知识增量的公式、判分、留出与原生奖励接口回归。"""

import re
from collections import Counter
from fractions import Fraction

import pytest

from datagen.knowledge import hidden_rules_v1 as rules
from datagen.knowledge.merged_v3.build import write_jsonl
from datagen.knowledge.merged_v3.exam import normalized
from datagen.knowledge.merged_v5 import train_question
from eval.knowledge_exam import grade_question
from sim.compact_view import format_compact_text, rarity_probability_text


def test_rarity_boundaries_and_multi_roll():
    assert [rules.rarity_odds(0, loc, -500)[0] for loc in rules.RARE_SOURCES] == [0, 500, 400]
    assert [rules.rarity_odds(7, loc, -500)[0] for loc in rules.RARE_SOURCES] == [0, 0, 0]
    assert rules.rarity_odds(7, "普通战", -500) == (0, 3349, 6651)
    assert rules.rarity_odds(0, "普通战", 500) == (800, 3700, 5500)
    assert rules.rarity_odds(7, "首领", -500) == (10000, 0, 0)
    for asc, reaches_cap in ((0, 45), (7, 90)):
        assert rules.rarity_offset(asc, reaches_cap - 1) < rules.CAP
        assert rules.rarity_offset(asc, reaches_cap) == rules.rarity_offset(asc, reaches_cap + 1) == rules.CAP
    assert rules.any_rare(0, "精英", -500, 3) == 1 - Fraction(95 * 94 * 93, 100**3)
    assert rules.any_rare(0, "商店", -500, 5) == 1 - Fraction(96, 100)**5


def test_rarity_input_lines_and_answers_match_compact_view():
    def displayed(asc, offset):
        return rarity_probability_text(offset / 10000, asc)

    assert displayed(5, 500) == "战8%|精15%|店14%"
    assert displayed(7, 1100) == "战12%|精16%|店16%"
    for case in rules.rare_cases():
        if case.family not in {"extract", "line_compare", "line_update"}:
            continue
        scarcity, offset = case.state
        asc = 7 if scarcity else 0
        text = displayed(asc, offset)
        expected_line = format_compact_text({"公开局面": {"稀有牌概率": text}}).splitlines()[1]
        for prompt in case.prompts:
            lines = [line for line in prompt.splitlines() if "稀有牌概率:" in line]
            assert lines == [expected_line]
            assert re.fullmatch(r"  稀有牌概率: 战\d+%\|精\d+%\|店\d+%", lines[0])
            if case.family == "extract":
                room = next(room for room in rules.RARE_SOURCES if room in prompt.splitlines()[-1])
                p = rules.rarity_odds(asc, room, offset)[0]
                assert type(case.answer) is int and case.answer == (p + 50) // 100
            elif case.family == "line_compare":
                elite, shop = ((rules.rarity_odds(asc, room, offset)[0] + 50) // 100 for room in ("精英", "商店"))
                expected = {"精英栏比商店栏高": elite > shop, "商店栏比精英栏高": shop > elite,
                            "精英栏和商店栏相同": elite == shop}
                statement = next(s for s in expected if s in prompt)
                assert case.answer is expected[statement]
            else:
                step = 50 if scarcity else 100
                candidates = [o for o in range(rules.RESET, rules.CAP + 1, step) if displayed(asc, o) == text]
                history = re.search(r"已连续生成(\d+)张非稀有牌", prompt)
                if scarcity:
                    assert history is not None
                    start = rules.rarity_offset(asc, int(history[1]))
                    assert start in candidates
                else:
                    assert history is None and len(candidates) == 1
                    start = candidates[0]
                future = re.search(r"(?:再出|又生成)(\d+)张非稀有", prompt)
                assert future is not None
                updated = min(rules.CAP, start + step * int(future[1]))
                room = next(room for room in rules.RARE_SOURCES if room + "栏" in prompt)
                p = rules.rarity_odds(asc, room, updated)[0]
                assert type(case.answer) is int and case.answer == (p + 50) // 100


def test_prices_and_room_formulae():
    assert rules.shop_price("无色牌", "稀有", Fraction(1)) == 172
    assert rules.shop_price("本角色牌", "罕见", Fraction(1), sale=True) == 37
    assert rules.price_bounds("遗物", "商店专属") == (170, 230)
    assert [rules.removal(5, i) for i in range(3)] == [75, 100, 125]
    assert [rules.removal(6, i) for i in range(3)] == [100, 150, 200]
    assert [rules.gold_bounds(room, 3) for room in rules.GOLD] == [(7, 15), (26, 33), (75, 75), (31, 39)]
    assert rules.gold_bounds("普通战", 3, Fraction(1, 2)) == (4, 8)
    assert rules.gold_expectation("宝箱", 3) == Fraction(384, 11)
    assert rules.potion_odds("精英", 1, 2) == 6250
    assert rules.potion_odds("首领", 1, 2) == 5000
    assert rules.rest_heal(40, 81) == 24
    assert rules.rest_heal(79, 81) == 2


def test_unknown_room_weights_freeze_and_reset():
    first = rules.unknown_update(rules.UNKNOWN_BASE, "事件", frozenset())
    assert first == (20, 4, 6)
    assert rules.unknown_odds(first, rules.BLOCK_SHOP) == {"普通战": 20, "宝箱": 4, "商店": 0, "事件": 76}
    second = rules.unknown_update(first, "事件", rules.BLOCK_SHOP)
    assert second == (30, 6, 6)
    assert rules.unknown_odds(second)["事件"] == 58
    assert rules.unknown_odds(rules.UNKNOWN_BASE)["事件"] == 85
    assert rules.unknown_odds((90, 8, 18)) == {"普通战": 90, "宝箱": 8, "商店": 2, "事件": 0}
    with pytest.raises(ValueError, match="不能出商店"):
        rules.unknown_update(first, "商店", rules.BLOCK_SHOP)


def test_split_schemas_distribution_and_grading():
    train, exam, references = rules.make_records()
    audit = rules.validate(train, exam, references)
    assert not any(audit["checks"].values())
    assert audit["strict_passed"] == len(references)
    assert (train, exam) == rules.make_records()[:2]
    for rows in (train, exam):
        for group in rules.GROUPS:
            records = [r for r in rows if r["metadata"]["rule_group"] == group]
            kinds = Counter(r["metadata"]["rule_kind"] for r in records)
            assert kinds["recall"] and kinds["calc"] and kinds["judge"]
            assert kinds["calc"] + kinds["judge"] + kinds["read"] + kinds["pick"] > kinds["recall"]
            results = Counter(r.get("answer", r["metadata"].get("answer_value")) for r in records
                              if r["metadata"]["rule_kind"] == "judge")
            assert results[True] == results[False] > 0
        assert any(r["metadata"]["rule_kind"] == "read" and "稀有牌概率: 战" in (r.get("question") or train_question(r)) for r in rows)
    train_questions = {normalized(train_question(r)) for r in train}
    assert not train_questions.intersection(normalized(r["question"]) for r in exam)
    for item, content in references:
        if item["metadata"].get("answer_policy") == "calculation_last_line":
            assert content.splitlines()[-1] == str(item["answer"])
            assert grade_question(content, item)["correct"]
            assert not grade_question(content + "。", item)["correct"]


def test_hopper_append_keeps_previous_five_groups(tmp_path):
    train, exam, _ = rules.make_records()
    old_train, old_exam, _ = rules.make_records(include_hopper=False)
    assert train[:len(old_train)] == old_train and exam[:len(old_exam)] == old_exam
    assert write_jsonl(tmp_path / "qa.jsonl", old_train) == "fb46f78b0e173b0caeca33300b0a4055f231f471de97cbb8686725d7f3bfc47e"
    assert write_jsonl(tmp_path / "exam.jsonl", old_exam) == "5ba9105662144fa7494d8757197055b68803822b9e1d817a9d45dc2a636ff543"
    for rows in (train[len(old_train):], exam[len(old_exam):]):
        assert {r["metadata"]["rule_kind"] for r in rows} == {"recall", "pick", "judge", "calc"}
        assert all(r["metadata"].get("seed") not in rules.HOLDOUT for r in rows)


def test_hopper_filters_and_native_endings():
    card = rules.HopperCard
    original = card("DOUBT", "弃牌堆")
    assert rules.hopper_candidates((original, card("BLUDGEON", "手牌"), card("BATTLE_TRANCE", generated=True))) == (original,)
    imbued = card("BLUDGEON", imbued=True)
    basic = card("DEFEND_IRONCLAD", "弃牌堆", upgraded=True)
    assert rules.hopper_candidates((imbued, basic)) == (basic,)
    assert rules.hopper_losses(8, (0, 0, 0), 5) == 52
    assert rules.hopper_losses(9, (5, 30, 4), 5) == 26
    result = rules.verify_hopper()
    assert result["run_results"] == {"击杀保留原牌与升级": 4, "逃走永久少一张且无基础金币": 4}
    assert [r["end_turn"] for r in result["stun"]] == [5, 5, 6]


@pytest.mark.parametrize("asc", [0, 7])
def test_native_boss_reset_and_shop_read_only(asc):
    rare = rules.db_rarities("cards")
    for seed in range(rules.VERIFY_SEED, rules.VERIFY_SEED + 30):
        run = rules.native_run(seed, asc)
        run.dump_card_reward(9, "Monster")
        shop, boss = run.clone(), run.clone()
        stock = shop.dump_shop()
        assert len(stock["cards"]) == 5 and len(stock["colorless"]) == 2
        assert sum(row["on_sale"] for row in stock["cards"]) == 1
        assert stock["removal_cost"] == rules.removal(asc, 0)
        assert all(rare[rules.canonical_id(row["id"])] == "Rare" for row in boss.dump_card_reward(3, "Boss"))
        # 同随机游标比后续奖励，隔离保底与货架消耗随机数的影响。
        run.debug_set_rng_counters(run.run_seed, {"rewards": shop.rng_counters()["rewards"]})
        fresh = rules.native_run(seed, asc)
        fresh.debug_set_rng_counters(fresh.run_seed, {"rewards": boss.rng_counters()["rewards"]})
        assert shop.dump_card_reward(3, "Elite") == run.dump_card_reward(3, "Elite")
        assert boss.dump_card_reward(3, "Elite") == fresh.dump_card_reward(3, "Elite")


def test_native_rest_and_rewards():
    run = rules.native_run(rules.VERIFY_SEED, 2)
    run.set_player(40, 81, None)
    assert run.debug_enter_rest_site() == ["HEAL", "SMITH"]
    run.take_action({"action": "rest_option", "idx": 0})
    assert run.current_hp == 64
    fixture = rules.win_fixture()
    for asc, tier, label in [(0, "monster", "普通战"), (3, "elite", "精英"), (3, "boss", "首领")]:
        run = rules.native_run(rules.VERIFY_SEED, asc)
        lo, hi = rules.gold_bounds(label, asc)
        start = run.gold
        cards = rules.resolve_fixture(run, fixture, tier)
        assert len(set(cards)) == 3
        assert lo <= run.gold - start <= hi
