"""变化扩展：候选池、留出、等级与原生结算。"""

from collections import Counter

import pytest

from datagen.knowledge import hidden_rules_transform as rules
from datagen.knowledge import hidden_rules_v1 as base
from datagen.knowledge.merged_v3.exam import normalized
from datagen.knowledge.merged_v5 import train_question
from eval.knowledge_exam import grade_question
from sim.env import EXCLUDED_EVENT_IDS, SpireEnv


def test_confirmed_pool_and_eligibility():
    assert rules.possible("STRIKE_IRONCLAD", "FLAME_BARRIER", False)
    assert not rules.possible("STRIKE_IRONCLAD", "DEFEND_IRONCLAD", False)
    assert not rules.possible("STRIKE_IRONCLAD", "DASH", True)
    assert rules.possible("STRIKE_SILENT", "DASH", True)
    for original in ("BREAK", "DUAL_WIELD", "LANTERN_KEY", "SOUL"):
        assert rules.possible(original, "JACKPOT", True)
    assert rules.possible("WOUND", "BURN", True)
    assert not rules.possible("WOUND", "SOOT", True)
    assert rules.possible("DOUBT", "ASCENDERS_BANE", False)
    assert not rules.possible("DOUBT", "ASCENDERS_BANE", True)
    assert rules.possible("ANGER", "FEED", False)
    assert not rules.possible("ANGER", "FEED", True)
    assert not rules.possible("ANGER", "ANGER", False)
    for cid in ("WOUND", "ASCENDERS_BANE", "LANTERN_KEY"):
        with pytest.raises(ValueError):
            rules.possible(cid, "FINESSE", False)


def test_native_transform_cells():
    report = rules.verify(12)
    assert len(report["cells"]) == 2 * len(rules.SAMPLE_CARDS)
    by_case = {(r["card"], r["combat"]): r for r in report["cells"]}
    assert by_case["伤口", True]["rarities"] == {"Status": 12}
    assert by_case["伤口", False]["rarities"] == {"Status": 12}
    assert by_case["进阶之灾", True]["rarities"] == {"Curse": 12}
    assert by_case["进阶之灾", False]["blocked"] == 12
    assert by_case["灯火钥匙", False]["blocked"] == 12


def test_extension_is_disjoint_and_does_not_change_previous_groups():
    train, exam, refs = rules.records()
    assert (train, exam) == rules.records()[:2]
    old_train, old_exam, _ = base.make_records()
    assert rules._prefixes(old_train, old_exam) == rules.PREFIX
    all_train = [normalized(train_question(r)) for r in old_train + train]
    all_exam = [normalized(r["question"]) for r in old_exam + exam]
    assert len(all_train) == len(set(all_train)) and len(all_exam) == len(set(all_exam))
    assert not set(all_train) & set(all_exam)
    for split, rows in (("train", train), ("exam", exam)):
        by_group: Counter[tuple[str, str, bool]] = Counter()
        for row in rows:
            meta = row["metadata"]
            if meta["rule_kind"] == "recall":
                continue
            assert meta["seed"] == rules.SEEDS[split] and meta["seed"] not in base.HOLDOUT
            question = train_question(row) if split == "train" else row["question"]
            assert "木雕" not in question and "螺旋漩涡" not in question
            if "熵" in question and question.startswith("熵"):
                assert question.startswith(rules.ENTROPY)
            answer = row["answer"] if split == "exam" else meta["answer_value"]
            by_group[meta["rule_group"], meta["rule_kind"], answer] += 1
        assert all(n == by_group[g, k, not value] for (g, k, value), n in by_group.items())
    assert {r["metadata"].get("scenario_key") for r in train} & {r["metadata"].get("scenario_key") for r in exam} == {None}
    assert all(grade_question(text, item)["correct"] for item, text in refs)
    assert {"WOOD_CARVINGS", "SPIRALING_WHIRLPOOL"} <= set(EXCLUDED_EVENT_IDS)


def test_interactive_hopper_reward_keeps_gold_on_either_branch():
    env = SpireEnv().reset(rules.SAMPLE_SEED, mode="agent", neow_start=False, interactive_stolen_card_reward=True)
    rm = env.rm
    assert rm is not None
    cards = (base.HopperCard("BATTLE_TRANCE", upgraded=True),) + (base.HopperCard("STRIKE_IRONCLAD"),) * 5
    assert rm.debug_set_master_deck([{"id": c.id, "upgraded": c.upgraded} for c in cards]) == []
    rm.debug_enter_combat(base.hopper_fixture(rules.SAMPLE_SEED, 0, cards, hp=1), "monster")
    gold = rm.gold
    rm.take_action({"action": "end_turn"})
    rm.take_action(next(a for a in rm.available_actions() if a.get("target_index") == 0))
    assert rm.gold > gold
    paid = rm.gold
    def reward_actions(run):
        # 合法的补充药水动作不改变奖励的选项。
        return {a["action"] for a in run.available_actions()} - {"discard_potion", "use_potion"}

    for action, count in (("reclaim_stolen_card", 6), ("skip_stolen_card", 5)):
        branch = rm.clone()
        assert reward_actions(branch) == {"reclaim_stolen_card", "skip_stolen_card"}
        branch.take_action({"action": action})
        assert branch.gold == paid and len(branch.master_deck_detailed()) == count
        assert reward_actions(branch) == {"pick_card_reward"}
