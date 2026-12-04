"""建局模式、独立药水开关及真实 PPO 目标选择回归。"""

from typing import Any

import pytest
import sts2_rs

from sim.descriptions import Descriptions
from sim.env import EXCLUDED_EVENT_IDS, SpireEnv, Teacher
from sim.observation import ObservationBuilder


def test_wrapper_default_remains_parity_and_normal_neow():
    env = SpireEnv().reset(0)
    rm: Any = env.rm
    assert env.mode == rm.mode == "parity"
    assert env.interactive_potion_swap is rm.interactive_potion_swap is False
    assert env.game_version == "v0.111.0"
    assert env.phase == "event" and rm.current_event_name() == "Neow"
    assert env.excluded_events == EXCLUDED_EVENT_IDS


@pytest.mark.parametrize("mode", ["parity", "agent"])
@pytest.mark.parametrize("swap", [False, True])
def test_clone_preserves_mode_independent_potion_flag_and_exclusions(mode, swap):
    env = SpireEnv().reset(3, mode=mode, interactive_potion_swap=swap, excluded_events=["TRIAL"])
    twin = env.clone()
    for item in (env, twin):
        rm: Any = item.rm
        assert item.mode == rm.mode == mode
        assert item.interactive_potion_swap is rm.interactive_potion_swap is swap
        assert item.excluded_events == ("TRIAL",)
    assert twin.legal_actions() == env.legal_actions()
    env.reset(3)
    rm = env.rm
    assert env.mode == rm.mode == "parity"
    assert env.interactive_potion_swap is rm.interactive_potion_swap is False
    assert env.excluded_events == EXCLUDED_EVENT_IDS


def test_unknown_mode_is_rejected_by_engine():
    with pytest.raises(ValueError, match="unknown mode"):
        SpireEnv().reset(0, mode="interactive")


@pytest.mark.parametrize("relic,kind,pending", [
    ("PRECISE_SCISSORS", "remove_deck_card", "pending_deck_removals"),
    ("POMANDER", "upgrade_deck_card", "pending_deck_upgrades"),
    ("NEW_LEAF", "transform_deck_card", "pending_deck_transforms"),
])
def test_real_relic_obtain_surfaces_agent_target_but_parity_auto_resolves(relic, kind, pending):
    for mode in ("parity", "agent"):
        env = SpireEnv().reset(0, mode=mode, neow_start=False)
        rm: Any = env.rm
        rm.force_add_relic(relic)
        assert rm.mode == mode
        assert getattr(rm, pending) == (1 if mode == "agent" else 0)
        if mode == "agent":
            assert all(a["action"] == kind for a in env.legal_actions())
            twin = env.clone()
            assert getattr(twin.rm, pending) == 1
            env.step(env.legal_actions()[-1])
            assert getattr(rm, pending) == 0
            assert getattr(twin.rm, pending) == 1
        else:
            assert not any(a["action"] == kind for a in env.legal_actions())


@pytest.mark.parametrize("kind", ["remove", "upgrade", "transform", "smith", "enchant"])
def test_teacher_really_scores_and_applies_target_in_agent_mode(kind):
    env = SpireEnv().reset(0, mode="agent", neow_start=False)
    rm: Any = env.rm
    rm.force_add_card("INFLAME")
    if kind == "remove":
        rm.debug_queue_deck_removals(1)
    elif kind == "upgrade":
        rm.debug_queue_deck_upgrades(1)
    elif kind == "transform":
        rm.debug_queue_deck_transforms(1)
    elif kind == "enchant":
        rm.debug_queue_deck_enchant("SHARP", amount=2)
    else:
        options = rm.debug_enter_rest_site()
        env.step({"action": "rest_option", "idx": options.index("SMITH")})
    before = rm.master_deck_detailed(), rm.master_deck_enchantments()
    rng = rm.rng_counters()
    teacher = Teacher(seed=0)
    scored = teacher.agent.evaluate_with_actions(rm)
    assert scored is not None
    actions, probabilities, _value, argmax = scored
    assert len(actions) == len(probabilities) == 11
    assert abs(sum(probabilities) - 1) < 1e-5
    assert max(probabilities) - min(probabilities) > 1e-4
    assert actions[argmax]["idx"] != 0  # 实测按内容选牌，区别于默认取第一张。
    assert (rm.master_deck_detailed(), rm.master_deck_enchantments()) == before
    assert rm.rng_counters() == rng  # evaluate 未提前执行或消费随机流。
    record = teacher.step(env)
    assert record is not None and record["action"] == actions[argmax]
    assert rm.mode == env.mode == "agent"
    after = rm.master_deck_detailed(), rm.master_deck_enchantments()
    assert after != before
    if kind == "remove":
        assert len(after[0]) == len(before[0]) - 1 and rm.pending_deck_removals == 0
    elif kind == "upgrade":
        assert rm.pending_deck_upgrades == 0 and sum(up for _, up in after[0]) == 1
    elif kind == "transform":
        assert rm.pending_deck_transforms == 0 and len(after[0]) == len(before[0])
    elif kind == "smith":
        assert sum(up for _, up in after[0]) == 1
    else:
        assert rm.pending_deck_enchants == 0 and any(after[1])


@pytest.mark.parametrize("mode", ["parity", "agent"])
def test_shop_removal_already_exposes_each_deck_index_in_both_modes(mode):
    env = SpireEnv().reset(0, mode=mode, neow_start=False)
    rm: Any = env.rm
    rm.force_add_card("INFLAME")
    rm.set_player(gold=999)
    rm.debug_open_shop({"cards": [], "relics": [], "potions": [], "removal_cost": 75, "removal_used": False})
    legal = env.legal_actions()
    indices = [a["deck_idx"] for a in legal if a["action"] == "shop_remove_card"]
    assert indices == list(range(11))
    decision = ObservationBuilder(lang="eng").observe(env)["decision"]
    assert "removable_indices" not in decision
    targets = decision["target_options"]
    assert sorted(index for row in targets for index in (row["deck_indices"] if isinstance(row["deck_indices"], list) else [row["deck_indices"]])) == indices
    from sim.actions import prepare_actions

    menu = prepare_actions(env)
    for row in targets:
        action = menu.actions[row["action_number"] - 1]
        assert action["action"] == "shop_remove_card"
        assert action["deck_idx"] in (row["deck_indices"] if isinstance(row["deck_indices"], list) else [row["deck_indices"]])
        card_id = rm.master_deck_detailed()[action["deck_idx"]][0]
        assert row["name"] == Descriptions("eng").name("cards", card_id)
        assert Descriptions().name("cards", card_id) in menu.labels[row["action_number"] - 1]
    before = rm.master_deck_detailed()
    env.step({"action": "shop_remove_card", "deck_idx": 10})
    assert rm.master_deck_detailed() == before[:10]
    assert rm.gold == 924 and rm.shop_inventory()["removal_used"]
    assert not any(a["action"] == "shop_remove_card" for a in env.legal_actions())
    assert rm.mode == mode


@pytest.mark.parametrize("mode", ["parity", "agent"])
def test_smith_already_exposes_each_target_in_both_modes(mode):
    env = SpireEnv().reset(0, mode=mode, neow_start=False)
    rm: Any = env.rm
    rm.force_add_card("INFLAME")
    options = rm.debug_enter_rest_site()
    env.step({"action": "rest_option", "idx": options.index("SMITH")})
    assert env.legal_actions() == [{"action": "smith_card", "idx": i} for i in range(11)]
    before = rm.master_deck_detailed()
    teacher = Teacher(seed=0)
    actions, _probabilities, _value, argmax = teacher.agent.evaluate_with_actions(rm)
    record = teacher.step(env)
    assert record is not None and record["action"] == actions[argmax] == {"action": "smith_card", "idx": 10}
    assert rm.master_deck_detailed() == before[:10] + [("Inflame", True)]
    assert rm.mode == mode


def test_custom_engine_bundle_is_not_overridden_by_teacher_or_clone():
    env = SpireEnv().reset(0, neow_start=False)
    # 上游重建的自定义场景可以只有部分开关；wrapper 不强制切模式。
    engine: Any = sts2_rs  # PyO3 动态导出没有 RunManager 的类型桩。
    env.rm = engine.RunManager(seed=0, game_version="v0.111.0", interactive_card_removal=True)
    rm: Any = env.rm
    assert rm.mode == "custom"
    twin = env.clone()
    twin_rm: Any = twin.rm
    assert twin_rm.mode == "custom"
    teacher = Teacher(seed=0)
    teacher.step(env)
    assert rm.mode == "custom"


@pytest.mark.parametrize("mode", ["parity", "agent"])
def test_mode_and_seed_never_enter_player_snapshot(mode):
    env = SpireEnv().reset(13, mode=mode, interactive_potion_swap=True)
    snapshot = ObservationBuilder(lang="eng").observe(env)

    def check(value):
        if isinstance(value, dict):
            assert not {"seed", "mode", "decision_mode", "interactive_potion_swap"} & value.keys()
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)

    check(snapshot)
