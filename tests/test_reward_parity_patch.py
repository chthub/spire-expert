"""奖励一致性：从战斗结算、奖励工厂和普通商店入口验证补丁 0006。"""

import sts2_rs

VERSION = "v0.111.0"
SEED = 20


def _run():
    return sts2_rs.RunManager(  # pyright: ignore[reportAttributeAccessIssue]
        seed=SEED, character="Ironclad", game_version=VERSION, neow_start=False,
    )


def test_white_beast_statue_rewards_skip_the_drop_roll():
    rm = _run()
    assert rm.force_add_relic("WHITE_BEAST_STATUE")
    combat = sts2_rs.build_scenario_state(  # pyright: ignore[reportAttributeAccessIssue]
        seed=SEED, character="Ironclad", deck=["STRIKE_IRONCLAD"], encounter="NIBBITS_WEAK",
        hp=80, max_hp=80, relics=[], potions=[], game_version=VERSION,
    )
    state = sts2_rs.state_to_dict(combat)  # pyright: ignore[reportAttributeAccessIssue]
    assert len(state["encounter"]) == 1
    state["encounter"][0]["hp"] = 1
    prepared = sts2_rs.state_from_dict(state)  # pyright: ignore[reportAttributeAccessIssue]
    rm.debug_enter_combat(prepared, "monster")

    assert not rm.potions()
    before = rm.rng_counters()["rewards"]
    rm.take_action({"action": "play_card", "hand_idx": 0, "target_index": 0})
    assert rm.phase() == "card_reward"
    assert len(rm.potions()) == 1
    assert len(rm.card_reward_option_ids()) == 3
    # 1 次金币、2 次药水内容、每张牌 3 次。强制掉落不多读第 13 次。
    assert rm.rng_counters()["rewards"] - before == 1 + 2 + 3 * 3


def test_boss_card_reward_wraps_when_rare_cards_run_out():
    rm = _run()
    before = rm.rng_counters()["rewards"]
    # 该版本铁甲的 25 张稀有牌耗尽后，第 26 张必须回绕。
    cards = rm.dump_card_reward(count=26, room_type="Boss")
    assert len({card["id"] for card in cards}) == len(cards) == 26
    assert rm.rng_counters()["rewards"] - before == 26 * 3


def test_shop_falls_back_to_circlets_after_regular_relics_run_out():
    rm = _run()
    # 从奖励侧耗尽常规三档，保留商店档，检测两条路径是否共用库存。
    rm.dump_relic_reward(count=200)
    relics = rm.dump_shop()["relics"]
    assert relics[:2] == [{"id": "Circlet", "price": 1}] * 2
    assert relics[2]["id"] not in (None, "Circlet")
