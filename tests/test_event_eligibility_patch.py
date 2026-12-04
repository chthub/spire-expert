"""用真实的事件池筛选和事件动作验证 U32。"""

import pytest
import sts2_rs

VERSION = "v0.111.0"
ETERNAL_STRIKE = {"id": "STRIKE_IRONCLAD", "enchantment": "TEZCATARAS_EMBER"}
STRIKE = "STRIKE_IRONCLAD"
DEFEND = "DEFEND_IRONCLAD"
BANE = "ASCENDERS_BANE"


def pool_draws(event, deck, *, gold=149, floor=7):
    # 生成顺序仍由引擎决定，只保留被测事件与每幕共有的兜底事件。
    for seed in range(30):
        bare = sts2_rs.RunManager(seed=seed, game_version=VERSION, neow_start=False)
        rooms = [set(room["events_shuffled"]) for room in bare.generated_rooms()]
        acts = [i for i, room in enumerate(rooms, 1) if event in room]
        if acts:
            break
    else:
        pytest.fail(f"未在种子范围内生成事件 {event}")
    act = acts[0]
    removed = sorted(set.union(*rooms) - {event, "SelfHelpBook"})
    rm = sts2_rs.RunManager(
        seed=seed, game_version=VERSION, neow_start=False, mode="agent", excluded_events=removed,
    )
    assert rm.debug_set_master_deck(deck) == []
    rm.set_player(gold=gold)
    draws = []
    for _ in range(2):
        rm.debug_place_on_map(act=act, col=3, row=0, visited=[], act_floor=floor, total_floor=floor)
        rm.debug_set_room_type("event")
        draws.append(rm.materialize_event())
    return draws


def enter(event, deck, *, gold=149, mode="agent"):
    rm = sts2_rs.RunManager(seed=20, game_version=VERSION, mode=mode, neow_start=False)
    assert rm.debug_set_master_deck(deck) == []
    rm.set_player(gold=gold)
    rm.debug_enter_event(event)
    return rm


def choose(rm, option):
    index = next(i for i, info in enumerate(rm.event_option_infos()) if info["option_id"] == option)
    action = {"action": "event_choice", "idx": index}
    assert action in rm.available_actions()
    assert rm.take_action(action) == "advanced"


def test_luminous_choir_gold_and_removal_targets():
    event = "LuminousChoir"
    assert event not in pool_draws(event, [BANE], gold=148)
    assert event in pool_draws(event, [BANE], gold=149)
    rm = enter(event, [ETERNAL_STRIKE, BANE, DEFEND, "BASH", "ANGER"])
    choose(rm, "reach")
    assert rm.card_removal_options() == [("DefendIronclad", False), ("Bash", False), ("Anger", False)]
    for _ in range(2):
        rm.take_action(rm.available_actions()[0])
    assert rm.master_deck() == ["StrikeIronclad", "AscendersBane", "Anger", "SporeMind"]
    rm = enter(event, [BANE, DEFEND])
    choose(rm, "reach")
    assert rm.pending_deck_removals == 0
    assert rm.master_deck() == ["AscendersBane", "SporeMind"]


def test_morphic_grove_gold_and_original_transform_targets():
    event = "MorphicGrove"
    assert event not in pool_draws(event, [DEFEND, "BASH"], gold=99)
    assert event not in pool_draws(event, [BANE, ETERNAL_STRIKE, DEFEND], gold=100)
    assert event in pool_draws(event, [BANE, DEFEND, "BASH"], gold=100)
    rm = enter(event, [ETERNAL_STRIKE, BANE, DEFEND, "BASH", "LANTERN_KEY", "ANGER"])
    choose(rm, "group")
    assert rm.transform_select_deck_indices() == [2, 3, 5]
    rm.take_action(rm.available_actions()[0])
    assert rm.transform_select_deck_indices() == [2, 4]


@pytest.mark.parametrize("option", ["bird", "torus"])
def test_wood_carvings_transform_targets(option):
    event = "WoodCarvings"
    assert event not in pool_draws(event, [ETERNAL_STRIKE, "ANGER"])
    assert event in pool_draws(event, [ETERNAL_STRIKE, DEFEND, "ANGER"])
    rm = enter(event, [ETERNAL_STRIKE, "ANGER", DEFEND, STRIKE])
    choose(rm, option)
    assert rm.transform_select_deck_indices() == [2, 3]
    rm = enter(event, [ETERNAL_STRIKE, DEFEND, "ANGER"], mode="parity")
    choose(rm, option)
    assert rm.master_deck()[:2] == ["StrikeIronclad", "Anger"]


def test_wood_carvings_snake_checks_its_own_targets():
    event = "WoodCarvings"
    deck = [{"id": DEFEND, "enchantment": "PERFECT_FIT"}, "WHIRLWIND"]
    assert event in pool_draws(event, deck)
    rm = enter(event, deck)
    assert not rm.event_option_infos()[1]["enabled"]
    rm = enter(event, [*deck, "BASH", "ANGER", "LANTERN_KEY"])
    choose(rm, "snake")
    assert rm.enchant_select_deck_indices() == [2, 3]


def test_slippery_bridge_floor_removability_and_fallback_target():
    event = "SlipperyBridge"
    assert event not in pool_draws(event, [DEFEND], floor=6)
    assert event not in pool_draws(event, [ETERNAL_STRIKE, BANE], floor=7)
    assert event in pool_draws(event, [DEFEND], floor=7)
    rm = enter(event, [ETERNAL_STRIKE, BANE, DEFEND, "BASH"])
    choose(rm, "overcome")
    assert rm.master_deck() == ["StrikeIronclad", "AscendersBane", "DefendIronclad"]
    rm = enter(event, [ETERNAL_STRIKE, BANE, DEFEND, "BASH"])
    choose(rm, "hold_on")
    choose(rm, "overcome")
    assert rm.master_deck() == ["StrikeIronclad", "AscendersBane", "Bash"]
    rm = enter(event, [ETERNAL_STRIKE, BANE, DEFEND])
    choose(rm, "overcome")
    assert rm.master_deck() == ["StrikeIronclad", "AscendersBane"]


def test_spiraling_whirlpool_requires_enchantable_basic_strike_or_defend():
    event = "SpiralingWhirlpool"
    invalid = [ETERNAL_STRIKE, "BASH", "PERFECTED_STRIKE", BANE]
    assert event not in pool_draws(event, invalid)
    assert event in pool_draws(event, [*invalid, DEFEND])
    rm = enter(event, [*invalid, DEFEND, STRIKE])
    choose(rm, "observe")
    assert rm.enchant_select_deck_indices() == [4, 5]
    rm.take_action(rm.available_actions()[0])
    assert rm.master_deck_enchantments()[4] == ("SPIRAL", 1)


def test_field_of_man_sized_holes_accepts_x_cost_but_not_unplayable():
    event = "FieldOfManSizedHoles"
    invalid = [ETERNAL_STRIKE, BANE, "LANTERN_KEY", "DAZED"]
    assert event not in pool_draws(event, invalid)
    assert event in pool_draws(event, [*invalid, "WHIRLWIND"])
    rm = enter(event, [*invalid, "WHIRLWIND", DEFEND])
    choose(rm, "enter")
    assert rm.enchant_select_deck_indices() == [4, 5]
    rm.take_action(rm.available_actions()[0])
    assert rm.master_deck_enchantments()[4] == ("PERFECT_FIT", 1)
    rm = enter(event, [*invalid, "WHIRLWIND"], mode="parity")
    choose(rm, "enter")
    assert rm.master_deck_enchantments()[4] == ("PERFECT_FIT", 1)
