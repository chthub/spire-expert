"""默认变化的牌池、熵的选牌顺序及诚实战斗执行回归。"""

import pytest
import sts2_rs

from datagen.knowledge.hidden_rules_transform import combat_transform, deck_transform
from datagen.knowledge.hidden_rules_v1 import canonical_id
from sim.env import GAME_VERSION, CombatTeacher, SpireEnv, Teacher
from sim.observation import ObservationBuilder

STATUS = {"BECKON", "BURN", "DAZED", "DEBRIS", "FRANTIC_ESCAPE", "INFECTION", "WITHER", "SLIMED", "SOOT", "TOXIC", "VOID", "WOUND"}
TOKEN_COMBAT = {"FUEL", "GIANT_ROCK", "LUMINESCE", "MINION_DIVE_BOMB", "MINION_SACRIFICE", "MINION_STRIKE", "SHIV", "SOUL", "SOVEREIGN_BLADE", "SWEEPING_GAZE"}


@pytest.mark.parametrize("original", ["WOUND", "DAZED"])
def test_deck_status_transform_uses_status_pool_including_noncombat_cards(original):
    results = set()
    for seed in range(53000, 53160):
        card = deck_transform(seed, original)
        assert card is not None
        results.add(canonical_id(card["id"]))
    assert results == {canonical_id(card) for card in STATUS - {original}}


def test_entropy_on_status_from_token_pool():
    results = {combat_transform(seed, "MIND_ROT")["id"] for seed in range(53000, 53160)}
    assert results == TOKEN_COMBAT


def setup_entropy(cards, layers, *, hidden=(), powers=()):
    deck = ["ENTROPY"] * layers + list(cards) + list(hidden) + list(powers)
    cs = sts2_rs.build_scenario_state(53000, "Ironclad", deck, 100, 100, [],
                                     "SHRINKER_BEETLE_WEAK", game_version=GAME_VERSION)
    raw = sts2_rs.state_to_dict(cs)
    all_cards = {c["stable_idx"]: c for pile in raw["deck"].values() for c in pile}
    hand_indices = list(range(1, layers + 1)) + list(range(len(deck) - len(powers) + 1, len(deck) + 1))
    raw["deck"]["hand"] = [all_cards[i] for i in hand_indices]
    if powers:
        raw["player"]["energy"] = 10
    raw["deck"]["draw_pile"] = [all_cards[i] for i in range(layers + 1, layers + len(cards) + len(hidden) + 1)]
    cs = sts2_rs.state_from_dict(raw)
    for _ in hand_indices:
        cs.apply(next(a for a in cs.legal_actions() if a["action"] == "play"))
    return cs


def wire(cs):
    return sts2_rs.state_to_dict(cs)


@pytest.mark.parametrize("n,layers", [(0, 1), (1, 1), (1, 2), (2, 2)])
def test_entropy_resolves_forced_hand_without_prompt(n, layers):
    cs = setup_entropy(["WOUND"] * n, layers)
    before = wire(cs)["rng_counters"]
    cs.apply({"action": "end_turn"})
    after = wire(cs)
    assert cs.pending_choice() is None and "pending_choice" not in after
    assert after["rng_counters"]["combat_card_selection"] == before["combat_card_selection"] + n
    assert after["rng_counters"]["combat_card_generation"] == before["combat_card_generation"]
    ids = [c["id"] for c in after["deck"]["hand"]]
    assert len(ids) == n and set(ids) <= STATUS - {"WOUND", "FRANTIC_ESCAPE", "SOOT"}


def test_entropy_exact_pick_count_and_rng_follows_click_order():
    cs = setup_entropy(["WOUND", "ASCENDERS_BANE", "WOUND", "BASH"], 2)
    rng = wire(cs)["rng_counters"]["combat_card_selection"]
    assert cs.apply_step({"action": "end_turn"}) == "pending_choice"
    choice = cs.pending_choice()
    assert choice == wire(cs)["pending_choice"]
    assert (choice["kind"], choice["min_select"], choice["max_select"], choice["can_skip"]) == (
        "entropy_transform", 2, 2, False,
    )
    hand = [c["id"] for c in wire(cs)["deck"]["hand"]]
    assert hand == ["WOUND", "ASCENDERS_BANE", "WOUND", "BASH"]
    assert [c["index"] for c in choice["cards"]] == list(range(4))
    assert {a["index"] for a in cs.legal_actions()} == set(range(4))
    assert wire(cs)["rng_counters"]["combat_card_selection"] == rng
    reverse = cs.clone()
    for branch, a, b in ((cs, 0, 2), (reverse, 2, 0)):
        branch.apply({"action": "choose", "index": a})
        partial = wire(branch)
        assert partial["pending_choice"]["picked"] == [a]
        assert {act["index"] for act in branch.legal_actions()} == set(range(4)) - {a}
        assert [c["id"] for c in partial["deck"]["hand"]] == hand
        assert partial["rng_counters"]["combat_card_selection"] == rng
        branch.apply({"action": "choose", "index": b})
        assert branch.pending_choice() is None
        assert wire(branch)["rng_counters"]["combat_card_selection"] == rng + 2
    forward, backward = ([c["id"] for c in wire(x)["deck"]["hand"]] for x in (cs, reverse))
    assert forward[0] != forward[2] and forward[0] == backward[2] and forward[2] == backward[0]
    assert forward[1::2] == backward[1::2] == hand[1::2]
    assert any(a["action"] == "end_turn" for a in cs.legal_actions())


def test_entropy_rejects_incomplete_repeated_and_out_of_range_submissions():
    cs = setup_entropy(["WOUND", "DAZED", "BASH"], 2)
    cs.apply({"action": "end_turn"})
    env = SpireEnv().reset(53000, neow_start=False)
    env.rm.debug_enter_combat(cs, "monster")
    for selection in ([], [0], [0, 0], [0, 9]):
        env.step({"action": "combat_resolve_choice_selection", "selection": selection})
        assert env.combat_state().pending_choice() == cs.pending_choice()
    env.step({"action": "combat_resolve_choice", "option": 2})
    pending = env.combat_state().pending_choice()
    assert pending["picked"] == [2]
    for action in (None, 2, 9):
        env.step({"action": "combat_resolve_choice", "option": action})
        assert env.combat_state().pending_choice() == pending
    env.step({"action": "combat_resolve_choice_selection", "selection": [2, 0]})
    assert env.combat_state().pending_choice() is None


def test_entropy_waits_for_side_start_and_delays_later_player_start_power():
    cs = setup_entropy(["WOUND", "DAZED", "BASH"], 1, powers=["DEMON_FORM", "INFERNO"])
    cs.apply({"action": "end_turn"})
    pending = wire(cs)
    assert pending["pending_choice"]["kind"] == "entropy_transform"
    strength = next(p for p in pending["player"]["powers"] if p["name"] == "STRENGTH")
    cs.apply({"action": "choose", "index": 0})
    settled = wire(cs)
    assert settled["player"]["hp"] < pending["player"]["hp"]
    assert strength in settled["player"]["powers"]


def test_entropy_beliefdraw_observation_and_search_ignore_hidden_world():
    cs = setup_entropy(["WOUND", "BASH", "DAZED", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD"], 1,
                       hidden=["INFLAME", "UPPERCUT", "FEED", "POMMEL_STRIKE"])
    cs.apply({"action": "end_turn"})
    worlds = [cs.sample_world(seed) for seed in range(1, 5)]
    renderer = ObservationBuilder()
    public = renderer.observe_combat(cs)
    assert "熵：变化手牌" == public["待选择"]["用途"]
    assert len(public["待选择"]["选项"]) == 5
    assert len({tuple(c["id"] for c in wire(x)["deck"]["draw_pile"]) for x in worlds}) > 1
    results = set()
    for world in worlds:
        branch = world.clone()
        branch.apply({"action": "choose", "index": 0})
        results.add(wire(branch)["deck"]["hand"][0]["id"])
    assert len(results) > 1
    assert all(renderer.observe_combat(x) == public for x in worlds)

    def search(state):
        env = SpireEnv().reset(53000, neow_start=False)
        env.rm.debug_enter_combat(state, "monster")
        return env.mcts(sims=96, seed=7)

    actions = search(cs)
    assert len(actions) == 5 and sum(a["visits"] > 0 for a in actions) >= 2
    assert all(search(x) == actions for x in worlds)


@pytest.mark.parametrize("seed,agent_class", [(1, CombatTeacher), (2, CombatTeacher), (3, Teacher)])
def test_teacher_expands_entropy_choice_and_finishes_combat(monkeypatch, seed, agent_class):
    monkeypatch.setenv("STS2_RUNAI_HONEST", "belief")
    cs = setup_entropy(["WOUND", "BASH", "DAZED", "UPPERCUT", "POMMEL_STRIKE"], 1,
                       hidden=["FEED", "BASH", "UPPERCUT", "POMMEL_STRIKE"])
    cs.apply({"action": "end_turn"})
    env = SpireEnv().reset(seed, mode="agent", neow_start=False)
    env.rm.debug_enter_combat(cs, "elite")
    agent = agent_class(seed=seed, sims=96, boss_sims=96)
    expanded = 0
    for _ in range(150):
        if not env.in_combat or env.is_over:
            break
        choice = env.combat_state().pending_choice()
        legal = env.legal_actions()
        record = agent.step(env)
        assert record and record["action"] in legal
        if choice and choice["kind"] == "entropy_transform":
            searched = record["combat_search"]["actions"]
            assert sum(a["visits"] > 0 for a in searched) >= 2
            expanded += 1
    assert not env.in_combat and expanded


def test_run_continues_from_entropy_choice_to_terminal(monkeypatch):
    monkeypatch.setenv("STS2_RUNAI_HONEST", "belief")
    env = SpireEnv().reset(20, mode="agent", neow_start=False)
    assert env.rm.debug_set_master_deck([*env.rm.master_deck(), "ENTROPY"]) == []
    teacher = Teacher(seed=0, sims=32, boss_sims=64)
    played = False
    seen = 0
    for _ in range(1500):
        if env.is_over:
            break
        if env.in_combat:
            cs = env.combat_state()
            choice = cs.pending_choice()
            seen += bool(choice and choice["kind"] == "entropy_transform")
            if not played:
                hand = wire(cs)["deck"]["hand"]
                play_entropy = next((a for a in env.legal_actions()
                                     if a["action"] == "play_card" and hand[a["hand_idx"]]["id"] == "ENTROPY"), None)
                if play_entropy is not None:
                    env.step(play_entropy)
                    played = True
                    continue
        assert teacher.step(env) is not None
    assert seen and env.is_over and env.floor > 1
