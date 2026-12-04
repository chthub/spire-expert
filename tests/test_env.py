"""模拟器封装的单元测试（关卡 G0：单元测试全过；同一种子重跑结果完全一致）。"""

import random

import pytest

from sim.env import CHARACTERS, CombatTeacher, SpireEnv, Teacher, action_key


def random_run(seed: int, character: str, max_steps: int = 20000):
    env = SpireEnv().reset(seed, character)
    rng = random.Random(seed)
    trace = []
    while not env.is_over and len(trace) < max_steps:
        acts = env.legal_actions()
        assert acts, f"未结束但没有合法动作: {env.summary()}"
        a = rng.choice(acts)
        env.step(a)
        trace.append((action_key(a), env.rm.current_hp, env.floor))
    return env, trace


@pytest.mark.parametrize("character", CHARACTERS)
def test_random_run_terminates(character):
    env, trace = random_run(11, character)
    assert env.is_over
    assert env.game_version == "v0.111.0"


@pytest.mark.parametrize("character", CHARACTERS)
def test_same_seed_is_deterministic(character):
    _, t1 = random_run(5, character)
    _, t2 = random_run(5, character)
    assert t1 == t2


def test_summary_act_is_one_based():
    env = SpireEnv().reset(0)
    assert env.summary()["act"] == 1


def _opening_node(view):
    return next(n for row in view["rows"] for n in row if n["row"] == 0 and n["type"] == "Ancient")


def _finish_opening(env):
    teacher = Teacher(seed=0, sims=20, boss_sims=20)
    for _ in range(100):
        if env.phase == "map_choice":
            return
        assert not env.in_combat and not env.is_over
        teacher.step(env)
    pytest.fail("先古阶段未结束")


def test_default_start_actually_enters_neow_and_visible_map_is_read_only():
    env = SpireEnv().reset(0)
    assert env.phase == "event" and env.rm.current_event_name() == "Neow"
    assert env.neow_start and env.summary()["neow_start"]
    assert all(a["action"] == "event_choice" for a in env.legal_actions())
    raw, rng = env.rm.full_map(), env.rm.rng_counters()
    shown = env.visible_map()
    assert _opening_node(shown)["visited"] and _opening_node(shown)["current"]
    assert env.rm.full_map() == raw and env.rm.rng_counters() == rng
    shown["rows"].clear()
    assert env.visible_map()["rows"]  # 展示副本不能污染引擎或后续观察。


def test_completed_neow_stays_visited_after_real_first_move_and_clone():
    env = SpireEnv().reset(0)
    _finish_opening(env)
    assert len(env.rm.relics()) >= 2  # 真实选择并领取先古给予的遗物，而非跳过。
    twin = env.clone()
    assert twin.visible_map() == env.visible_map()
    action = env.legal_actions()[0]
    env.step(action)
    assert env.in_combat
    assert _opening_node(env.visible_map())["visited"]
    assert not _opening_node(env.visible_map())["current"]
    assert _opening_node(twin.visible_map())["current"]
    twin.step(action)
    assert twin.visible_map() == env.visible_map()


def test_explicit_skipped_fixture_does_not_forge_opening_visit():
    env = SpireEnv().reset(0, neow_start=False)
    assert env.phase == "map_choice" and not env.neow_start
    env.step(env.legal_actions()[0])
    assert not _opening_node(env.visible_map())["visited"]
    env.reset(5)
    assert env.phase == "event" and _opening_node(env.visible_map())["visited"]
    env.reset(0, neow_start=False)
    assert not _opening_node(env.visible_map())["visited"]


def _flying_fixture():
    # 诊断夹具固定当前位置，只为快速检查真实 off-path 动作的次数消耗。
    env = SpireEnv().reset(0, neow_start=False)
    env.rm.force_add_relic("WINGED_BOOTS")
    env.rm.debug_place_on_map(act=1, col=0, row=1, visited=[(0, 1)], act_floor=1, total_floor=1)
    return env


def _off_path_action(env):
    node = next(n for n in env.rm.act_map() if (n["col"], n["row"]) == env.rm.map_coord())
    connected = {c for c, _ in node["children"]}
    return next(a for a in env.legal_actions() if a["action"] == "move" and a["col"] not in connected)


def test_flight_counter_tracks_only_real_off_path_moves_and_exhaustion():
    env = _flying_fixture()
    assert env.flight_charges_left == 3
    for remaining in (2, 1, 0):
        action = _off_path_action(env)
        twin = env.clone()
        env.step(action)
        assert env.flight_charges_left == remaining
        assert twin.flight_charges_left == remaining + 1
        env.rm.debug_place_on_map(act=1, col=0, row=1, visited=[(0, 1)], act_floor=1, total_floor=1)
    node = next(n for n in env.rm.act_map() if (n["col"], n["row"]) == (0, 1))
    assert {a["col"] for a in env.legal_actions()} == {c for c, _ in node["children"]}
    env.step(env.legal_actions()[0])  # 正常连线不再消耗。
    assert env.flight_charges_left == 0


def test_visible_map_boss_history_comes_from_actual_moves_not_row_numbers():
    env = SpireEnv().reset(0, ascension=10, neow_start=False)
    # 诊断夹具进入第三幕：真实执行进入第一 Boss 的地图动作，再模拟后续界面重建。
    env.rm.debug_place_on_map(act=3, col=3, row=0, visited=[], act_floor=0, total_floor=0)
    visible = env.rm.full_map()
    boss = visible["boss"]["col"], visible["boss"]["row"]
    second = visible["second_boss"]["col"], visible["second_boss"]["row"]
    parent = next(n for n in env.rm.act_map() if boss in [tuple(p) for p in n["children"]])
    env.rm.debug_place_on_map(act=3, col=parent["col"], row=parent["row"], visited=[],
                             act_floor=parent["row"], total_floor=parent["row"])
    env.step(next(a for a in env.legal_actions() if a["action"] == "move" and a["col"] == boss[0]))
    assert env.rm.map_coord() == boss
    env.rm.debug_place_on_map(act=3, col=second[0], row=second[1], visited=[],
                             act_floor=second[1], total_floor=second[1])
    assert env.visible_map()["boss"]["visited"]
    assert env.visible_map()["second_boss"]["current"]
    assert env.clone().visible_map()["boss"]["visited"]
    # 没有亲历第一 Boss 的独立夹具，不能仅因位于更高一层而补造历史。
    other = SpireEnv().reset(0, ascension=10, neow_start=False)
    other.rm.debug_place_on_map(act=3, col=second[0], row=second[1], visited=[],
                               act_floor=second[1], total_floor=second[1])
    assert not other.visible_map()["boss"]["visited"]


def test_teacher_native_step_also_records_flight_usage():
    env = _flying_fixture()
    action = _off_path_action(env)

    class OneStep:
        def step(self, rm):
            rm.take_action(action)
            return {"action": action}

    teacher = Teacher(seed=0, sims=20, boss_sims=20)
    teacher.agent = OneStep()
    teacher.step(env)
    assert env.flight_charges_left == 2


def test_route_plan_is_intent_not_an_action_and_is_cloned():
    env = SpireEnv().reset(0)
    before = env.rm.full_map(), env.rm.rng_counters(), env.phase
    env.set_route_plan([(3, 0), (0, 1), (0, 2)])
    assert (env.rm.full_map(), env.rm.rng_counters(), env.phase) == before
    assert env.clone().route_plan == env.route_plan
    with pytest.raises(ValueError):
        env.set_route_plan([(False, 1)])
    env.reset(5)
    assert not env.route_plan


def test_clone_is_independent_and_identical():
    env = SpireEnv().reset(3)
    rng = random.Random(0)
    while not env.in_combat:
        env.step(rng.choice(env.legal_actions()))
    twin = env.clone()
    h0 = twin.combat_state().ordered_hash()
    seq = []
    for _ in range(15):
        acts = env.legal_actions()
        if env.is_over or not acts:
            break
        a = rng.choice(acts)
        seq.append(a)
        env.step(a)
    # 分身没有被原局面带着走；按同样动作走会到达同样的状态
    assert seq
    assert twin.combat_state().ordered_hash() == h0
    for a in seq:
        twin.step(a)
    assert twin.summary() == env.summary()
    if env.in_combat:
        assert twin.combat_state().ordered_hash() == env.combat_state().ordered_hash()


def test_mcts_aligned_and_reproducible():
    env = SpireEnv().reset(3)
    rng = random.Random(0)
    while not env.in_combat:
        env.step(rng.choice(env.legal_actions()))
    r1 = env.mcts(sims=300, seed=1)
    r2 = env.mcts(sims=300, seed=1)
    assert [x["action"] for x in r1] == env.legal_actions()
    assert [(x["visits"], x["q"]) for x in r1] == [(x["visits"], x["q"]) for x in r2]
    assert sum(x["is_best"] for x in r1) == 1


def test_teacher_full_run_is_deterministic():
    def play():
        env = SpireEnv().reset(1001)
        t = Teacher(seed=1001, sims=100, boss_sims=200)
        n = 0
        while not env.is_over:
            assert t.step(env) is not None
            n += 1
        return n, env.summary()

    assert play() == play()


def test_combat_teacher_plays_a_combat():
    env = SpireEnv().reset(3)
    rng = random.Random(0)
    while not env.in_combat:
        env.step(rng.choice(env.legal_actions()))
    t = CombatTeacher(seed=3, sims=200, boss_sims=200)
    while env.in_combat and not env.is_over:
        rec = t.step(env)
        assert rec["is_combat"]
