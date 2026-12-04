"""真实 Boss 结算跨幕后，先古入场应进入玩家可见的访问记录。

仅初始 Boss 战使用诊断夹具：把首战敌人设为 1 HP 并放到第一幕 Boss 房。
之后击杀、奖励、先古遗物选择和第二幕移动全部执行真实合法动作；不 debug 跳幕。
"""

import pytest
import sts2_rs

from sim.env import SpireEnv, Teacher


def _boss_reward_fixture() -> SpireEnv:
    env = SpireEnv().reset(0, neow_start=False)
    env.step(env.legal_actions()[0])
    combat = env.combat_state()
    assert combat is not None
    # 上游绑定可调用这两个导出，但尚未补入类型声明。
    raw = sts2_rs.state_to_dict(combat)  # pyright: ignore[reportAttributeAccessIssue]
    raw["encounter"][0]["hp"] = 1
    combat = sts2_rs.state_from_dict(raw)  # pyright: ignore[reportAttributeAccessIssue]

    rm = env.rm
    assert rm is not None
    boss = rm.full_map()["boss"]
    position = (boss["col"], boss["row"])
    rm.debug_place_on_map(
        act=1, col=position[0], row=position[1], visited=[position],
        act_floor=position[1], total_floor=position[1],
    )
    rm.debug_enter_combat(combat, "boss")
    attack = next(
        action for action in env.legal_actions()
        if action["action"] == "play_card" and action.get("target_index") is not None
    )
    env.step(attack)
    assert rm.act_index == 1 and env.phase == "card_reward"
    assert rm.current_room()["room_type"] == "boss"
    return env


def _assert_ancient_is_current(env: SpireEnv) -> tuple[int, int]:
    view = env.visible_map()
    assert view is not None
    entries = [
        node for row in view["rows"] for node in row if node["type"] == "Ancient"
    ]
    assert len(entries) == 1
    ancient = entries[0]
    assert ancient["visited"] is True, "真实跨幕结算已进入先古，但访问记录缺失"
    assert ancient["current"] is True
    assert view["current_coord"] == {"col": ancient["col"], "row": ancient["row"]}
    assert sum(node["current"] for row in view["rows"] for node in row) == 1
    return ancient["col"], ancient["row"]


@pytest.mark.parametrize("native_teacher", [False, True], ids=["env-step", "native-teacher-step"])
def test_real_boss_transition_preserves_ancient_visit_on_first_move(native_teacher: bool):
    env = _boss_reward_fixture()
    rm = env.rm
    assert rm is not None
    teacher = Teacher(seed=0, sims=1, boss_sims=1) if native_teacher else None
    phases = set()
    crossed = False

    for _ in range(64):
        phases.add(env.phase)
        if rm.act_index == 2 and env.phase == "map_choice":
            break
        assert not env.is_over and not env.in_combat
        if teacher is None:
            env.step(env.legal_actions()[0])
        else:
            assert teacher.step(env) is not None
        if rm.act_index == 2:
            crossed = True
            # 连遗物打开的后续奖励期间，也应保留已经发生的先古入场。
            _assert_ancient_is_current(env)
    else:
        pytest.fail("真实 Boss 奖励／先古遗物结算未返回第二幕地图")

    assert crossed and rm.act_index == 2
    assert {"card_reward", "boss_relic"} <= phases
    ancient_position = _assert_ancient_is_current(env)
    view = env.visible_map()
    assert view is not None
    normal_columns = {
        node["col"] for row in view["rows"] for node in row
        if node["row"] == ancient_position[1] + 1 and node["type"] == "Monster"
    }
    action = next(
        action for action in env.legal_actions()
        if action["action"] == "move" and action["col"] in normal_columns
    )
    env.step(action)
    assert env.in_combat and rm.act_index == 2
    position = rm.map_coord()
    assert position is not None
    view = env.visible_map()
    assert view is not None
    nodes = {(node["col"], node["row"]): node for row in view["rows"] for node in row}
    assert nodes[ancient_position]["visited"] is True
    assert nodes[ancient_position]["current"] is False
    assert nodes[tuple(position)]["visited"] is True
    assert nodes[tuple(position)]["current"] is True
    assert sum(node["current"] for node in nodes.values()) == 1
