"""存档到公开地图的严格白名单投影。"""

from sim.native_checkpoint import with_public_second_boss


def test_only_current_public_second_boss_is_added():
    row = {"map": {"act": 2, "nodes": [[14, 3, "Boss", []], [15, 3, "Boss", []]]}}
    checkpoint = {
        "run_save": {
            "current_act_index": 2,
            "rng": {"secret": 99},
            "acts": [
                {},
                {},
                {
                    "rooms": {
                        "second_boss_id": "ENCOUNTER.ETERNAL_HOURGLASS",
                        "secret": "hidden",
                    }
                },
            ],
        }
    }
    result = with_public_second_boss(row, checkpoint)
    assert result == {"map": {**row["map"], "second_boss": "ETERNAL_HOURGLASS"}}
    assert "second_boss" not in row["map"]


def test_no_future_act_or_non_public_boss_projection():
    row = {"map": {"act": 1, "nodes": [[15, 3, "Boss", []]]}}
    checkpoint = {"run_save": {"current_act_index": 2}}
    assert with_public_second_boss(row, checkpoint) is row
    assert with_public_second_boss(row, None) is row
