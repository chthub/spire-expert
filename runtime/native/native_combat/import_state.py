"""只读原生状态转换；未知牌序、敌人随机流在进入公开战斗对象前删除。"""

from __future__ import annotations

from release_config import path as release_path

import copy
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGED_HOME = HERE.parents[1] / "out/native-combat"
NATIVE_HOME = Path(
    os.environ.get(
        "NATIVE_COMBAT_HOME",
        str(
            PACKAGED_HOME
            if (PACKAGED_HOME / "rust/sts2_rs.so").exists()
            else release_path('IMPORT_STATE_LOCAL_NATIVE_COMBAT', 'local/native-combat')
        ),
    )
)
LOCAL_SOURCE = NATIVE_HOME / "render-source"
COMBAT_ROOT = Path(
    os.environ.get(
        "NATIVE_COMBAT_SOURCE",
        str(
            LOCAL_SOURCE
            if (LOCAL_SOURCE / "READY").exists()
            else release_path('IMPORT_STATE_LOCAL_COMBAT_27B', 'local/training-27b')
        ),
    )
)
sys.path.insert(0, str(COMBAT_ROOT))
sys.path.insert(0, str(HERE / "vendor"))
sys.path.insert(0, os.environ.get("NATIVE_COMBAT_ENGINE", str(NATIVE_HOME / "rust")))
import sts2_hint.errors as adapter_errors
import sts2_rs as engine

adapter_errors._LOG_DIR = NATIVE_HOME / "logs"
adapter_errors._LOG_FILE = adapter_errors._LOG_DIR / "adapter.log"
from harness.combat import Combat
from native_wire import wire


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def payload(raw, context, *, honest=True):
    data = copy.deepcopy(raw)
    if honest:
        data.pop("rng", None)
        for card in data.get("draw_pile") or []:
            card.pop("index", None)
        data["draw_pile"] = sorted(data.get("draw_pile") or [], key=encode)
        for index, card in enumerate(data["draw_pile"]):
            card["index"] = index
        for enemy in (data.get("enemies") or []) + (data.get("dead_enemies") or []):
            enemy.pop("ai", None)
    data.setdefault("context", {})["total_floor"] = context["floor"]
    data["act"] = context["act"]
    value, drops = wire(
        data, {"role": context["character"], "ascension": context["ascension"]}
    )
    if drops:
        raise ValueError("unrepresentable_native_state:" + encode(drops))
    return value


def manager(state, context):
    rm = engine.RunManager(
        seed=0,
        character=context["character"],
        ascension_level=context["ascension"],
        game_version="v0.111.0",
        player_choices=True,
    )
    rm.debug_enter_combat(
        state, "monster" if context["room_type"] == "event" else context["room_type"]
    )
    rm.set_record_combat_log(True)
    if hasattr(rm, "set_record_combat_triggers"):
        rm.set_record_combat_triggers(True)
    return rm


def row(context):
    return {
        **context,
        "rm": {
            "seed": 0,
            "ascension": context["ascension"],
            "game_version": "v0.111.0",
        },
    }


def imported(raw, context):
    cs = engine.state_from_dict(payload(raw, context)).belief_view(0)
    rm = manager(cs, context)
    return Combat(rm, row(context))
