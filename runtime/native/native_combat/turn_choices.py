"""从宿主已经停住的回合开始能力选牌恢复续接，不重跑本体已结算的回合准备。"""

from __future__ import annotations

from native_wire import choice_indices
from sts2_hint.adapter import registry_card_id

POWER_CHOICES = {
    "ENTROPY_POWER": ("ENTROPY", "entropy_transform", "TO_TRANSFORM"),
}


def install(state, raw):
    choice = raw.get("native_choice") or {}
    source = choice.get("source_model")
    if not isinstance(source, str):
        return False
    entry = POWER_CHOICES.get(source)
    if entry is None:
        return False
    power, kind, prompt = entry
    if choice.get("source") != "FromHand":
        raise ValueError("回合开始能力选牌来源不符:" + str(source))
    if source == "ENTROPY_POWER" and choice.get("prompt_key") != prompt:
        raise ValueError("熵选牌提示不符")
    positions = choice_indices(
        choice["cards"], raw["hand"], range(len(choice["cards"]))
    )
    options = [
        {
            "id": registry_card_id(card["id"], "$.native_choice.cards"),
            "upgraded": bool(card.get("upgraded")),
            "pile": "hand",
            "index": positions[i],
        }
        for i, card in enumerate(choice["cards"])
    ]
    state.open_injected_choice(
        kind,
        options,
        choice["min_select"],
        min(len(options), choice["max_select"]),
        can_skip=bool(choice["cancelable"]),
    )
    if not state.arm_turn_start_resume_after_power(power):
        raise ValueError("回合开始能力续接标记失败:" + power)
    return True
