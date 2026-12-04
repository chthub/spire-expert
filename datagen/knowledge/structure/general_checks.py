"""v0.111.0 通用规则的原生 CPU 夹具；只构造场景并执行有限合法动作。

快照只保留公开当前值与牌堆计数；抽牌堆不保存牌序，随机数状态不读取。
end_turn 原子地跨过敌方行动与下回合开始，格挡中间阶段只作伤害对照。
本模块不调用模型、不恢复状态、不写产物；audit 每次重新执行。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from datagen.knowledge.lean_checks import VERSION, _action, _scenario, _wire

Record = dict[str, Any]
PILES = ("hand", "draw_pile", "discard_pile", "exhaust_pile")
END: Record = {"op": "end_turn"}
DRINK: Record = {"op": "drink", "slot": 0}


def _play(card: str, *, target: int | None = None) -> Record:
    return {
        "op": "play",
        "card": card,
        **({"target": target} if target is not None else {}),
    }


def _config(deck: list[str], *, seed: int = 20, **kwargs: Any) -> Record:
    return {
        "game_version": VERSION,
        "seed": seed,
        "character": "Ironclad",
        "deck": deck,
        "relics": [],
        "monsters": ["NIBBIT"],
        **kwargs,
    }


def _snapshot(state: Any) -> Record:
    """丢弃 wire 的隐藏字段；不访问抽牌堆的任何位置或 RNG 字段。"""
    wire = _wire(state)
    deck, player = wire["deck"], wire["player"]
    # stable_idx 仅用于跟踪已经公开的手牌、弃牌和消耗牌；不记抽牌堆实体。
    cards = {
        pile: sorted(
            (
                {key: card[key] for key in ("id", "stable_idx", "upgraded")}
                for card in deck[pile]
            ),
            key=lambda card: card["stable_idx"],
        )
        for pile in ("hand", "discard_pile", "exhaust_pile")
    }
    return {
        "game_version": wire["game_version"],
        "turn": wire["turn"],
        "phase": wire["phase"],
        "counts": {pile: len(deck[pile]) for pile in PILES},
        "cards": cards,
        "energy": player["energy"],
        "block": player["block"],
        "hp": player["hp"],
        "potion_slots": player["potion_slots"],
        "potions": list(player["potions"]),
        "powers": sorted(player["powers"], key=lambda power: power["name"]),
        "enemy_intents": wire["encounter"][0]["intents"],
    }


def _run(config: Record, steps: list[Record]) -> tuple[list[Record], list[Record]]:
    if type(config.get("seed")) is not int or config["seed"] < 20:
        raise ValueError("通用规则夹具种子必须至少为20")
    if config.get("game_version") != VERSION:
        raise ValueError("通用规则夹具必须显式使用v0.111.0")
    if len(steps) > 8:
        raise ValueError("通用规则夹具最多执行8个动作")
    state = _scenario(config)
    snapshots = [_snapshot(state)]
    trace = []
    for step in steps:
        action = _action(state, step)
        state.apply(action)
        snapshots.append(_snapshot(state))
        trace.append({**step, "legal_action": action, "after": snapshots[-1]})
    return snapshots, trace


def _ids(snapshot: Record, pile: str, card: str | None = None) -> set[int]:
    return {
        item["stable_idx"]
        for item in snapshot["cards"][pile]
        if card is None or item["id"] == card
    }


def _count(snapshot: Record, pile: str, card: str) -> int:
    return len(_ids(snapshot, pile, card))


def _draw_result(s: list[Record], before: int) -> Record:
    a, b = s[before], s[-1]
    return {
        "hand_before": a["counts"]["hand"],
        "hand_after": b["counts"]["hand"],
        "actually_drawn": len(_ids(b, "hand") - _ids(a, "hand")),
        "draw_before": a["counts"]["draw_pile"],
        "draw_after": b["counts"]["draw_pile"],
        "discard_added": b["counts"]["discard_pile"] - a["counts"]["discard_pile"],
        "energy_spent": a["energy"] - b["energy"],
    }


def _generated_result(s: list[Record], before: int) -> Record:
    a, b = s[before], s[-1]
    added = {
        pile: _count(b, pile, "SHIV") - _count(a, pile, "SHIV")
        for pile in ("hand", "discard_pile", "exhaust_pile")
    }
    return {
        "hand_before": a["counts"]["hand"],
        "hand_after": b["counts"]["hand"],
        "generated_hand": added["hand"],
        "generated_discard": added["discard_pile"],
        "generated_exhaust": added["exhaust_pile"],
        "generated_total": sum(added.values()),
        "draw_unchanged": a["counts"]["draw_pile"] == b["counts"]["draw_pile"],
    }


def _full_turn(s: list[Record]) -> Record:
    return {
        "hand_counts": [x["counts"]["hand"] for x in s],
        "draw_counts": [x["counts"]["draw_pile"] for x in s],
        "discard_counts": [x["counts"]["discard_pile"] for x in s],
        "first_hand_still_held": _ids(s[0], "hand") <= _ids(s[-1], "hand"),
        "full_hand_unchanged": _ids(s[-2], "hand") == _ids(s[-1], "hand"),
        "energy": [x["energy"] for x in s],
    }


def audit() -> Record:
    """返回逐场景真观测；主题覆盖仅指这些具体夹具，不扩展到全部特例。"""
    cases: list[Record] = []

    def save(
        ident: str,
        topics: list[str],
        config: Record,
        steps: list[Record],
        measure: Callable[[list[Record]], Record],
        expected: Record,
        *,
        scope: str = "只验证本场景列出的字段；无其他遗物或能力修正。",
    ) -> None:
        snapshots, trace = _run(config, steps)
        observed = measure(snapshots)
        cases.append(
            {
                "id": ident,
                "topic_ids": topics,
                "game_version": VERSION,
                "seed": config["seed"],
                "setup": {"scenario": config, "initial": snapshots[0], "scope": scope},
                "steps": trace,
                "observed": observed,
                "expected": expected,
                "status": "passed" if observed == expected else "failed",
            }
        )

    skim = _play("SKIM")
    for hand, prefix, draw_before, draw_after, drawn in (
        (9, [skim, skim], 9, 7, 2),
        (10, [skim, skim, DRINK], 8, 7, 1),
    ):
        save(
            f"skim_from_{hand}",
            ["hand_limit", "full_draw"],
            _config(["SKIM"] * 20, character="Defect", potions=["SWIFT_POTION"]),
            [*prefix, skim],
            lambda s: _draw_result(s, -2),
            {
                "hand_before": hand,
                "hand_after": 10,
                "actually_drawn": drawn,
                "draw_before": draw_before,
                "draw_after": draw_after,
                "discard_added": 1,
                "energy_spent": 1,
            },
            scope="SKIM未升级、只抽3张；先将打出的牌移出手牌。抽牌堆充足，未抽部分仍在抽牌堆；弃牌只增加打出的SKIM。",
        )

    for size, remaining in ((12, 0), (20, 8)):
        save(
            f"full_swift_draw_{remaining}",
            ["hand_limit", "full_draw", "reshuffle"],
            _config(["SKIM"] * size, character="Defect", potions=["SWIFT_POTION"] * 2),
            [skim, skim, DRINK, DRINK],
            lambda s: {
                **_draw_result(s, -2),
                "public_piles_unchanged": s[-2]["cards"] == s[-1]["cards"],
                "discard_before": s[-2]["counts"]["discard_pile"],
                "potion_counts": [len(x["potions"]) for x in s[-2:]],
            },
            {
                "hand_before": 10,
                "hand_after": 10,
                "actually_drawn": 0,
                "draw_before": remaining,
                "draw_after": remaining,
                "discard_added": 0,
                "energy_spent": 0,
                "public_piles_unchanged": True,
                "discard_before": 2,
                "potion_counts": [1, 0],
            },
            scope="饮用满手抽牌药水仍消耗药水；空抽牌堆时弃牌原样保留，未发生弃牌堆移入抽牌堆。不读取随机数游标。",
        )

    for hand in (9, 10):
        prefix = [DRINK, DRINK] + ([_play("DEFEND_SILENT")] if hand == 9 else [])
        save(
            f"cunning_from_{hand}",
            ["hand_limit", "full_generate"],
            _config(
                ["DEFEND_SILENT"] * 20,
                character="Silent",
                potions=["SWIFT_POTION", "SWIFT_POTION", "CUNNING_POTION"],
            ),
            [*prefix, DRINK],
            lambda s: _generated_result(s, -2),
            {
                "hand_before": hand,
                "hand_after": 10,
                "generated_hand": 10 - hand,
                "generated_discard": hand - 7,
                "generated_exhaust": 0,
                "generated_total": 3,
                "draw_unchanged": True,
            },
        )
    blade = _play("BLADE_DANCE")
    for hand, prefix in (
        (10, [DRINK, DRINK]),
        (9, [DRINK, blade, _play("SHIV", target=0)]),
    ):
        save(
            f"blade_dance_from_{hand}",
            ["hand_limit", "full_generate", "exhaust"],
            _config(
                ["BLADE_DANCE"] * 20, character="Silent", potions=["SWIFT_POTION"] * 2
            ),
            [*prefix, blade],
            lambda s: {
                **_generated_result(s, -2),
                "blade_exhaust_added": _count(s[-1], "exhaust_pile", "BLADE_DANCE")
                - _count(s[-2], "exhaust_pile", "BLADE_DANCE"),
            },
            {
                "hand_before": hand,
                "hand_after": 10,
                "generated_hand": 11 - hand,
                "generated_discard": hand - 8,
                "generated_exhaust": 0,
                "generated_total": 3,
                "draw_unchanged": True,
                "blade_exhaust_added": 1,
            },
            scope="BLADE_DANCE打出先腾1格，再生成3张SHIV，且自身进入消耗堆；生成牌按最终牌堆差额统计。",
        )

    retention_setups: list[tuple[str, list[str], Record]] = [
        ("pyramid_full_turn", ["DEFEND_IRONCLAD"] * 20, {"relics": ["RUNIC_PYRAMID"]}),
        ("retain_full_turn", ["REAP"] * 20, {"character": "Necrobinder"}),
    ]
    for ident, deck, kwargs in retention_setups:
        save(
            ident,
            ["hand_limit", "full_draw", "turn_draw", "retain"],
            _config(deck, **kwargs),
            [END, END],
            _full_turn,
            {
                "hand_counts": [5, 10, 10],
                "draw_counts": [15, 10, 10],
                "discard_counts": [0, 0, 0],
                "first_hand_still_held": True,
                "full_hand_unchanged": True,
                "energy": [3, 3, 3],
            },
            scope="原生遗物留手或REAP自带保留；回合开始已有10张时常规抽牌量为0。用实体编号排除弃掉后重抽。",
        )

    save(
        "ordinary_turn",
        ["turn_draw", "turn_energy", "turn_end_hand", "block_clear"],
        _config(["DEFEND_IRONCLAD"] * 20),
        [_play("DEFEND_IRONCLAD"), END],
        lambda s: {
            "hand_counts": [x["counts"]["hand"] for x in s],
            "energy": [x["energy"] for x in s],
            "blocks": [x["block"] for x in s],
            "enemy_announced_damage": s[1]["enemy_intents"][0]["amount"],
            "hp_lost_across_end_turn": s[1]["hp"] - s[2]["hp"],
            "old_hand_in_discard": _ids(s[1], "hand") <= _ids(s[2], "discard_pile"),
            "new_hand_is_new_draw": not bool(_ids(s[1], "hand") & _ids(s[2], "hand")),
            "draw_counts": [x["counts"]["draw_pile"] for x in s],
            "discard_final": s[2]["counts"]["discard_pile"],
        },
        {
            "hand_counts": [5, 4, 5],
            "energy": [3, 2, 3],
            "blocks": [0, 5, 0],
            "enemy_announced_damage": 12,
            "hp_lost_across_end_turn": 7,
            "old_hand_in_discard": True,
            "new_hand_is_new_draw": True,
            "draw_counts": [15, 15, 10],
            "discard_final": 5,
        },
        scope="end_turn一步跨过敌方与下次玩家回合，不能直接采样普通回合的中间阶段。12伤害实际扣7生命支持5格挡抵御敌方，下一玩家回合格挡为0；不据此定位更细清除时点。",
    )
    save(
        "surplus_energy_reset",
        ["turn_energy", "turn_draw", "turn_end_hand"],
        _config(["DEFEND_IRONCLAD"] * 20, potions=["ENERGY_POTION"]),
        [DRINK, END],
        lambda s: {
            "energy": [x["energy"] for x in s],
            "hand_counts": [x["counts"]["hand"] for x in s],
        },
        {"energy": [3, 5, 3], "hand_counts": [5, 5, 5]},
    )

    save(
        "reshuffle_excludes_exhaust",
        ["reshuffle", "exhaust"],
        _config(
            ["BOOT_SEQUENCE", "SKIM"] + ["DEFEND_DEFECT"] * 3,
            character="Defect",
            potions=["SWIFT_POTION"],
        ),
        [_play("BOOT_SEQUENCE"), _play("DEFEND_DEFECT"), skim, DRINK],
        lambda s: {
            "before_skim": s[2]["counts"],
            "after_skim": s[3]["counts"],
            "final": s[4]["counts"],
            "discarded_defend_redrawn": _ids(s[2], "discard_pile", "DEFEND_DEFECT")
            <= _ids(s[3], "hand"),
            "discarded_skim_redrawn": _ids(s[3], "discard_pile", "SKIM")
            <= _ids(s[4], "hand"),
            "boot_stays_exhausted": _ids(s[1], "exhaust_pile", "BOOT_SEQUENCE")
            == _ids(s[4], "exhaust_pile", "BOOT_SEQUENCE"),
        },
        {
            "before_skim": {
                "hand": 3,
                "draw_pile": 0,
                "discard_pile": 1,
                "exhaust_pile": 1,
            },
            "after_skim": {
                "hand": 3,
                "draw_pile": 0,
                "discard_pile": 1,
                "exhaust_pile": 1,
            },
            "final": {"hand": 4, "draw_pile": 0, "discard_pile": 0, "exhaust_pile": 1},
            "discarded_defend_redrawn": True,
            "discarded_skim_redrawn": True,
            "boot_stays_exhausted": True,
        },
        scope="两次空抽牌堆请求各重抽此前弃牌，且牌源不足会停止；正在结算的SKIM未提前洗回，BOOT_SEQUENCE始终留在消耗堆。",
    )
    save(
        "only_exhaust_remains",
        ["reshuffle", "exhaust"],
        _config(["BOOT_SEQUENCE"], character="Defect", potions=["SWIFT_POTION"]),
        [_play("BOOT_SEQUENCE"), DRINK],
        lambda s: {"before": s[1]["counts"], "after": s[2]["counts"]},
        {
            key: {"hand": 0, "draw_pile": 0, "discard_pile": 0, "exhaust_pile": 1}
            for key in ("before", "after")
        },
    )

    save(
        "ethereal_unplayed",
        ["ethereal", "exhaust", "turn_end_hand"],
        _config(["APPARITION"]),
        [END],
        lambda s: {
            "initial_hand": s[0]["counts"]["hand"],
            "final": s[1]["counts"],
            "same_card_exhausted": _ids(s[0], "hand") == _ids(s[1], "exhaust_pile"),
        },
        {
            "initial_hand": 1,
            "final": {"hand": 0, "draw_pile": 0, "discard_pile": 0, "exhaust_pile": 1},
            "same_card_exhausted": True,
        },
    )
    save(
        "ethereal_played",
        ["ethereal", "exhaust"],
        _config(["APPARITION"]),
        [_play("APPARITION")],
        lambda s: {
            "final": s[1]["counts"],
            "same_card_exhausted": _ids(s[0], "hand") == _ids(s[1], "exhaust_pile"),
        },
        {
            "final": {"hand": 0, "draw_pile": 0, "discard_pile": 0, "exhaust_pile": 1},
            "same_card_exhausted": True,
        },
        scope="APPARITION同时具虚无与消耗；打出立即进入消耗堆来自消耗关键词，不能据此推论所有虚无牌打出都消耗。",
    )
    save(
        "ethereal_without_exhaust_played",
        ["ethereal", "exhaust"],
        _config(["PARSE"], character="Necrobinder"),
        [_play("PARSE")],
        lambda s: {
            "final": s[1]["counts"],
            "same_card_discarded": _ids(s[0], "hand") == _ids(s[1], "discard_pile"),
        },
        {
            "final": {"hand": 0, "draw_pile": 0, "discard_pile": 1, "exhaust_pile": 0},
            "same_card_discarded": True,
        },
        scope="PARSE只有虚无、没有消耗关键词；打出后进入弃牌堆。牌源为空，抽牌效果未抽到牌。",
    )
    for kind, steps in (("unplayed", [END]), ("played", [_play("BOOT_SEQUENCE"), END])):
        save(
            f"innate_exhaust_{kind}",
            ["innate", "exhaust", "turn_end_hand"],
            _config(["BOOT_SEQUENCE"] + ["DEFEND_DEFECT"] * 15, character="Defect"),
            steps,
            lambda s: {
                "first_hand_count": s[0]["counts"]["hand"],
                "boot_first_hand": _count(s[0], "hand", "BOOT_SEQUENCE"),
                "boot_next_hand": _count(s[-1], "hand", "BOOT_SEQUENCE"),
                "boot_discard": _count(s[-1], "discard_pile", "BOOT_SEQUENCE"),
                "boot_exhaust": _count(s[-1], "exhaust_pile", "BOOT_SEQUENCE"),
                "draw_remaining": s[-1]["counts"]["draw_pile"],
            },
            {
                "first_hand_count": 5,
                "boot_first_hand": 1,
                "boot_next_hand": 0,
                "boot_discard": int(kind == "unplayed"),
                "boot_exhaust": int(kind == "played"),
                "draw_remaining": 6,
            },
            scope="复用terms的BOOT_SEQUENCE夹具；固有保证开局在手，后续回合不从弃牌堆召回。消耗牌未打出时正常弃掉，打出才消耗。",
        )

    save(
        "expertise_retain_expires",
        ["retain", "turn_end_hand"],
        _config(
            ["EXPERTISE"] * 5 + ["DEFEND_SILENT"] * 20, character="Silent", seed=21
        ),
        [_play("EXPERTISE"), END, END],
        lambda s: {
            "drawn": len(_ids(s[1], "hand") - _ids(s[0], "hand")),
            "drawn_retained_first_end": len(
                (_ids(s[1], "hand") - _ids(s[0], "hand")) & _ids(s[2], "hand")
            ),
            "drawn_discarded_second_end": len(
                (_ids(s[1], "hand") - _ids(s[0], "hand")) & _ids(s[3], "discard_pile")
            ),
            "drawn_not_reheld_second_end": not bool(
                (_ids(s[1], "hand") - _ids(s[0], "hand")) & _ids(s[3], "hand")
            ),
            "draw_remaining": s[3]["counts"]["draw_pile"],
        },
        {
            "drawn": 2,
            "drawn_retained_first_end": 2,
            "drawn_discarded_second_end": 2,
            "drawn_not_reheld_second_end": True,
            "draw_remaining": 8,
        },
        scope="v0.111.0 EXPERTISE赋予所抽牌本回合保留；跟踪实体且抽牌堆未耗尽，验证保留不延长到第二个回合结束。",
    )
    save(
        "ethereal_over_temporary_retain",
        ["ethereal", "retain", "exhaust"],
        _config(["EXPERTISE"] + ["APPARITION"] * 6, character="Silent"),
        [_play("EXPERTISE"), END],
        lambda s: {
            "expertise_drawn": len(_ids(s[1], "hand") - _ids(s[0], "hand")),
            "drawn_exhausted": len(
                (_ids(s[1], "hand") - _ids(s[0], "hand")) & _ids(s[2], "exhaust_pile")
            ),
            "apparitions_exhausted": _count(s[2], "exhaust_pile", "APPARITION"),
            "apparitions_held": _count(s[2], "hand", "APPARITION"),
        },
        {
            "expertise_drawn": 2,
            "drawn_exhausted": 2,
            "apparitions_exhausted": 6,
            "apparitions_held": 0,
        },
        scope="EXPERTISE合法抽到并赋予本回合保留的APPARITION仍在结束回合时因虚无消耗；与普通牌临时保留夹具对照。",
    )
    save(
        "ethereal_over_pyramid",
        ["ethereal", "retain", "exhaust"],
        _config(["APPARITION"] + ["DEFEND_IRONCLAD"] * 4, relics=["RUNIC_PYRAMID"]),
        [END],
        lambda s: {
            "apparitions_exhausted": _count(s[1], "exhaust_pile", "APPARITION"),
            "ordinary_cards_retained": len(
                _ids(s[0], "hand", "DEFEND_IRONCLAD") & _ids(s[1], "hand")
            ),
            "final": s[1]["counts"],
        },
        {
            "apparitions_exhausted": 1,
            "ordinary_cards_retained": 4,
            "final": {"hand": 4, "draw_pile": 0, "discard_pile": 0, "exhaust_pile": 1},
        },
        scope="RUNIC_PYRAMID不弃手牌与关键词保留分别记录；遗物留手不阻止虚无消耗。",
    )

    for ascension in (0, 3, 4, 10):
        save(
            f"potion_belt_a{ascension}",
            ["potion_belt"],
            _config(["DEFEND_IRONCLAD"] * 5, ascension=ascension),
            [],
            lambda s: {
                "potion_slots": s[0]["potion_slots"],
                "potions": s[0]["potions"],
            },
            {"potion_slots": 2 if ascension >= 4 else 3, "potions": []},
            scope="原生战斗构造不传potion_slots覆盖值；仅验证A0、A3、A4、A10的基础槽数。",
        )

    return {
        "status": "passed"
        if all(case["status"] == "passed" for case in cases)
        else "failed",
        "cases": cases,
    }
