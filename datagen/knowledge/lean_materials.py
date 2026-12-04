"""第二批20个实体的紧凑材料与已执行检查目录；只用CPU，不生成模型讲解。

运行：TOKENIZERS_PARALLELISM=false uv run --no-sync python -m datagen.knowledge.lean_materials
数值来自显式v0.111.0正常建牌和lean_checks的合法动作；数据库仅取名称与分类。
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

import sts2_rs as _engine

from datagen.knowledge import source
from datagen.knowledge.lean_checks import run_check

ENGINE: Any = _engine
Record = dict[str, Any]
ROOT = source.ROOT
VERSION = "v0.111.0"
IDS = {
    "cards": (
        "SQUEEZE",
        "DOWSING",
        "SURVIVOR",
        "TRUE_GRIT",
        "HEADBUTT",
        "WHIRLWIND",
        "BASH",
        "FEED",
        "BODY_SLAM",
        "ARMAMENTS",
    ),
    "relics": (
        "ODDLY_SMOOTH_STONE",
        "LANTERN",
        "BLOOD_VIAL",
        "HAPPY_FLOWER",
        "ORICHALCUM",
    ),
    "potions": ("WEAK_POTION", "VULNERABLE_POTION"),
    "monsters": ("SLUDGE_SPINNER", "TWIG_SLIME_M", "FROG_KNIGHT"),
}
_CARD_DIRS = {"SQUEEZE": "necrobinder", "SURVIVOR": "silent"}
_MONSTERS = {
    "SLUDGE_SPINNER": (
        "SludgeSpinner",
        "act1_underdocks.rs",
        ("sludge_spinner_oil_spray_effect", "sludge_spinner_rage_effect"),
    ),
    "TWIG_SLIME_M": ("TwigSlimeM", "act1_weak.rs", ("slime_goop_one_effect",)),
    "FROG_KNIGHT": (
        "FrogKnight",
        "act3_glory.rs",
        (
            "frog_knight_for_the_queen_effect",
            "frog_knight_tongue_lash_effect",
            "frog_knight_should_charge",
            "frog_knight_beetle_charge_effect",
        ),
    ),
}


def _scenario(deck: list[str], **changes: Any) -> Record:
    return {
        "seed": 0,
        "character": "Ironclad",
        "deck": deck,
        "hp": 80,
        "max_hp": 80,
        "relics": [],
        "potions": [],
        "encounter": "NIBBITS_WEAK",
        "monsters": ["NIBBIT"],
        "ascension": 0,
        "game_version": VERSION,
        **changes,
    }


def _build(config: Record) -> Any:
    cs = ENGINE.build_scenario_state(**config)
    if cs.game_version != VERSION:
        raise ValueError("材料场景必须为v0.111.0")
    return cs


def _wire(config: Record) -> Record:
    return ENGINE.state_to_dict(_build(config))


def _normal_card(ident: str, upgraded: bool = False) -> Record:
    query = ident + ("+1" if upgraded else "")
    changes = (
        {"character": "Necrobinder", "relics": ["BOUND_PHYLACTERY"]}
        if ident == "SQUEEZE"
        else {}
    )
    deck = [query, "DEFEND_IRONCLAD"] if ident == "DOWSING" else [query]
    cs = _build(_scenario(deck, **changes))
    wire = ENGINE.state_to_dict(cs)
    cards = [
        c
        for pile in wire["deck"].values()
        if isinstance(pile, list)
        for c in pile
        if isinstance(c, dict) and c.get("id") == ident
    ]
    if len(cards) != 1:
        raise ValueError(f"正常场景未唯一建出{query}")
    card = cards[0]
    hand = wire["deck"]["hand"]
    indices = {i for i, c in enumerate(hand) if c.get("id") == ident}
    playable = any(
        a["action"] == "play" and a["card_index"] in indices for a in cs.legal_actions()
    )
    return {
        "cost": card["base_cost"],
        "damage": card["base_damage"],
        "block": card["base_block"],
        "upgraded": bool(card.get("upgraded", False)),
        "playable_in_fixture": playable,
        **(
            {"hand_calculated_value": card["calculated_value"]}
            if "calculated_value" in card
            else {}
        ),
    }


def _strict_source(part: source.Source) -> source.Source:
    # source的通用求值器识别state.game_version；Dowsing的self接收者等价。
    original = part["code"]
    is_self = "self.game_version" in original
    code = (
        original.replace("self.game_version", "state.game_version")
        if is_self
        else original
    )
    code, _ = source.specialize_v0111(code)
    if is_self:
        code = code.replace("state.game_version", "self.game_version")
    # 本批不保留无法判断的多版本分支。
    if source.version_branch_count(code) or re.search(r"V0_(?:107|113)_", code):
        raise ValueError(f"材料仍有其他版本分支：{part['path']}:{part['start_line']}")
    return {**part, "code": source._compact(code)}


def _line(path: str, needle: str) -> list[source.Source]:
    return source._lines(path, needle)


def _hp_arm(variant: str) -> source.Source:
    path = source.CORE + "monsters.rs"
    text = source._file(path)
    match = re.search(r"MonsterKind::" + variant + r"\s*=>\s*HpRoll::Range\(", text)
    if match is None:
        raise ValueError(f"找不到{variant}生命范围分支")
    tokens = source._tokens(text)
    pairs = source._pairs(tokens)
    opening = next(i for i, t in enumerate(tokens) if t.start == match.end() - 1)
    a = text.count("\n", 0, match.start()) + 1
    b = text.count("\n", 0, tokens[pairs[opening]].end) + 1
    return source._source(path, a, b)


def _evidence(category: str, ident: str) -> list[source.Source]:
    if category == "cards":
        if ident == "DOWSING":
            result = [
                source._fn(
                    source.CONTENT + "cards/status_specs_generated.rs", "dowsing"
                )
            ]
            result += [
                source._fn(source.CORE + "runstate.rs", n)
                for n in ("tick_dowsing_quests_v0111", "dowsing_max_rooms")
            ]
        else:
            path = (
                source.CONTENT
                + f"cards/{_CARD_DIRS.get(ident, 'ironclad')}/{ident.lower()}.rs"
            )
            result = [source._whole(path)]
            if ident == "BASH":
                result.append(source._fn(source.CORE + "card_effects.rs", "play_bash"))
            if ident == "FEED":
                result += [
                    source._fn(source.CORE + "card_effects.rs", n)
                    for n in ("should_owner_death_trigger_fatal", "fatal_with")
                ]
            if ident == "SQUEEZE":
                result.append(source._fn(source.CORE + "cards.rs", "is_osty_attack"))
    elif category == "relics":
        path = source.CORE + f"relic_effects/{ident.lower()}.rs"
        callback = {
            "ODDLY_SMOOTH_STONE": "on_before_combat_start_oddly_smooth_stone",
            "LANTERN": "on_after_side_turn_start_lantern",
            "BLOOD_VIAL": "on_after_side_turn_start_blood_vial",
            "HAPPY_FLOWER": "on_after_side_turn_start_happy_flower",
            "ORICHALCUM": "on_before_turn_end_orichalcum",
        }[ident]
        result = [source._fn(path, callback)]
        spec_path = (
            source.CONTENT
            + "relics/"
            + ("uncommon.rs" if ident == "ORICHALCUM" else "common.rs")
        )
        result += _line(spec_path, f"relic_factory!(pub {ident.lower()},")
        for i, text in enumerate(source._file(spec_path).splitlines(), 1):
            if re.match(r"pub const " + ident + r"_\w*:", text):
                result.append(source._source(spec_path, i, i))
        if ident == "ORICHALCUM":
            result += _line(
                source.CORE + "combat_loop.rs",
                "state.combat_log.block_zero_at_turn_end = state.player.block == 0;",
            )
            result.append(
                source._fn(
                    source.CORE + "card_effects.rs", "gain_block_player_unpowered"
                )
            )
    elif category == "potions":
        result = [
            source._whole(source.CONTENT + f"potions/dispatch/{ident.lower()}.rs"),
            source._fn(
                source.CONTENT + "potions/dispatch/helpers.rs", "resolve_enemy_target"
            ),
        ]
    else:
        variant, file, helpers = _MONSTERS[ident]
        path = source.CONTENT + "monsters/" + file
        result = [source._fn(path, "create_" + ident.lower() + "_ai")]
        result += [source._fn(path, n) for n in helpers]
        result += [
            _hp_arm(variant),
            *source._table_rows(source.CONTENT + "ascension_scaling.rs", variant),
        ]
        result.append(
            source._symbol(source.CORE + "ascension.rs", "enum:AscensionLevel")
        )
        if ident in ("SLUDGE_SPINNER", "TWIG_SLIME_M"):
            result.append(source._fn(source.CORE + "monster_ai.rs", "effective_weight"))
        if ident == "TWIG_SLIME_M":
            result += [
                source._fn(source.CONTENT + "cards/status/helpers.rs", "spawn_slimed"),
                source._fn(
                    source.CONTENT + "cards/status_specs_generated.rs", "slimed"
                ),
            ]
        if ident == "FROG_KNIGHT":
            result += _line(source.CORE + "monsters.rs", "MonsterKind::FrogKnight => &")
            result += _line(
                source.CORE + "monsters.rs",
                "(MonsterKind::FrogKnight, PowerKind::Plating) =>",
            )
    return [_strict_source(p) for p in result]


def _play(card: str, target: int | None = None) -> Record:
    return {
        "op": "play",
        "card": card,
        **({"target": target} if target is not None else {}),
    }


def _check(key: str, path: str, expected: Any, **fields: Any) -> Record:
    return {
        "key": key,
        "path": path,
        "measure": "value",
        "expected": expected,
        **fields,
    }


def _damage(value: int, **fields: Any) -> Record:
    return _check(
        "damage",
        "enemy_hp",
        value,
        enemy=0,
        measure="loss",
        before=0,
        after="final",
        **fields,
    )


def _catalog(ident: str) -> list[Record]:
    items = []

    def add(
        description: str,
        deck: list[str],
        steps: list[Record],
        checks: list[Record],
        template: str = "sequence",
        **changes: Any,
    ) -> None:
        check_id = ident.lower() + "." + str(len(items) + 1)
        items.append(
            {
                "id": check_id,
                "description": description,
                "spec": {
                    "id": check_id,
                    "template": template,
                    "scenario": _scenario(deck, **changes),
                    "steps": steps,
                    "checks": checks,
                },
            }
        )

    if ident == "SQUEEZE":
        for card, damage in (("SQUEEZE", 25), ("SQUEEZE+1", 30)):
            add(
                "仅此一张奥斯提攻击牌时，核对实际伤害而非手牌预览",
                [card],
                [_play(card, 0)],
                [_damage(damage)],
                "card_damage",
                character="Necrobinder",
                relics=["BOUND_PHYLACTERY"],
            )
    elif ident == "SURVIVOR":
        add(
            "先获得格挡，再明确选择弃掉愤怒",
            [ident, "ANGER", "DEFEND_SILENT"],
            [_play(ident), {"op": "choose", "card": "ANGER"}],
            [
                _check("block", "block", 8),
                _check(
                    "discarded",
                    "card",
                    1,
                    card="ANGER",
                    pile="discard_pile",
                    field="count",
                ),
            ],
        )
    elif ident == "TRUE_GRIT":
        add(
            "基础版在剩余手牌中随机消耗一张",
            [ident, "ANGER", "DEFEND_IRONCLAD"],
            [_play(ident)],
            [
                _check("block", "block", 7),
                _check("exhaust_count", "card", 1, pile="exhaust_pile", field="count"),
            ],
        )
        add(
            "升级版由玩家选定消耗愤怒",
            [ident + "+1", "ANGER", "DEFEND_IRONCLAD"],
            [_play(ident + "+1"), {"op": "choose", "card": "ANGER"}],
            [
                _check("block", "block", 9),
                _check(
                    "chosen_exhaust",
                    "card",
                    1,
                    card="ANGER",
                    pile="exhaust_pile",
                    field="count",
                ),
            ],
        )
    elif ident == "HEADBUTT":
        add(
            "抽牌堆仍有其他牌时，放回弃牌后真实抽下一张",
            [
                "ANGER",
                ident,
                "SHRUG_IT_OFF",
                "DEFEND_IRONCLAD",
                "DEFEND_IRONCLAD",
                "DEFEND_IRONCLAD",
            ],
            [
                _play("ANGER", 0),
                _play(ident, 0),
                {"op": "choose", "card": "ANGER"},
                _play("SHRUG_IT_OFF"),
            ],
            [
                _check(
                    "top_return",
                    "card",
                    1,
                    card="ANGER",
                    pile="draw_pile",
                    field="count",
                    after=3,
                ),
                _check("drawn", "card", 1, card="ANGER", pile="hand", field="count"),
                _check(
                    "other_draw_card",
                    "card",
                    1,
                    card="DEFEND_IRONCLAD",
                    pile="draw_pile",
                    field="count",
                    after=3,
                ),
            ],
        )
    elif ident == "WHIRLWIND":
        add(
            "正常三能量全部花出并结算三次伤害",
            [ident],
            [_play(ident)],
            [_damage(15), _check("energy", "energy", 0)],
            "card_damage",
        )
        add(
            "先花一能量后，升级旋风只按实际支付的两能量结算",
            ["DEFEND_IRONCLAD", ident + "+1"],
            [_play("DEFEND_IRONCLAD"), _play(ident + "+1")],
            [_damage(16), _check("energy", "energy", 0)],
            "card_damage",
        )
    elif ident == "BASH":
        for card, damage, amount in ((ident, 8, 2), (ident + "+1", 10, 3)):
            add(
                "核对伤害先结算、易伤后施加",
                [card],
                [_play(card, 0)],
                [
                    _damage(damage),
                    _check("vulnerable", "enemy_power", amount, power="VULNERABLE"),
                ],
                "card_damage",
            )
    elif ident == "FEED":
        add(
            "未击杀时不增加最大生命",
            [ident],
            [_play(ident, 0)],
            [_check("max_hp_gain", "max_hp", 0, measure="delta")],
            "heal_cap",
        )
        for card, gain in ((ident, 3), (ident + "+1", 4)):
            deck = ["BASH", "ANGER", "ANGER", "ANGER", card]
            steps = [
                _play("BASH", 0),
                *[_play("ANGER", 0) for _ in range(3)],
                _play(card, 0),
            ]
            add(
                "通过正常攻击削血后，用吞噬造成致命一击",
                deck,
                steps,
                [
                    _check("max_hp_gain", "max_hp", gain, measure="delta"),
                    _check("killed", "enemy_hp", 0),
                ],
                "heal_cap",
            )
    elif ident == "BODY_SLAM":
        add(
            "读取现有格挡造成伤害，且不会花掉格挡",
            ["DEFEND_IRONCLAD", ident],
            [_play("DEFEND_IRONCLAD"), _play(ident, 0)],
            [_damage(5), _check("block_kept", "block", 5)],
            "card_damage",
        )
        add("零格挡时伤害为零", [ident], [_play(ident, 0)], [_damage(0)], "card_damage")
    elif ident == "ARMAMENTS":
        add(
            "基础版选择一张可升级手牌",
            [ident, "ANGER", "DEFEND_IRONCLAD"],
            [_play(ident), {"op": "choose", "card": "ANGER"}],
            [
                _check(
                    "anger_upgraded",
                    "card",
                    True,
                    card="ANGER",
                    pile="hand",
                    field="upgraded",
                ),
                _check(
                    "defend_unchanged",
                    "card",
                    False,
                    card="DEFEND_IRONCLAD",
                    pile="hand",
                    field="upgraded",
                ),
            ],
        )
        add(
            "升级版升级全部符合条件的手牌",
            [ident + "+1", "ANGER", "DEFEND_IRONCLAD"],
            [_play(ident + "+1")],
            [
                _check(
                    "anger_upgraded",
                    "card",
                    True,
                    card="ANGER",
                    pile="hand",
                    field="upgraded",
                ),
                _check(
                    "defend_upgraded",
                    "card",
                    True,
                    card="DEFEND_IRONCLAD",
                    pile="hand",
                    field="upgraded",
                ),
            ],
        )
    elif ident == "ODDLY_SMOOTH_STONE":
        add(
            "战斗开始的敏捷层数及普通防御的真实格挡",
            ["DEFEND_IRONCLAD"],
            [_play("DEFEND_IRONCLAD")],
            [
                _check("dexterity", "player_power", 1, power="DEXTERITY", after=0),
                _check("block", "block", 6),
            ],
            relics=[ident],
        )
    elif ident == "LANTERN":
        add(
            "第一玩家回合多一能量，第二回合回到正常能量",
            ["DEFEND_IRONCLAD"],
            [{"op": "end_turn"}],
            [
                _check("first_turn", "energy", 4, after=0),
                _check("second_turn", "energy", 3),
            ],
            relics=[ident],
        )
    elif ident == "BLOOD_VIAL":
        for hp, expected in ((70, 72), (79, 80)):
            add(
                "在正常战斗初始化中治疗，并检查最大生命上限",
                ["DEFEND_IRONCLAD"],
                [],
                [_check("initial_hp", "hp", expected)],
                "heal_cap",
                hp=hp,
                max_hp=80,
                relics=[ident],
            )
    elif ident == "HAPPY_FLOWER":
        add(
            "跟踪四个玩家回合的能量，第三次回合开始触发一次",
            ["DEFEND_IRONCLAD"],
            [{"op": "end_turn"}] * 3,
            [
                _check(f"turn_{i + 1}", "energy", energy, after=i)
                for i, energy in enumerate((3, 3, 4, 3))
            ],
            relics=[ident],
            hp=200,
            max_hp=200,
        )
    elif ident == "ORICHALCUM":
        add(
            "零格挡且有敏捷时，末尾仍获得六点非能力格挡",
            ["DEFEND_IRONCLAD"],
            [{"op": "end_turn"}],
            [_check("hp_loss", "hp", 6, measure="loss")],
            relics=[ident, "ODDLY_SMOOTH_STONE"],
        )
        add(
            "已有五点格挡时不补到六点",
            ["DEFEND_IRONCLAD"],
            [_play("DEFEND_IRONCLAD"), {"op": "end_turn"}],
            [_check("hp_loss", "hp", 7, measure="loss")],
            relics=[ident],
        )
    elif ident == "WEAK_POTION":
        add(
            "对敌人施加虚弱，随后核对其一次攻击",
            ["DEFEND_IRONCLAD"],
            [{"op": "drink", "slot": 0}, {"op": "end_turn"}],
            [
                _check("weak_applied", "enemy_power", 3, power="WEAK", after=1),
                _check("hp_loss", "hp", 9, measure="loss"),
            ],
            potions=[ident],
        )
    elif ident == "VULNERABLE_POTION":
        add(
            "先饮用易伤药水，再核对愤怒的真实伤害",
            ["ANGER"],
            [{"op": "drink", "slot": 0}, _play("ANGER", 0)],
            [
                _check("vulnerable", "enemy_power", 3, power="VULNERABLE", after=1),
                _damage(9),
            ],
            potions=[ident],
        )
    elif ident == "SLUDGE_SPINNER":
        add(
            "真实执行首招油液喷射的伤害与虚弱",
            ["DEFEND_IRONCLAD"],
            [{"op": "end_turn"}],
            [
                _check("hp_loss", "hp", 8, measure="loss"),
                _check("weak", "player_power", 1, power="WEAK"),
            ],
            monsters=[ident],
        )
    elif ident == "TWIG_SLIME_M":
        add(
            "真实执行首招并核对生成的黏液牌",
            ["DEFEND_IRONCLAD"],
            [{"op": "end_turn"}],
            [_check("slimed_created", "card", 1, card="SLIMED", field="count")],
            "generated_card",
            monsters=[ident],
        )
    elif ident == "FROG_KNIGHT":
        add(
            "真实执行首招舌击的伤害与脆弱",
            ["DEFEND_IRONCLAD"],
            [{"op": "end_turn"}],
            [
                _check("hp_loss", "hp", 13, measure="loss"),
                _check("frail", "player_power", 2, power="FRAIL"),
            ],
            monsters=[ident],
        )
    return items


_RULES = {
    "SQUEEZE": [
        ("自身排除", "全战斗牌堆中的其他奥斯提攻击牌计数；当前解析实例按UID排除", True),
        ("预览偏差", "仅此一张奥斯提攻击牌时，以实际伤害25/30而非预览30/36为准", True),
    ],
    "DOWSING": [
        ("不可打出", "任务牌的不可打出标记与合法动作", False),
        (
            "任务进度",
            "达到v111的问号房间次数门槛后，移除原牌并通过版本化工厂生成富足",
            True,
        ),
    ],
    "SURVIVOR": [
        ("动作顺序", "获得格挡后再弃一张手牌", False),
        ("升级变化", "升级改变格挡，弃牌调用仍为一张", False),
    ],
    "TRUE_GRIT": [
        ("基础随机", "基础版从剩余手牌随机取一张消耗", True),
        ("升级选择", "升级版打开真实手牌选择，不执行随机分支", True),
    ],
    "HEADBUTT": [
        (
            "已知牌顶",
            "弃牌不超过一张时自动放回，多张时选择；放回后标记为已知牌顶",
            True,
        ),
        ("致命伤害", "若伤害已导致战斗结束，不再打开回收选择", True),
    ],
    "WHIRLWIND": [
        ("实际支付", "循环次数读取打出时记录的energy_spent，而非结算时剩余能量", True),
        ("升级变化", "升级改变每段伤害，X值仍由实际支付能量决定", False),
    ],
    "BASH": [
        ("施加时点", "先伤害，后施加易伤，本次攻击不享受自己刚施加的易伤", True),
        ("升级变化", "基础与升级的伤害、易伤层数分别校验", False),
    ],
    "FEED": [
        (
            "致命条件",
            "伤害前检查致命资格，Minion门禁为false；伤害后读取本次攻击was_target_killed",
            True,
        ),
        ("最大生命", "未击杀不增加最大生命，基础与升级致命分别增加3与4", True),
    ],
    "BODY_SLAM": [
        ("当前格挡", "解析时读取当前格挡作为伤害基数，格挡保留", True),
        ("升级费用", "升级只改变费用，不把动态伤害改成固定数值", False),
    ],
    "ARMAMENTS": [
        ("选择阈值", "基础版至少两张可升级手牌时打开选择，零或一张时直接处理", True),
        ("升级分支", "升级版逐张升级当前所有符合条件的手牌", False),
    ],
    "ODDLY_SMOOTH_STONE": [
        ("初始状态", "战斗开始对玩家施加一层敏捷", False),
        ("限定格挡", "无其他修正的普通防御在该遗物下获得六点格挡", False),
    ],
    "LANTERN": [
        ("第一回合", "仅Side::Player且turn_number为1时加能量", True),
        ("后续回合", "第二玩家回合不再次得到该能量", False),
    ],
    "BLOOD_VIAL": [
        ("治疗时机", "仅第一玩家回合的初始化治疗", True),
        ("生命上限", "接近满血时只恢复缺少的生命", False),
    ],
    "HAPPY_FLOWER": [
        ("计数门槛", "玩家回合开始递增遗物实例counter，能被三整除时加能量", True),
        ("阵营条件", "非玩家方的回合开始不会递增此处计数", True),
    ],
    "ORICHALCUM": [
        ("零格挡检测", "使用回合末开始时记录的零格挡快照，不把已有格挡补到六", True),
        ("非能力格挡", "通过Unpowered入口获得六点格挡，不受该夹具敏捷加成", True),
    ],
    "WEAK_POTION": [
        ("有效目标", "有效敌人槽位施加三层虚弱", False),
        ("目标解析", "传入槽位直接索引enemy_uids，不重新按存活列表编号", True),
    ],
    "VULNERABLE_POTION": [
        ("有效目标", "有效敌人槽位施加三层易伤", False),
        ("后续攻击", "限定愤怒夹具的后续实际伤害", False),
    ],
    "SLUDGE_SPINNER": [
        ("初始行动", "初始为OIL_SPRAY，伤害与虚弱分别执行", False),
        (
            "常规候选",
            "按给定最近行动，计算随机分支的正常有效权重；不问绝对不可达",
            True,
        ),
    ],
    "TWIG_SLIME_M": [
        ("初始行动", "初始STICKY_SHOT生成一张SLIMED（黏液）", False),
        (
            "重复限制",
            "按给定历史计算CLUMP最多连续两次、STICKY不可连续的正常有效权重",
            True,
        ),
    ],
    "FROG_KNIGHT": [
        (
            "常规循环",
            "TONGUE_LASH到STRIKE_DOWN_EVIL、FOR_THE_QUEEN再到CHARGE_CHECK",
            False,
        ),
        (
            "一次性门槛",
            "counter为零且current_hp严格小于max_hp/2的整数结果时进入BEETLE_CHARGE，执行后counter设为1",
            True,
        ),
    ],
}


@lru_cache(maxsize=1)
def prepare_materials() -> list[Record]:
    """只生成指定20实体；检查目录只纳入run_check实际通过的spec。"""
    database = {
        cat: {
            r["id"]: {"name": r["name"], "type": r.get("type")}
            for r in json.loads((ROOT / f"gamedb/v0.111.0/{cat}.json").read_text())
        }
        for cat in IDS
    }
    materials = []
    evidence_index = 0
    for category, ids in IDS.items():
        for ident in ids:
            row = database[category][ident]
            notes: Record = {"game_version": VERSION}
            facts: Record = {}
            if category == "cards":
                facts["base"] = _normal_card(ident)
                if ident != "DOWSING":
                    facts["upgraded"] = _normal_card(ident, True)
                else:
                    facts["card_type"] = "Quest"
                    if facts["base"]["playable_in_fixture"]:
                        raise ValueError("DOWSING任务牌意外可打出")
                    notes["review_only"] = "任务跨房间推进只做源码复核，不生成play题。"
            elif category == "monsters":
                samples = []
                for asc in (0, 8, 9):
                    wire = _wire(
                        _scenario(["DEFEND_IRONCLAD"], monsters=[ident], ascension=asc)
                    )
                    monster = wire["encounter"][0]
                    samples.append(
                        {
                            "seed": 0,
                            "ascension": asc,
                            "initial_hp": monster["hp"],
                            "initial_move": monster["move_state"],
                            "initial_powers": {
                                p["name"]: p["amount"]
                                for p in monster.get("powers", [])
                            },
                            "initial_attack": [
                                intent["amount"]
                                for intent in monster.get("intents", [])
                                if intent["kind"] in ("Attack", "MultiAttack")
                            ],
                        }
                    )
                facts["initial_samples"] = samples
                notes["hp_scope"] = (
                    "初始生命是给定种子的正常场景实测；一般上下限依据HP源码行。首招没有攻击意图时initial_attack为空。"
                )
                notes["table_schema"] = (
                    "行动伤害表元组字段为敌人、行动、A0值、A9值；ToughEnemies从A8生效，DeadlyEnemies从A9生效。"
                )
            evidence = []
            for part in _evidence(category, ident):
                evidence_index += 1
                evidence.append(
                    {
                        "id": f"e{evidence_index}",
                        **{
                            k: part[k]
                            for k in ("path", "start_line", "end_line", "code")
                        },
                    }
                )
            accepted = []
            executed = {}
            for item in _catalog(ident):
                result = run_check(item["spec"])
                values = {r["key"]: r["actual"] for r in result.get("observations", [])}
                if result["status"] != "passed":
                    notes.setdefault("check_failures", []).append(
                        {
                            "id": item["id"],
                            "status": result["status"],
                            "reason": result.get("reason"),
                            "values": values,
                        }
                    )
                    continue
                accepted.append(item)
                executed[item["id"]] = values
            if executed:
                facts["execution"] = executed
            notes["verified_checks"] = len(accepted)
            if ident == "SQUEEZE":
                facts["base"]["damage"] = executed["squeeze.1"]["damage"]
                facts["upgraded"]["damage"] = executed["squeeze.2"]["damage"]
                notes["discrepancies"] = [
                    {
                        "field": "hand_calculated_value",
                        "base": {
                            "preview": facts["base"]["hand_calculated_value"],
                            "actual": facts["base"]["damage"],
                        },
                        "upgraded": {
                            "preview": facts["upgraded"]["hand_calculated_value"],
                            "actual": facts["upgraded"]["damage"],
                        },
                    }
                ]
                notes["fixture"] = (
                    "Necrobinder与BOUND_PHYLACTERY正常开局召唤Osty；不把缺失Osty时的零伤害当成牌面伤害。"
                )
            if ident in ("SLUDGE_SPINNER", "TWIG_SLIME_M"):
                notes["random_scope"] = (
                    "只出正常有效权重题；不由重复约束推导位精确的绝对不可达，随机数端点与全零回退另行复核。"
                )
            if ident == "FROG_KNIGHT":
                notes["review_only"] = (
                    "半血阈值及counter分支仅复核，不伪造敌方生命或内部AI状态来建立夹具。"
                )
            if ident == "HEADBUTT":
                notes["order_check"] = (
                    "用非空抽牌堆中的真实下一次抽牌区分顶端与底端；不读取牌序index。单弃牌自动回收和致命后跳过只复核源码。"
                )
            if ident == "BODY_SLAM":
                notes["damage_basis"] = (
                    "damage字段为零格挡开局的建牌基数；实际解析读取当前格挡，五格挡执行夹具另列。"
                )
            if ident == "FEED":
                notes["review_only"] = (
                    "Minion与Reattach资格门禁仅复核；实际致命检查使用正常Nibbit。"
                )
            if category == "potions":
                notes["target_scope"] = (
                    "检查为单敌人，公共饮用入口把默认目标落实为该敌人的原始槽位；不出空目标或多敌人选目标题。"
                )
            seeds = []
            for i, (topic, target, hidden) in enumerate(_RULES[ident], 1):
                check_ids = [x["id"] for x in accepted]
                review = (
                    ident == "DOWSING"
                    or (ident == "FEED" and i == 1)
                    or (
                        ident
                        in (
                            "HEADBUTT",
                            "WEAK_POTION",
                            "FROG_KNIGHT",
                            "SLUDGE_SPINNER",
                            "TWIG_SLIME_M",
                        )
                        and i == 2
                    )
                    or not check_ids
                )
                seeds.append(
                    {
                        "id": f"r{i}",
                        "topic": topic,
                        "target": target,
                        "hidden": hidden,
                        "evidence_ids": [x["id"] for x in evidence],
                        "check_ids": [] if review else check_ids,
                        "verification": "仅复核" if review else "执行夹具与源码",
                    }
                )
            name = row["name"]
            if category == "cards":
                base = facts["base"]
                type_name = {
                    "Attack": "攻击牌",
                    "Skill": "技能牌",
                    "Power": "能力牌",
                }.get(row["type"], row["type"])
                desc = (
                    "任务牌，不可打出。"
                    if ident == "DOWSING"
                    else f"{type_name}；费用{'X' if base['cost'] < 0 else base['cost']}；基础/升级的正常建牌数值及限定执行结果见facts。"
                )
            else:
                desc = {
                    "relics": "遗物；效果与触发前提见实体钩子和已执行检查。",
                    "potions": "药水；正常场景饮用后读取目标状态与后续执行结果。",
                    "monsters": "敌人；提供指定进阶的正常出生样本、实体行为树与数值表。",
                }[category]
            materials.append(
                {
                    "entity_id": ident,
                    "category": category,
                    "name_zh": name["zhs"],
                    "name_en": name["eng"],
                    "description": desc,
                    "facts": facts,
                    "evidence": evidence,
                    "check_catalog": accepted,
                    "rule_seeds": seeds,
                    "notes": notes,
                }
            )
    return materials


def main() -> None:
    from tokenizers import Tokenizer

    out = ROOT / "data/knowledge/v0/preview/lean"
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(
        str(ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json")
    )
    tokenizer.no_truncation()
    tokenizer.no_padding()
    materials = prepare_materials()
    metrics = []
    for material in materials:
        text = json.dumps(
            material, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        n = len(tokenizer.encode(text, add_special_tokens=False).ids)
        metrics.append(
            {
                "entity_id": material["entity_id"],
                "tokens": n,
                "checks": len(material["check_catalog"]),
                "evidence": len(material["evidence"]),
            }
        )
        (out / (material["entity_id"].lower() + ".json")).write_text(
            json.dumps(material, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    (out / "materials.json").write_text(
        json.dumps(materials, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    report = {
        "scope": "第二批固定20实体材料，无LLM讲解或复核、无全量导出",
        "game_version": VERSION,
        "token_scope": "逐材料紧凑JSON，含facts/evidence/check_catalog/rule_seeds/notes",
        "materials": metrics,
        "total_tokens": sum(m["tokens"] for m in metrics),
        "over_2500": [m["entity_id"] for m in metrics if m["tokens"] > 2500],
        "verified_checks": sum(len(m["check_catalog"]) for m in materials),
        "hidden_rules": sum(r["hidden"] for m in materials for r in m["rule_seeds"]),
        "check_failures": [
            {"entity_id": m["entity_id"], "failures": m["notes"]["check_failures"]}
            for m in materials
            if m["notes"].get("check_failures")
        ],
        "engine_build": ENGINE.build_info(),
    }
    (out / "materials_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
