"""首批20实体的机制事实；CPU单进程、显式v0.111.0，不调用模型。

数据库只提供名称、分类和文本模板。数值来自版本化独立战斗夹具或受限
Rust生产代码解析；静态证据与实际执行分开标记。这里只覆盖 SAMPLE_IDS。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import sts2_rs as _sts2_rs

from sim.env import SpireEnv
from sim.textfmt import render_smart, strip_markup

ROOT = Path(__file__).resolve().parents[2]
CRATES = "third_party/spire-mentor/sts2-rs/crates"
CORE = f"{CRATES}/sts2-core/src"
CONTENT = f"{CRATES}/sts2-content/src"
VERSION = "v0.111.0"
# PyO3运行时公开的场景/序列化接口尚未包含在上游存根中。
sts2_rs: Any = _sts2_rs
Record = dict[str, Any]
SAMPLE_IDS = {
    "cards": ("MEMENTO_MORI", "PRECISE_CUT", "REAVE", "ANGER", "ECHO_FORM"),
    "relics": (
        "MUMMIFIED_HAND",
        "BURNING_BLOOD",
        "ANCHOR",
        "VAJRA",
        "BAG_OF_PREPARATION",
    ),
    "potions": (
        "FLEX_POTION",
        "FIRE_POTION",
        "DEXTERITY_POTION",
        "BLOCK_POTION",
        "STRENGTH_POTION",
    ),
    "monsters": (
        "SHRINKER_BEETLE",
        "NIBBIT",
        "FUZZY_WURM_CRAWLER",
        "LAGAVULIN_MATRIARCH",
        "AEONGLASS",
    ),
}
CARD_FILES = {
    "MEMENTO_MORI": "silent/memento_mori.rs",
    "PRECISE_CUT": "silent/precise_cut.rs",
    "REAVE": "necrobinder/reave.rs",
    "ANGER": "ironclad/anger.rs",
    "ECHO_FORM": "defect/echo_form.rs",
}
MONSTERS = {
    "SHRINKER_BEETLE": (
        "ShrinkerBeetle",
        "SHRINKER_BEETLE_WEAK",
        "act1_weak.rs",
        {"SHRINK", "CHOMP", "STOMP"},
    ),
    "NIBBIT": ("Nibbit", "NIBBITS_WEAK", "act1_weak.rs", {"BUTT", "SLICE", "HISS"}),
    "FUZZY_WURM_CRAWLER": (
        "FuzzyWurmCrawler",
        "FUZZY_WURM_CRAWLER_WEAK",
        "act1_weak.rs",
        {"FIRST_ACID_GOOP", "INHALE", "ACID_GOOP"},
    ),
    "LAGAVULIN_MATRIARCH": (
        "LagavulinMatriarch",
        "LAGAVULIN_MATRIARCH_BOSS",
        "act1_underdocks.rs",
        {"SLEEP", "SLASH", "DISEMBOWEL", "SLASH2", "SOUL_SIPHON"},
    ),
    "AEONGLASS": (
        "Aeonglass",
        "AEONGLASS_BOSS",
        "act3_glory.rs",
        {"EBB_MOVE", "EYE_LASERS_MOVE", "INCREASING_INTENSITY_MOVE"},
    ),
}


def _production(path: str) -> str:
    """去注释并保持行号；只解析生产代码，不从历史注释读取数值。"""
    raw = (ROOT / path).read_text()
    text = re.sub(
        r"/\*.*?\*/|//[^\n]*", lambda m: "\n" * m[0].count("\n"), raw, flags=re.DOTALL
    )
    return re.split(r"#\[cfg\(test\)\]\s*mod tests\s*\{", text)[0]


def _source(kind: str, path: str, detail: str, needle: str | None = None) -> Record:
    source: dict[str, Any] = {
        "kind": kind,
        "path": path,
        "detail": detail,
        "game_version": VERSION,
    }
    if needle is not None:
        text = _production(path)
        if needle not in text:
            raise ValueError(f"生产代码证据不存在：{path}: {needle}")
        source["line"] = text[: text.index(needle)].count("\n") + 1
    return source


def _literal(path: str, pattern: str) -> tuple[int, Record]:
    text = _production(path)
    hits = list(re.finditer(pattern, text))
    if len(hits) != 1:
        raise ValueError(f"受限源码解析必须唯一命中：{path}: {pattern}")
    match = hits[0]
    return int(match[1]), _source(
        "engine_source", path, "静态读取Rust生产执行体中的整数字面量。", match[0]
    )


def _fact(key: str, label: str, value: Any, source: Record, **metadata: Any) -> Record:
    return {"key": key, "label": label, "value": value, "source": source, **metadata}


def _render(
    row: Record, variables: Record, *, upgraded: bool = False
) -> dict[str, str]:
    """不使用数据库vars/成品描述；缺变量即失败，避免错误Calculated回退。"""
    result = {}
    context = {**variables, "IfUpgraded": upgraded, "InCombat": False}
    for lang in ("zhs", "eng"):
        missing: list[str] = []
        text = render_smart(row["template"][lang], context, missing)
        if missing or "{" in text:
            raise ValueError(f"描述有未核验变量：{row['id']} {lang}: {missing}")
        result[lang] = strip_markup(text, lang)
    return result


def _scenario(
    monster: str = "NIBBIT",
    ascension: int = 0,
    *,
    deck: list[str] | None = None,
    character: str = "Ironclad",
    relics: list[str] | None = None,
    potions: list[str] | None = None,
    seed: int = 0,
):
    cs = sts2_rs.build_scenario_state(
        seed=seed,
        character=character,
        deck=deck if deck is not None else ["DEFEND_IRONCLAD"] * 5,
        hp=10000,
        max_hp=10000,
        relics=relics or [],
        potions=potions or [],
        encounter=MONSTERS[monster][1],
        monsters=[monster],
        ascension=ascension,
        game_version=VERSION,
    )
    if cs.game_version != VERSION:
        raise ValueError("场景版本不符")
    return cs


def _owner(cs, ascension: int = 0, character: str = "Ironclad") -> SpireEnv:
    # 独立机制夹具；不作正常整局基线或训练种子使用。
    env = SpireEnv().reset(
        0,
        character=character,
        ascension=ascension,
        game_version=VERSION,
        neow_start=False,
    )
    assert env.rm is not None
    env.rm.debug_enter_combat(cs, "monster")
    return env


def _serialize(cs: Any) -> Record:
    return sts2_rs.state_to_dict(cs)


def _wire(env: SpireEnv) -> Record:
    cs = env.combat_state()
    assert cs is not None
    return _serialize(cs)


def _end_turn(env: SpireEnv) -> None:
    env.step(next(a for a in env.legal_actions() if a["action"] == "end_turn"))


def _powers(creature: Record) -> dict[str, int]:
    return {p["name"]: p["amount"] for p in creature.get("powers", [])}


def _all_cards(wire: Record) -> list[Record]:
    return [
        c
        for pile in wire["deck"].values()
        if isinstance(pile, list)
        for c in pile
        if isinstance(c, dict)
    ]


def _card_facts(record: Record, row: Record) -> None:
    id_ = row["id"]
    path = f"{CONTENT}/cards/{CARD_FILES[id_]}"
    descriptions = {"zhs": {}, "eng": {}}
    for upgraded in (False, True):
        variant = "upgraded" if upgraded else "base"
        for key, label, field in (
            ("card_type", "卡牌类型", "type"),
            ("target_type", "目标类型", "target"),
        ):
            field_source = _source(
                "database_field",
                f"gamedb/{VERSION}/cards.json",
                f"读取id={id_}条目的非数值字段{field}；本批卡牌基础与升级类型/目标相同。",
            )
            field_source.update(entity_id=id_, field=field)
            value = row[field]
            if not isinstance(value, str) or not value:
                raise ValueError(f"卡牌分类字段应为非空字符串：{id_}.{field}")
            record["facts"].append(
                _fact(key, label, value, field_source, variant=variant)
            )
        # ECHO_FORM 的引擎规范名有消歧后缀；DB实体ID保持原样。
        wire_id = "ECHO_FORM_CARD" if id_ == "ECHO_FORM" else id_
        character = str(row["character"]).title()
        env = _owner(
            _scenario(deck=[wire_id + ("+1" if upgraded else "")], character=character),
            character=character,
        )
        before = _wire(env)
        card = before["deck"]["hand"][0]
        source = _source(
            "engine_execution",
            path,
            f"显式{VERSION}单卡独立战斗，升级={upgraded}，无遗物/状态/其他手牌，本回合未弃牌；state_to_dict读取实例，随后合法打出。",
        )
        scope = "无遗物、无增减益、无其他手牌、本回合未弃牌的独立战斗；描述伤害为此基准条件的牌面值。"
        record["facts"].append(
            _fact("flags", "实例关键词", card.get("flags", []), source, variant=variant)
        )
        for key, label in (
            ("base_cost", "牌面能量费用"),
            ("base_damage", "伤害计算基础值"),
        ):
            record["facts"].append(
                _fact(key, label, card[key], source, variant=variant, scope=scope)
            )
        action = next(a for a in env.legal_actions() if a["action"] == "play_card")
        env.step(action)
        after = _wire(env)
        variables: dict[str, Any] = {"Damage": card["base_damage"]}
        if id_ in ("MEMENTO_MORI", "PRECISE_CUT"):
            variables["CalculatedDamage"] = card["calculated_value"]
            variables["CalculationBase"] = card["base_damage"]
            if id_ == "MEMENTO_MORI":
                text = _production(path)
                m = re.search(
                    r"let extra: i32 = if card.upgraded \{ (\d+) \} else \{ (\d+) \}",
                    text,
                )
                if m is None:
                    raise ValueError("Memento Mori公式发生变化")
                extra = int(m[1 if upgraded else 2])
                extra_source = _source(
                    "engine_source",
                    path,
                    "v0.111.0 preview的每次弃牌系数；v0.113分支不生效。静态读取。",
                    m[0],
                )
                label = "本回合每弃一张牌增加的伤害"
            else:
                extra, extra_source = _literal(
                    path, r"\.saturating_sub\((\d+)_i32\.saturating_mul\(hand_count\)\)"
                )
                label = "每张其他手牌降低的伤害"
            variables["ExtraDamage"] = extra
            record["facts"].extend(
                [
                    _fact(
                        "calculated_damage",
                        "基准条件下的牌面伤害",
                        card["calculated_value"],
                        source,
                        variant=variant,
                        scope=scope,
                    ),
                    _fact("extra_damage", label, extra, extra_source, variant=variant),
                ]
            )
        if id_ == "REAVE":
            souls = [c for c in _all_cards(after) if c["id"] == "SOUL"]
            variables["Cards"] = len(souls)
            record["facts"].append(
                _fact(
                    "generated_souls",
                    "生成的灵魂数量及升级状态",
                    {"count": len(souls), "upgraded": [c["upgraded"] for c in souls]},
                    source,
                    variant=variant,
                    scope="攻击未结束战斗。",
                )
            )
        if id_ == "ANGER":
            copies = sum(c["id"] == "ANGER" for c in _all_cards(after)) - 1
            record["facts"].append(
                _fact(
                    "generated_copies",
                    "生成的自身复制张数",
                    copies,
                    source,
                    variant=variant,
                    scope="攻击未结束战斗。",
                )
            )
        if id_ == "ECHO_FORM":
            variables["EchoForm"] = _powers(after["player"])["ECHO_FORM"]
            record["facts"].append(
                _fact(
                    "echo_form",
                    "获得的回响形态层数",
                    variables["EchoForm"],
                    source,
                    variant=variant,
                )
            )
        if id_ != "ECHO_FORM":
            actual = before["encounter"][0]["hp"] - after["encounter"][0]["hp"]
            record["facts"].append(
                _fact(
                    "executed_damage",
                    "基准条件下实际造成的伤害",
                    actual,
                    source,
                    variant=variant,
                    scope=scope,
                )
            )
            expected = variables.get("CalculatedDamage", card["base_damage"])
            if actual != expected:
                raise ValueError(f"牌面与实际伤害不符：{id_} {variant}")
        rendered = _render(row, variables, upgraded=upgraded)
        for lang, pair in descriptions.items():
            pair[variant] = rendered[lang]
    record["descriptions"] = descriptions
    record["description_scope"] = (
        "由引擎实例与生产代码变量重渲染；CalculatedDamage使用无其他手牌且本回合未弃牌的基准值。"
    )


def _relic_facts(record: Record, row: Record) -> None:
    id_ = row["id"]
    path = f"{CORE}/relic_effects/{id_.lower()}.rs"
    definitions = {
        "BURNING_BLOOD": (
            r"state\.creature_heal\(uid, (\d+)\)",
            "heal",
            "胜利后基础治疗量",
            "Heal",
        ),
        "ANCHOR": (
            r"gain_block_player_unpowered\(state, (\d+)\)",
            "block",
            "战斗开始获得的格挡",
            "Block",
        ),
        "VAJRA": (
            r"apply_power_to_creature\(state, uid, PowerKind::Strength, (\d+)\)",
            "strength",
            "战斗开始获得的力量",
            "Strength",
        ),
        "BAG_OF_PREPARATION": (
            r"current_draw \+ (\d+)",
            "extra_draw",
            "第一回合额外抽牌数",
            "Cards",
        ),
    }
    variables = {}
    if id_ in definitions:
        pattern, key, label, variable = definitions[id_]
        value, source = _literal(path, pattern)
        record["facts"].append(
            _fact(key, label, value, source, scope="未受其他机制修正的基础数值。")
        )
        variables[variable] = value
        # 模板变量采用游戏命名，不能回退DB成品描述。
        if id_ == "VAJRA":
            variables["StrengthPower"] = value
    else:
        text = _production(path)
        if (
            "[pool1, pool2, pool3, hand]" not in text
            or "card.set_to_free_this_turn();" not in text
        ):
            raise ValueError("干瘪之手候选机制发生变化")
        source = _source(
            "engine_source",
            path,
            "静态读取四级候选池顺序及本回合免费修饰。",
            "[pool1, pool2, pool3, hand]",
        )
        record["facts"].append(
            _fact(
                "candidate_pools",
                "随机选择时依次检查的候选池",
                ["基础费为正且当前仍收费", "当前仍收费", "基础费为正", "全部手牌"],
                source,
                scope="收费包含能量或星星；X费不进基础费为正池，可由全部手牌池兜底。",
            )
        )
        record["facts"].append(
            _fact(
                "free_duration",
                "免费修饰的持续条件",
                "本回合或直到该牌打出；仍经过全局费用修正",
                source,
            )
        )
    record["descriptions"] = _render(row, variables)


def _potion_facts(record: Record, row: Record) -> None:
    id_ = row["id"]
    path = f"{CONTENT}/potions/dispatch/{id_.lower()}.rs"
    env = _owner(_scenario(potions=[id_]))
    before = _wire(env)
    env.step(next(a for a in env.legal_actions() if a["action"] == "drink_potion"))
    after = _wire(env)
    source = _source(
        "engine_execution",
        path,
        f"显式{VERSION}，无遗物/状态/格挡的Nibbit战斗中合法饮用；比较实际状态变化。",
    )
    variables = {}
    if id_ == "FIRE_POTION":
        value = before["encounter"][0]["hp"] - after["encounter"][0]["hp"]
        key, label, variable = "damage", "对无格挡敌人造成的伤害", "Damage"
    elif id_ == "BLOCK_POTION":
        value = after["player"]["block"] - before["player"]["block"]
        key, label, variable = "block", "获得的格挡", "Block"
    else:
        power = "DEXTERITY" if id_ == "DEXTERITY_POTION" else "STRENGTH"
        value = _powers(after["player"]).get(power, 0) - _powers(before["player"]).get(
            power, 0
        )
        key, label, variable = (
            power.lower(),
            "获得的敏捷" if power == "DEXTERITY" else "获得的力量",
            "DexterityPower" if power == "DEXTERITY" else "StrengthPower",
        )
    variables[variable] = value
    record["facts"].append(
        _fact(key, label, value, source, scope="无额外遗物和增减益的基础效果。")
    )
    if id_ == "FLEX_POTION":
        _end_turn(env)
        remaining = _powers(_wire(env)["player"]).get("STRENGTH", 0)
        record["facts"].append(
            _fact(
                "strength_after_turn",
                "本回合结束后剩余的力量",
                remaining,
                source,
                scope="饮用前力量为零，期间无其他力量变动；合法结束回合。",
            )
        )
    record["descriptions"] = _render(row, variables)


def _hp_bounds(kind: str, ascension: int) -> tuple[int, int, Record]:
    """仅支持本批五种HpRoll::Range和ToughEnemies分支；不eval Rust。"""
    path = f"{CORE}/monsters.rs"
    text = _production(path)
    base = text.split("fn hp_roll(self, ascension: u8) -> HpRoll {", 1)[1].split(
        "fn hp_roll_for(", 1
    )[0]
    override = text.split("fn hp_roll_for(", 1)[1].split("self.hp_roll(ascension)", 1)[
        0
    ]
    if f"MonsterKind::{kind}" in override:
        raise ValueError(f"本批HP解析器不支持版本覆盖：{kind}")
    match = re.search(
        rf"MonsterKind::{kind}\s*=>\s*(HpRoll::Range\(.*?)\),\s*(?=MonsterKind::|\}})",
        base,
        re.DOTALL,
    )
    if match is None:
        raise ValueError(f"未知HP表达式：{kind}")
    expr = match[1] + ")"
    threshold, _ = _literal(f"{CORE}/ascension.rs", r"ToughEnemies = (\d+)")

    def choose(m: re.Match[str]) -> str:
        return m[1] if ascension >= threshold else m[2]

    expr = re.sub(
        r"get_value_if_ascension\(\s*ascension,\s*ToughEnemies,\s*(\d+),\s*(\d+)\s*\)",
        choose,
        expr,
    )
    parsed = re.fullmatch(r"HpRoll::Range\(\s*(\d+),\s*(\d+),?\s*\)", expr)
    if parsed is None:
        raise ValueError(f"未知HP语法：{expr}")
    source = _source(
        "engine_source",
        path,
        "受限求值hp_roll的闭区间端点及A8阈值；核对hp_roll_for无本物种v0.111覆盖；范围来自源码而非抽样极值。",
        f"MonsterKind::{kind} => HpRoll::Range(",
    )
    return int(parsed[1]), int(parsed[2]), source


def _power_label(power: str) -> str:
    return {
        "STRENGTH": "力量",
        "DEXTERITY": "敏捷",
        "SHRINK": "缩小",
        "ASLEEP": "沉睡",
        "PLATING": "覆甲",
        "ARTIFACT": "人工制品",
        "WITHERING_PRESENCE": "凋萎存在",
    }.get(power, power)


def _append_move_values(
    record: Record,
    row: Record,
    move: str,
    values: Record,
    source: Record,
    ascension: int,
    scope: str,
) -> None:
    names = {m["id"]: m["name"]["zhs"] for m in row.get("moves", [])}
    db_move = {"SHRINK": "SHRINKER"}.get(move, move.removesuffix("_MOVE"))
    title = names.get(db_move, _official_move("LAGAVULIN_MATRIARCH.WAKE_UP") if move == "WAKE_UP_MOVE" else move)
    title = f"{title}（{move}）" if title != move else move
    labels = {
        "damage_per_hit": "每段基础伤害",
        "hits": "攻击段数",
        "block_gain": "招式本身增加的格挡",
        "generated_wither": "生成的凋萎张数",
        "intent": "意图类型",
    }
    for key, label in labels.items():
        if key not in values or (key == "generated_wither" and not values[key]):
            continue
        record["facts"].append(
            _fact(
                f"move.{move}.{key}",
                f"{title}的{label}",
                values[key],
                source,
                ascension=ascension,
                scope=scope,
                question_type="monster_move",
            )
        )
    for field, owner in (
        ("self_power_changes", "自身"),
        ("player_power_changes", "玩家"),
    ):
        for power, delta in sorted(values.get(field, {}).items()):
            label = f"{title}回合内{owner}{_power_label(power)}的层数变化"
            record["facts"].append(
                _fact(
                    f"move.{move}.{field}.{power}",
                    label,
                    delta,
                    source,
                    ascension=ascension,
                    scope=scope + "层数变化包含本回合固有能力递减。",
                    question_type="monster_move",
                )
            )


def _monster_facts(record: Record, row: Record) -> None:
    id_ = row["id"]
    kind, _, filename, required_moves = MONSTERS[id_]
    path = f"{CONTENT}/monsters/{filename}"
    for ascension in range(11):
        lo, hi, hp_source = _hp_bounds(kind, ascension)
        env = _owner(_scenario(id_, ascension), ascension)
        born = _wire(env)["encounter"][0]
        if not lo <= born["max_hp"] <= hi:
            raise ValueError(f"出生HP与源码区间不符：{id_} A{ascension}")
        for power, amount in sorted(_powers(born).items()):
            record["facts"].append(
                _fact(
                    f"initial_power.{power}",
                    f"出生时{_power_label(power)}的层数",
                    amount,
                    _source(
                        "engine_execution",
                        f"{CORE}/monsters.rs",
                        "显式v0.111.0指定物种/进阶的单人场景，读取实际出生powers。",
                    ),
                    ascension=ascension,
                )
            )
        for key, label, value in (
            ("hp_min", "初始生命下限", lo),
            ("hp_max", "初始生命上限", hi),
        ):
            record["facts"].append(
                _fact(
                    key,
                    label,
                    value,
                    hp_source,
                    ascension=ascension,
                    scope="单人独立生成的物种初始HP闭区间模板。",
                )
            )
        seen = set()
        for turn in range(1, 10):
            before = _wire(env)
            enemy = before["encounter"][0]
            move = enemy["move_state"]
            cs = env.combat_state()
            assert cs is not None
            intents = cs.telegraph()[0]
            _end_turn(env)
            after = _wire(env)
            if move in seen:
                continue
            seen.add(move)
            e2 = after["encounter"][0]
            attacks = [i for i in intents if i["kind"] in ("Attack", "MultiAttack")]
            powers_before, powers_after = _powers(enemy), _powers(e2)
            player_before, player_after = (
                _powers(before["player"]),
                _powers(after["player"]),
            )
            has_defend = any(i["kind"] == "Defend" for i in intents)
            if has_defend and (enemy["block"] != 0 or powers_before.get("PLATING", 0)):
                raise ValueError(f"行动格挡测量夹具存在旧格挡或覆甲：{id_} {move}")
            effect: Record = {
                "damage_per_hit": attacks[0]["amount"] if attacks else 0,
                "hits": attacks[0].get("times", 1) if attacks else 0,
                "strength_before": powers_before.get("STRENGTH", 0),
                "actual_player_hp_loss": before["player"]["hp"] - after["player"]["hp"],
                "block_after_action": e2["block"],
                # 本批三种带Defend的自然动作执行时均无Plating或旧格挡；
                # SLEEP的12格挡来自固有Plating，独立保留在行动后存量。
                "block_gain": e2["block"] if has_defend else 0,
                "self_power_changes": {
                    k: powers_after.get(k, 0) - powers_before.get(k, 0)
                    for k in powers_before.keys() | powers_after.keys()
                    if powers_after.get(k, 0) != powers_before.get(k, 0)
                },
                "player_power_changes": {
                    k: player_after.get(k, 0) - player_before.get(k, 0)
                    for k in player_before.keys() | player_after.keys()
                    if player_after.get(k, 0) != player_before.get(k, 0)
                },
                "generated_wither": sum(c["id"] == "WITHER" for c in _all_cards(after))
                - sum(c["id"] == "WITHER" for c in _all_cards(before)),
                "wither_upgraded_after": [
                    c.get("upgraded", False)
                    for c in _all_cards(after)
                    if c["id"] == "WITHER"
                ],
            }
            expected_loss = (
                effect["damage_per_hit"] + effect["strength_before"]
            ) * effect["hits"]
            if effect["actual_player_hp_loss"] != expected_loss:
                raise ValueError(
                    f"基础伤害/力量/段数与实际掉血不符：{id_} {move} A{ascension}"
                )
            source = _source(
                "engine_execution",
                path,
                f"显式{VERSION} A{ascension}独立战斗，单只{kind}，五张防御但不打牌；合法end_turn自然推进到首次{move}（第{turn}次敌方行动）。原始伤害读取完整telegraph.amount，非effective_amount；其余为实际状态差值/行动后状态。",
            )
            scope = f"单只敌人自然入场后首次使用{move}，玩家只结束回合；基础伤害与力量分别列出。"
            if has_defend:
                source["detail"] += (
                    "招式执行前敌人格挡为零且没有覆甲，行动后格挡即本招式增加量。"
                )
            else:
                source["detail"] += (
                    "本批无Defend意图的招式本体不加格挡；SLEEP后的覆甲格挡单列在执行审计。"
                )
            record.setdefault("move_execution_audit", []).append(
                {"move": move, "ascension": ascension, "turn": turn, **effect}
            )
            _append_move_values(record, row, move, effect, source, ascension, scope)
            if required_moves <= seen:
                break
        if seen != required_moves:
            raise ValueError(f"未覆盖预期自然动作：{id_}: {seen} != {required_moves}")
    if id_ == "LAGAVULIN_MATRIARCH":
        # 受伤后醒来的特殊招不在不出牌自然轨迹中；明确标记源码而非执行。
        text = _production(path)
        needle = 'mv("WAKE_UP_MOVE", smallvec![Intent::Stun], "SLASH")'
        if needle not in text:
            raise ValueError("唤醒动作定义发生变化")
        for ascension in range(11):
            _append_move_values(
                record,
                row,
                "WAKE_UP_MOVE",
                {"damage_per_hit": 0, "hits": 0, "block_gain": 0, "intent": "Stun"},
                _source(
                    "engine_source",
                    path,
                    "静态读取mv构造的Stun意图；受伤后醒来的分支未执行。",
                    needle,
                ),
                ascension,
                "被未格挡伤害唤醒后强制的眩晕动作。",
            )
    # 敌人的双语描述说明本次数据口径。
    record["descriptions"] = {
        "zhs": "单人初次生成生命范围与首次自然行动数值；完整数值按进阶列于facts。",
        "eng": "Single-player initial HP bounds and first-occurrence move values, indexed by ascension in facts.",
    }
    record["description_kind"] = "scope_summary"


def sample_facts() -> list[Record]:
    """返回固定20实体；每次重新执行CPU夹具，不依赖其他knowledge模块。"""
    records = []
    engine_build = sts2_rs.build_info()
    # 自然轨迹和静态表只覆盖此批名单；不展开全量实体或行为转移题。
    for category, ids in SAMPLE_IDS.items():
        db_path = ROOT / "gamedb" / VERSION / f"{category}.json"
        rows = {row["id"]: row for row in json.loads(db_path.read_text())}
        for id_ in ids:
            row = rows[id_]
            record = {
                "category": category,
                "id": id_,
                "name_zh": row["name"]["zhs"],
                "name_en": row["name"]["eng"],
                "character": row.get("character", row.get("pool", "shared")),
                "rarity": row.get("rarity"),
                "type": row.get("type"),
                "target": row.get("target"),
                "game_version": VERSION,
                "facts": [],
                "engine_build": engine_build,
                "metadata_source": {
                    "kind": "database_metadata",
                    "path": str(db_path.relative_to(ROOT)),
                    "detail": "仅用于身份、分类与双语模板；数值不取DB vars/desc/hp。",
                },
            }
            {
                "cards": _card_facts,
                "relics": _relic_facts,
                "potions": _potion_facts,
                "monsters": _monster_facts,
            }[category](record, row)
            records.append(record)
    return records


def _official_move(key: str) -> str:
    """招式官方中文名（直接读术语表，不依赖其他知识模块）。"""
    terms = json.loads((ROOT / "gamedb/v0.111.0/terms.json").read_text(encoding="utf-8"))["terms"]
    return next(r["zhs"] for r in terms if r["category"] == "monster_move" and r["id"] == key)
