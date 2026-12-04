"""v0.111.0正常构造的成组应用题与四项公共规则补缺。

只复用lean_checks的正常工厂、合法动作选择和只读观察；金标准来自实际
HP差、格挡差或剩余能量。公式只用于独立核查，绝不写入引擎状态。
运行 ``uv run python -m datagen.knowledge.diverse_applications`` 写出预览。
"""

from __future__ import annotations

from release_config import path as release_path

import copy
import json
from itertools import islice
from pathlib import Path
from typing import Any

from datagen.knowledge import lean_checks as lean
from datagen.knowledge import terminology as T

Record = dict[str, Any]
VERSION = lean.VERSION
CRATES = "third_party/spire-mentor/sts2-rs/crates/"
CONTENT = CRATES + "sts2-content/src/"
HOOKS = CRATES + "sts2-core/src/hooks.rs"
PREVIEW = release_path('DIVERSE_APPLICATIONS_DATA_KNOWLEDGE_V0_DIVERSE_PREVIEW', 'data/knowledge/v0/diverse/preview')
CARD_PATHS = {
    "MEMENTO_MORI": CONTENT + "cards/silent/memento_mori.rs",
    "PRECISE_CUT": CONTENT + "cards/silent/precise_cut.rs",
    "REAVE": CONTENT + "cards/necrobinder/reave.rs",
    "ANGER": CONTENT + "cards/ironclad/anger.rs",
    "ECHO_FORM": CONTENT + "cards/defect/echo_form.rs",
}
NAMES = {
    "MEMENTO_MORI": "铭记死亡",
    "PRECISE_CUT": "精确切击",
    "REAVE": "剥夺",
    "ANGER": "愤怒",
    "ECHO_FORM": "回响形态",
}


class _Fixture:
    def __init__(self, **scenario: Any) -> None:
        self.scenario = {"seed": 20, "game_version": VERSION, **scenario}
        seed = self.scenario["seed"]
        if type(seed) is not int or seed < 20:
            raise ValueError("知识夹具种子必须≥20，避开评测种子")
        self.cs = lean._scenario(self.scenario)
        self.events: list[Record] = []
        self.snapshots = [lean._wire(self.cs)]

    def step(self, op: str, **values: Any) -> None:
        requested = {"op": op, **values}
        action = lean._action(self.cs, requested)
        if action not in self.cs.legal_actions():
            raise AssertionError("必须提交当前合法动作")
        self.cs.apply(action)
        self.events.append(
            {"operation": "action", "action": copy.deepcopy(action), "step": requested}
        )
        self.snapshots.append(lean._wire(self.cs))

    def value(self, path: str, **selector: Any) -> int:
        return int(lean._observe(self.snapshots[-1], {"path": path, **selector}))

    def source(self, path: str, start: int, measurement: Record) -> Record:
        before = lean._observe(self.snapshots[start], measurement)
        after = lean._observe(self.snapshots[-1], measurement)
        return {
            "kind": "engine_execution",
            "path": path,
            "detail": "显式v0.111.0正常工厂构造；全部前提由遗物、药水、原生卡牌和合法动作产生；只读最终状态。",
            "fixture": {
                "game_version": VERSION,
                "scenario": copy.deepcopy(self.scenario),
                "events": copy.deepcopy(self.events),
                "measurement": copy.deepcopy(measurement),
                "start_after_events": start,
                "observed_before": before,
                "observed_after": after,
                "engine_build": lean.ENGINE.build_info(),
            },
        }


def replay_fixture(fixture: Record) -> int:
    """从正常工厂独立重放source.fixture，同时校验记录的合法动作与观测。"""
    f = _Fixture(**fixture["scenario"])
    for event in fixture["events"]:
        if event["operation"] != "action":
            raise ValueError("夹具只能包含合法动作")
        f.step(**event["step"])
        if f.events[-1]["action"] != event["action"]:
            raise AssertionError("重放合法动作不一致")
    source = f.source("", fixture["start_after_events"], fixture["measurement"])
    actual = source["fixture"]
    for key in ("observed_before", "observed_after", "game_version"):
        if actual[key] != fixture[key]:
            raise AssertionError(f"重放观测不一致：{key}")
    verification = fixture.get("verification", {})
    if verification.get("kind") == "block_absorption":
        before = f.snapshots[fixture["start_after_events"]]
        hp_path, block_path = verification["hp_path"], verification["block_path"]
        hp_before = int(lean._observe(before, {"path": hp_path}))
        block_before = int(lean._observe(before, {"path": block_path}))
        hp_after, block_after = f.value(hp_path), f.value(block_path)
        damage = hp_before - hp_after + block_before - block_after
        observed = {
            "hp_before": hp_before,
            "hp_after": hp_after,
            "block_before": block_before,
            "block_after": block_after,
            "clone_hp_after": hp_after,
            "clone_block_after": block_after,
            "damage_from_hp_and_block_loss": damage,
            "independent_damage": damage,
            "formula_hp_loss": max(0, damage - block_before),
        }
        for key, value in observed.items():
            if verification[key] != value:
                raise AssertionError(f"重放格挡观测不一致：{key}")
    return _measured(actual)


def _measured(fixture: Record) -> int:
    before, after = fixture["observed_before"], fixture["observed_after"]
    measure = fixture["measurement"]["measure"]
    if measure == "loss":
        return int(before - after)
    if measure == "delta":
        return int(after - before)
    if measure == "value":
        return int(after)
    raise ValueError(measure)


def _case(
    f: _Fixture,
    entity: str,
    split: str,
    variant: str,
    question: str,
    explanation: str,
    expected: int,
    start: int,
    parameters: Record,
    *,
    path: str = "enemy_hp",
    measure: str = "loss",
) -> Record:
    measurement = {
        "path": path,
        "measure": measure,
        "kind": {
            "enemy_hp": "enemy_hp_loss",
            "energy": "player_energy",
            "block": "player_block",
            "hp": "player_hp_loss",
        }[path],
    }
    source = f.source(CARD_PATHS.get(entity, HOOKS), start, measurement)
    answer = _measured(source["fixture"])
    if answer != expected:
        raise AssertionError(
            f"{entity}/{variant}：执行值{answer}与独立核查{expected}不符"
        )
    source["fixture"]["formula_check"] = explanation
    return {
        "id": f"cards.{entity}.{split}.{variant}",
        "entity_id": entity,
        "category": "cards",
        "question": question,
        "answer": answer,
        "answer_text": f"{explanation}所以结果为{answer}点。",
        "split": split,
        "parameters": copy.deepcopy(parameters),
        "upgraded": parameters.get("upgraded", False),
        "source": source,
    }


def _memento() -> list[Record]:
    rows = []
    for split, counts in (("train", (0, 1, 3)), ("exam", (2,))):
        for n in counts:
            for upgraded in (False, True):
                f = _Fixture(
                    character="Silent",
                    deck=["MEMENTO_MORI" + ("+1" if upgraded else "")]
                    + ["PREPARED"] * n
                    + ["ANGER"] * n,
                    relics=["RING_OF_THE_SNAKE", "BAG_OF_PREPARATION"],
                )
                for _ in range(n):
                    f.step("play", card="PREPARED")
                    f.step("choose", card="ANGER")
                base, increment = (11, 5) if upgraded else (9, 4)
                start = len(f.events)
                f.step("play", card="MEMENTO_MORI")
                rows.append(
                    _case(
                        f,
                        "MEMENTO_MORI",
                        split,
                        f"discard{n}.u{int(upgraded)}",
                        f"本回合已通过{T.card_name('PREPARED')}丢弃{n}张牌，打出{'升级后的' if upgraded else '未升级的'}铭记死亡，目标无格挡、双方无伤害修正。目标失去多少生命？",
                        f"{base}＋{increment}×{n}＝{base + increment * n}。",
                        base + increment * n,
                        start,
                        {"discarded": n, "upgraded": upgraded},
                    )
                )
    return rows


def _precise() -> list[Record]:
    rows = []
    for split, counts in (("train", (0, 3, 8)), ("exam", (2,))):
        for n in counts:
            for upgraded in (False, True):
                strength = 5 if n == 8 else 0
                f = _Fixture(
                    character="Silent",
                    deck=["PRECISE_CUT" + ("+1" if upgraded else "")] + ["ANGER"] * n,
                    relics=["RING_OF_THE_SNAKE", "BAG_OF_PREPARATION"],
                    potions=["FLEX_POTION"] if strength else [],
                )
                if strength:
                    f.step("drink", slot=0)
                assert f.value("hand_count") == n + 1
                assert f.value("player_power", power="STRENGTH") == strength
                start = len(f.events)
                f.step("play", card="PRECISE_CUT")
                base = 16 if upgraded else 13
                signed = base - 2 * n
                expected = max(0, signed + strength)
                rows.append(
                    _case(
                        f,
                        "PRECISE_CUT",
                        split,
                        f"hand{n}.u{int(upgraded)}",
                        f"{'升级后的' if upgraded else '未升级的'}精确切击旁还有{n}张手牌，你有{strength}点力量。目标无格挡，无其他修正；这次实际伤害是多少？",
                        f"先算{base}－2×{n}＝{signed}，保留负值，再加力量{strength}；最后伤害最低为0，得到{expected}。",
                        expected,
                        start,
                        {
                            "other_hand_cards": n,
                            "strength": strength,
                            "signed_base": signed,
                            "upgraded": upgraded,
                        },
                    )
                )
    return rows


def _strength_setup(strength: int) -> tuple[list[str], list[str]]:
    # 永久力量在需要等待诅咒的回合之后喝入；Flex仅用于同回合的大手牌题。
    relics = ["VAJRA"] if strength % 2 else []
    return relics, ["STRENGTH_POTION"] * (strength // 2)


def _attack_fixture(
    entity: str, upgraded: bool, strength: int, weak: bool, vulnerable: bool
) -> _Fixture:
    relics, potions = _strength_setup(strength)
    if weak:
        relics.append("RUNIC_PYRAMID")
    if vulnerable:
        potions.append("VULNERABLE_POTION")
    f = _Fixture(
        character="Necrobinder" if entity == "REAVE" else "Ironclad",
        deck=[entity + ("+1" if upgraded else "")] + (["DOUBT"] if weak else []),
        relics=relics,
        potions=potions,
        potion_slots=max(3, len(potions)),
    )
    if weak:
        f.step("end_turn")
    for _ in potions:
        f.step("drink", slot=0)
    assert f.value("player_power", power="STRENGTH") == strength
    assert bool(f.value("player_power", power="WEAK")) == weak
    assert bool(f.value("enemy_power", power="VULNERABLE")) == vulnerable
    assert f.value("enemy_block") == 0
    return f


def _attacks() -> list[Record]:
    rows = []
    for entity, bases in (("REAVE", (10, 13)), ("ANGER", (6, 8))):
        conditions = [
            ("train", 0, False, False),
            ("train", 1, False, False),
            ("train", 3, False, True),
            ("exam", 6, True, True),
        ]
        for split, strength, weak, vulnerable in conditions:
            for upgraded in (False, True):
                f = _attack_fixture(entity, upgraded, strength, weak, vulnerable)
                start = len(f.events)
                f.step("play", card=entity)
                base = bases[int(upgraded)]
                num = (base + strength) * (3 if weak else 1) * (3 if vulnerable else 1)
                den = (4 if weak else 1) * (2 if vulnerable else 1)
                expected = num // den
                rows.append(
                    _case(
                        f,
                        entity,
                        split,
                        f"s{strength}.w{int(weak)}.v{int(vulnerable)}.u{int(upgraded)}",
                        f"打出{'升级后的' if upgraded else '未升级的'}{NAMES[entity]}；你有{strength}点力量，{'有' if weak else '没有'}虚弱，目标{'有' if vulnerable else '没有'}易伤且无格挡。目标失去多少生命？",
                        f"先加力量，再合乘全部倍率，最后一次向下取整：向下取整(({base}＋{strength})×{'0.75' if weak else '1'}×{'1.5' if vulnerable else '1'})＝{expected}。",
                        expected,
                        start,
                        {
                            "base_damage": base,
                            "strength": strength,
                            "weak": weak,
                            "vulnerable": vulnerable,
                            "upgraded": upgraded,
                        },
                    )
                )
    return rows


def _echo() -> list[Record]:
    rows = []
    for energy in range(3, 11):
        for upgraded in (False, True):
            lantern = energy % 2 == 0
            potion_count = (energy - 3 - int(lantern)) // 2
            f = _Fixture(
                character="Defect",
                deck=["ECHO_FORM" + ("+1" if upgraded else "")],
                relics=["LANTERN"] if lantern else [],
                potions=["ENERGY_POTION"] * potion_count,
                potion_slots=max(3, potion_count),
            )
            for _ in range(potion_count):
                f.step("drink", slot=0)
            assert f.value("energy") == energy
            start = len(f.events)
            f.step("play", card="ECHO_FORM")
            assert f.value("player_power", power="ECHO_FORM") == 1
            rows.append(
                _case(
                    f,
                    "ECHO_FORM",
                    "train" if energy <= 8 else "exam",
                    f"energy{energy}.u{int(upgraded)}",
                    f"你当前有{energy}点能量，打出{'升级后的' if upgraded else '未升级的'}回响形态，没有其他费用修正。结算后剩余多少能量？",
                    f"{energy}－3＝{energy - 3}。基版与升级版都消耗3能量、获得1层回响形态；升级只移除虚无。",
                    energy - 3,
                    start,
                    {
                        "initial_energy": energy,
                        "lantern": lantern,
                        "energy_potions": potion_count,
                        "upgraded": upgraded,
                    },
                    path="energy",
                    measure="value",
                )
            )
    return rows


def application_cases() -> list[Record]:
    """五卡36道训练例、12道独立条件exam；回响每个能量均升级配对。"""
    return _memento() + _precise() + _attacks() + _echo()


def _absorption_case(
    f: _Fixture,
    split: str,
    direction: str,
    damage: int,
    step: Record,
    parameters: Record,
) -> Record:
    """同一合法动作分别在clone和原局执行，读取HP/格挡差再核对公式。"""
    hp_path = "hp" if direction == "enemy_to_player" else "enemy_hp"
    block_path = "block" if direction == "enemy_to_player" else "enemy_block"
    hp_before, block_before = f.value(hp_path), f.value(block_path)
    if hp_before <= damage:
        raise AssertionError("格挡例不能混入击杀或过量伤害")
    start = len(f.events)
    clone = f.cs.clone()
    action = lean._action(clone, step)
    if action not in clone.legal_actions():
        raise AssertionError("clone也必须执行当前合法动作")
    clone.apply(action)
    clone_wire = lean._wire(clone)
    clone_hp = int(lean._observe(clone_wire, {"path": hp_path}))
    clone_block = int(lean._observe(clone_wire, {"path": block_path}))
    f.step(**step)
    hp_after, block_after = f.value(hp_path), f.value(block_path)
    if (hp_after, block_after) != (clone_hp, clone_block):
        raise AssertionError("clone和原局实际HP/格挡不一致")
    hp_loss = hp_before - hp_after
    block_loss = block_before - block_after
    native_damage = hp_loss + block_loss
    expected = max(0, damage - block_before)
    if (
        native_damage != damage
        or hp_loss != expected
        or block_after != max(0, block_before - damage)
    ):
        raise AssertionError("原生HP/格挡差与独立伤害、吸收公式不符")
    entity, category, subject = {
        "enemy_to_player": ("NIBBIT", "monsters", "敌人对你进行一次攻击"),
        "card_to_enemy": ("ANGER", "cards", "你打出愤怒攻击敌人"),
        "potion_to_enemy": ("FIRE_POTION", "potions", "你对敌人使用火焰药水"),
    }[direction]
    target = "你" if direction == "enemy_to_player" else "目标敌人"
    row = _case(
        f,
        entity,
        split,
        f"block_absorption.{direction}.d{damage}.b{block_before}",
        f"{subject}，格挡吸收前的伤害为{damage}点，{target}当前有{hp_before}点生命、{block_before}点格挡。"
        "没有其他减伤、失去生命或治疗效果；只计算这一次伤害。"
        f"{target}实际失去多少生命？",
        f"max(0, {damage}－{block_before})＝{expected}。先由格挡吸收伤害，剩余部分才扣除生命。",
        expected,
        start,
        {
            **parameters,
            "direction": direction,
            "damage_before_block": native_damage,
            "block_before": block_before,
            "hp_before": hp_before,
            "hp_loss": hp_loss,
        },
        path=hp_path,
    )
    row["id"] = row["id"].replace("cards.", f"{category}.", 1)
    row["category"] = category
    if direction == "potion_to_enemy":
        row["source"]["path"] = CONTENT + "potions/dispatch/fire_potion.rs"
    row["source"]["fixture"]["verification"] = {
        "kind": "block_absorption",
        "hp_path": hp_path,
        "block_path": block_path,
        "hp_before": hp_before,
        "hp_after": hp_after,
        "block_before": block_before,
        "block_after": block_after,
        "clone_hp_after": clone_hp,
        "clone_block_after": clone_block,
        "damage_from_hp_and_block_loss": native_damage,
        "independent_damage": damage,
        "formula_hp_loss": expected,
    }
    return row


def _blocked_enemy_fixture(
    *, ascension: int, trim_cards: tuple[str, ...], target_card: str | None, wait: bool
) -> _Fixture:
    f = _Fixture(
        monsters=["TUNNELER"],
        ascension=ascension,
        deck=[c.removesuffix("+0") for c in trim_cards]
        + ([target_card.removesuffix("+0")] if target_card else ["ANGER"]),
        relics=["RUNIC_PYRAMID"],
        potions=[] if target_card else ["FIRE_POTION"],
    )
    if wait:
        f.step("end_turn")
        f.step("end_turn")
        # 格挡由敌人的正常钻地行动产生；不修改任何状态。
        assert f.value("enemy_block") == (37 if ascension >= 8 else 32)
    for card in trim_cards:
        f.step("play", card=card)
    return f


def block_absorption_cases() -> list[Record]:
    """独立24例（训练/考试各12），不改变application_cases的五卡范围。

    每个方向训练均覆盖0格挡、格挡小于/等于/大于伤害；考试数值独立。
    敌攻题用原生壁垒保留剩余格挡，以便将吸收量与回合清空格挡区分。
    """
    rows = []
    for split, ascension, setups in (
        (
            "train",
            0,
            (
                (),
                ("DEFEND_IRONCLAD+0",),
                ("BLOCK_POTION",),
                ("BLOCK_POTION", "BLOCK_POTION"),
            ),
        ),
        (
            "exam",
            10,
            (
                (),
                ("DEFEND_IRONCLAD+1",),
                ("DEFEND_IRONCLAD+0", "DEFEND_IRONCLAD+1"),
                ("DEFEND_IRONCLAD+1", "DEFEND_IRONCLAD+1"),
            ),
        ),
    ):
        for setup in setups:
            cards = [c for c in setup if c != "BLOCK_POTION"]
            potions = [c for c in setup if c == "BLOCK_POTION"]
            f = _Fixture(
                monsters=["NIBBIT"],
                ascension=ascension,
                deck=["BARRICADE+1", *(c.removesuffix("+0") for c in cards)],
                relics=["LANTERN"],
                potions=potions,
            )
            f.step("play", card="BARRICADE")
            for card in cards:
                f.step("play", card=card)
            for _ in potions:
                f.step("drink", slot=0)
            damage = 13 if ascension >= 9 else 12
            assert f.snapshots[-1]["encounter"][0]["intents"] == [
                {"amount": damage, "effective_amount": damage, "kind": "Attack"}
            ]
            rows.append(
                _absorption_case(
                    f,
                    split,
                    "enemy_to_player",
                    damage,
                    {"op": "end_turn"},
                    {"ascension": ascension, "block_setup": list(setup)},
                )
            )
    for split, upgraded, trims in (
        (
            "train",
            False,
            (
                None,
                ("ANGER+1",) * 3 + ("ANGER+0",),
                ("ANGER+1",) + ("ANGER+0",) * 3,
                ("ANGER+1",) * 3,
            ),
        ),
        (
            "exam",
            True,
            (
                None,
                ("ANGER+1",) * 2 + ("ANGER+0",) * 2,
                ("ANGER+1",) * 3,
                ("ANGER+1",) * 2 + ("ANGER+0",),
            ),
        ),
    ):
        for trim in trims:
            card = "ANGER+1" if upgraded else "ANGER+0"
            f = _blocked_enemy_fixture(
                ascension=0,
                trim_cards=trim or (),
                target_card=card,
                wait=trim is not None,
            )
            rows.append(
                _absorption_case(
                    f,
                    split,
                    "card_to_enemy",
                    8 if upgraded else 6,
                    {"op": "play", "card": card},
                    {
                        "ascension": 0,
                        "upgraded": upgraded,
                        "trim_cards": list(trim or ()),
                    },
                )
            )
    for split, ascension, trims in (
        (
            "train",
            0,
            (None, ("ANGER+1", "ANGER+0", "ANGER+0"), ("ANGER+0", "ANGER+0"), ()),
        ),
        (
            "exam",
            8,
            (
                ("ANGER+1",) * 3 + ("STRIKE_IRONCLAD+1",),
                ("ANGER+1",) * 3,
                ("ANGER+0", "ANGER+0"),
                (),
            ),
        ),
    ):
        for trim in trims:
            f = _blocked_enemy_fixture(
                ascension=ascension,
                trim_cards=trim or (),
                target_card=None,
                wait=trim is not None,
            )
            rows.append(
                _absorption_case(
                    f,
                    split,
                    "potion_to_enemy",
                    20,
                    {"op": "drink", "slot": 0},
                    {"ascension": ascension, "trim_cards": list(trim or ())},
                )
            )
    return rows


def memento_exhaust_exam_case() -> Record:
    """独立闭卷修订证据，不加入五卡列表或原三份cache。"""
    f = _Fixture(
        character="Silent", deck=["TRUE_GRIT+1", "DEFEND_IRONCLAD", "MEMENTO_MORI"]
    )
    initial_energy = f.value("energy")
    f.step("play", card="TRUE_GRIT")
    f.step("choose", card="DEFEND_IRONCLAD")
    before = f.snapshots[-1]
    memento = next(c for c in before["deck"]["hand"] if c["id"] == "MEMENTO_MORI")
    assert before["player"]["cards_exhausted_this_turn"] == 1
    assert [c["id"] for c in before["deck"]["exhaust_pile"]] == ["DEFEND_IRONCLAD"]
    assert before["encounter"][0]["block"] == 0
    assert before["encounter"][0]["hp"] > 9
    assert before["player"]["powers"] == before["encounter"][0]["powers"] == []
    # 绑定未导出cards_discarded_this_turn。由原生calculated_value=9及
    # v111生产公式9+4*n唯一确定n=0，再用实际HP差独立验证，不能把缺字段当0。
    calculated = memento["calculated_value"]
    assert calculated == 9
    start = len(f.events)
    f.step("play", card="MEMENTO_MORI")
    case = _case(
        f,
        "MEMENTO_MORI",
        "exam",
        "true_grit_exhaust",
        "本回合先打出升级后的坚毅，选择消耗一张防御，随后打出未升级铭记死亡。"
        "本回合只进行了以上动作；目标无格挡，双方无其他伤害修正。铭记死亡使目标失去多少生命？",
        "9＋4×0＝9。坚毅将防御消耗进入消耗堆，不增加本回合主动丢弃计数；"
        "打出的坚毅自身进入弃牌堆也不算主动丢弃。",
        9,
        start,
        {"upgraded": False, "discarded": 0, "exhausted": 1},
    )
    case["source"]["fixture"]["verification"] = {
        "construction": "actual_v111_native_build",
        "initial_energy": initial_energy,
        "energy_before_memento": before["player"]["energy"],
        "energy_after_memento": f.value("energy"),
        "true_grit_cost": f.snapshots[0]["player"]["energy"]
        - f.snapshots[1]["player"]["energy"],
        "memento_cost": memento["cost_override"],
        "exhausted_card": "DEFEND_IRONCLAD",
        "cards_exhausted_this_turn": before["player"]["cards_exhausted_this_turn"],
        "native_calculated_value": calculated,
        "cards_discarded_this_turn": 0,
        "discard_count_evidence": "绑定不直接导出该计数；原生calculated_value=9与v111公式9+4*n唯一确定n=0，HP实测损失9再次验证。",
    }
    case["source"]["code_sources"] = [
        _span(CARD_PATHS["MEMENTO_MORI"], 66, 69),
    ]
    return case


def _rule(case: Record, rule_id: str, index: str, explanation: str) -> Record:
    source = copy.deepcopy(case["source"])
    source["code_reason"] = explanation
    return {
        "id": f"common_rules.{rule_id}.{index}",
        "rule_id": rule_id,
        "entity_id": case["entity_id"],
        "category": "common_rules",
        "split": "train",
        "question": case["question"] + "请说明结算顺序。",
        "answer_value": case["answer"],
        "answer_text": case["answer_text"],
        "parameters": copy.deepcopy(case["parameters"]),
        "source": source,
    }


def common_rule_rows() -> list[Record]:
    """四缺口的可训练讲解与执行数值例，供qa_only直接纳入。"""
    rows = []
    for case in _precise():
        if case["parameters"]["other_hand_cards"] == 8:
            row = _rule(
                case,
                "precise_signed_before_strength",
                f"u{int(case['upgraded'])}",
                "preview_precise_cut返回有符号i32；resolving_preview交给deal_damage_player_to_enemy，modify_damage_with_relic_additive先累加Strength、合乘倍率并取整，最后after_cap.max(0)。",
            )
            row["source"]["code_sources"] = _precise_sources()
            rows.append(row)
    for dexterity in (0, 2):
        for frail in (False, True):
            for potion_block in (True, False):
                potions = (["DEXTERITY_POTION"] if dexterity else []) + ["BLOCK_POTION"]
                f = _Fixture(
                    deck=["DEFEND_IRONCLAD"] + (["SHAME"] if frail else []),
                    relics=["RUNIC_PYRAMID"] if frail else [],
                    potions=potions,
                )
                if frail:
                    f.step("end_turn")
                if dexterity:
                    f.step("drink", slot=0)
                assert f.value("player_power", power="DEXTERITY") == dexterity
                assert bool(f.value("player_power", power="FRAIL")) == frail
                start = len(f.events)
                if potion_block:
                    f.step("drink", slot=0)
                else:
                    f.step("play", card="DEFEND_IRONCLAD")
                expected = (
                    12
                    if potion_block
                    else (5 + dexterity) * (3 if frail else 1) // (4 if frail else 1)
                )
                case = _case(
                    f,
                    "BLOCK_POTION",
                    "train",
                    "block",
                    f"你有{dexterity}点敏捷，{'有' if frail else '没有'}脆弱；{'喝一瓶格挡药水' if potion_block else '打出未升级的铁甲防御'}，本次增加多少格挡？",
                    "12＝12。格挡药水的格挡不受敏捷或脆弱修改。"
                    if potion_block
                    else f"防御先加敏捷，再乘脆弱倍率，最后向下取整：向下取整((5＋{dexterity})×{'0.75' if frail else '1'})＝{expected}。",
                    expected,
                    start,
                    {"dexterity": dexterity, "frail": frail, "unpowered": potion_block},
                    path="block",
                    measure="delta",
                )
                row = _rule(
                    case,
                    "block_ignores_dexterity_frail",
                    f"d{dexterity}.f{int(frail)}.p{int(potion_block)}",
                    "Dexterity与Frail的modify_block分支均要求ctx.props.is_powered()；格挡药水设置MOVE | UNPOWERED。",
                )
                row["source"]["path"] = CONTENT + "potions/dispatch/block_potion.rs"
                row["source"]["code_sources"] = _block_sources()
                rows.append(row)
    groups = (
        (
            "engine.damage.strength_before_multipliers",
            False,
            [
                ("ANGER", False, 3, 6),
                ("ANGER", True, 1, 8),
                ("REAVE", False, 2, 10),
                ("REAVE", True, 3, 13),
            ],
        ),
        (
            "engine.damage.single_floor",
            True,
            [
                ("ANGER", False, 3, 6),
                ("ANGER", True, 2, 8),
                ("REAVE", False, 3, 10),
                ("REAVE", True, 4, 13),
            ],
        ),
    )
    for rule_id, weak, configs in groups:
        for i, (entity, upgraded, strength, base) in enumerate(configs):
            f = _attack_fixture(entity, upgraded, strength, weak, True)
            start = len(f.events)
            f.step("play", card=entity)
            expected = (base + strength) * (9 if weak else 3) // (8 if weak else 2)
            intermediate_floor = ((base + strength) * 3 // 4) * 3 // 2
            if weak:
                assert expected != intermediate_floor
            case = _case(
                f,
                entity,
                "train",
                str(i),
                f"{'升级后的' if upgraded else '未升级的'}{NAMES[entity]}基础伤害{base}，你有{strength}点力量、{'有' if weak else '无'}虚弱，目标有易伤且无格挡，实际失去多少生命？",
                f"向下取整(({base}＋{strength})×{'0.75×' if weak else ''}1.5)＝{expected}。"
                + (
                    f"中途先取整会误得{intermediate_floor}，应当只在最后取整。"
                    if weak
                    else "力量先于易伤倍率相加。"
                ),
                expected,
                start,
                {
                    "base_damage": base,
                    "strength": strength,
                    "weak": weak,
                    "vulnerable": True,
                    "upgraded": upgraded,
                },
            )
            row = _rule(
                case,
                rule_id,
                str(i),
                "Strength进入additive，Weak=3/4与Vulnerable=3/2合成为有理倍率，value_frac之后只用一次div_euclid，最后钳到非负。",
            )
            row["source"]["code_sources"] = _damage_sources()
            rows.append(row)
    return rows


def _span(path: str, start: int, end: int) -> Record:
    """只提取指定小区间的生产Rust代码，移除所有注释。"""
    with (Path(__file__).resolve().parents[2] / path).open() as handle:
        lines = list(islice(handle, start - 1, end))
    excerpt = "\n".join(
        line.split("//", 1)[0].rstrip()
        for line in lines
        if line.split("//", 1)[0].strip()
    )
    return {
        "path": path,
        "start_line": start,
        "end_line": end,
        "game_version": VERSION,
        "text": excerpt,
    }


def _damage_sources() -> list[Record]:
    return [
        _span(HOOKS, 98, 110),
        _span(HOOKS, 3685, 3693),
        _span(HOOKS, 12566, 12586),
        _span(HOOKS, 12625, 12649),
    ]


def _precise_sources() -> list[Record]:
    return [
        _span(CARD_PATHS["PRECISE_CUT"], 27, 29),
        _span(CARD_PATHS["PRECISE_CUT"], 44, 54),
        _span(CRATES + "sts2-core/src/card_effects.rs", 62, 76),
        _span(CRATES + "sts2-core/src/damage.rs", 575, 596),
        *_damage_sources(),
    ]


def _block_sources() -> list[Record]:
    return [
        _span(CONTENT + "potions/dispatch/block_potion.rs", 18, 26),
        _span(HOOKS, 4856, 4871),
        _span(HOOKS, 4953, 4960),
        _span(HOOKS, 13213, 13219),
    ]


def entity_supplements() -> dict[str, Record]:
    """实体文档补充：生产代码与明确顺序，不引入反编译注释。"""
    return {
        "PRECISE_CUT": {
            "text": "精确切击实际结算保留13（升级16）－2×其他手牌数的负值，先加力量、再乘伤害倍率，最后向下取整，伤害最低为0。其他手牌8张、有5力量时，基版为−3＋5＝2，升级版为0＋5＝5。",
            "sources": _precise_sources(),
        },
        "BLOCK_POTION": {
            "text": "格挡药水获得12点格挡，不受敏捷或脆弱修改。2敏捷且脆弱时仍增加12格挡；同条件未升级防御先加敏捷，再乘脆弱倍率，最后向下取整，增加向下取整((5＋2)×0.75)＝5格挡。",
            "sources": _block_sources(),
        },
    }


def main() -> None:
    PREVIEW.mkdir(parents=True, exist_ok=True)
    payloads = {
        "application_cases": application_cases(),
        "common_rule_rows": common_rule_rows(),
        "entity_supplements": entity_supplements(),
    }
    for name, payload in payloads.items():
        (PREVIEW / f"{name}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        )
    print(
        json.dumps(
            {
                "applications": len(payloads["application_cases"]),
                "rules": len(payloads["common_rule_rows"]),
                "path": str(PREVIEW),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
