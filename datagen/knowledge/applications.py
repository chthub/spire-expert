"""首批20实体的计算应用题：每题执行独立CPU引擎夹具后读取答案。"""

from __future__ import annotations

import copy
from typing import Any

from datagen.knowledge import facts
from datagen.knowledge import terminology as T

Record = dict[str, Any]
ENGINE: Any = facts.sts2_rs
VERSION = facts.VERSION


def _override(cs: Any, values: Record) -> Any:
    """只改变题目给定前提；保留引擎构造的卡牌数值和敌人AI。"""
    wire = facts._serialize(cs)
    for key, value in values.items():
        if key in {"player_powers", "enemy_powers"}:
            owner = wire["player"] if key == "player_powers" else wire["encounter"][0]
            for name, amount in value.items():
                owner["powers"] = [p for p in owner["powers"] if p["name"] != name]
                owner["powers"].append({"name": name, "amount": amount, "counter": 0})
        else:
            owner_name, field = key.split("_", 1)
            owner = wire["player"] if owner_name == "player" else wire["encounter"][0]
            if owner_name not in {"player", "enemy"} or field not in {
                "hp",
                "max_hp",
                "block",
            }:
                raise ValueError(f"不支持的夹具前提：{key}")
            owner[field] = value
    restored = ENGINE.state_from_dict(wire)
    if restored.game_version != VERSION:
        raise ValueError("重建夹具版本不符")
    return restored


def _read(wire: Record, measurement: Record) -> int:
    kind = measurement["kind"]
    if kind == "enemy_hp_loss":
        return wire["encounter"][0]["hp"]
    if kind == "player_hp_loss" or kind == "player_hp":
        return wire["player"]["hp"]
    if kind == "player_block":
        return wire["player"]["block"]
    if kind == "player_power":
        return facts._powers(wire["player"]).get(measurement["power"], 0)
    if kind == "hand_count":
        return len(wire["deck"]["hand"])
    if kind == "card_cost":
        card = next(c for c in wire["deck"]["hand"] if c["id"] == measurement["card"])
        return card["cost_override"]
    raise ValueError(f"未知测量方式：{kind}")


def _answer(before: Record, after: Record, measurement: Record) -> int:
    end = _read(after, measurement)
    return (
        _read(before, measurement) - end
        if measurement["kind"].endswith("_loss")
        else end
    )


class _Fixture:
    """记录真实动作与明确的状态前提，供测试逐题重新执行。"""

    def __init__(self, **scenario: Any):
        self.scenario = scenario
        self.cs = facts._scenario(**scenario)
        if self.cs.game_version != VERSION:
            raise ValueError("场景版本不符")
        self.events: list[Record] = []
        self.snapshots = [facts._serialize(self.cs)]

    def patch(self, **values: Any) -> None:
        self.cs = _override(self.cs, values)
        self.events.append({"operation": "setup", "values": copy.deepcopy(values)})
        self.snapshots.append(facts._serialize(self.cs))

    def apply(self, action: Record) -> None:
        if action not in self.cs.legal_actions():
            raise ValueError(f"夹具动作不合法：{action}")
        self.cs.apply(action)
        self.events.append({"operation": "action", "action": copy.deepcopy(action)})
        self.snapshots.append(facts._serialize(self.cs))

    def play(self, id_: str) -> None:
        hand = facts._serialize(self.cs)["deck"]["hand"]
        index = next(i for i, card in enumerate(hand) if card["id"] == id_)
        self.apply(
            next(
                a
                for a in self.cs.legal_actions()
                if a["action"] == "play" and a["card_index"] == index
            )
        )

    def discard(self, id_: str) -> None:
        hand = facts._serialize(self.cs)["deck"]["hand"]
        index = next(i for i, card in enumerate(hand) if card["id"] == id_)
        self.apply(
            next(
                a
                for a in self.cs.legal_actions()
                if a["action"] == "choose" and a["index"] == index
            )
        )

    def drink(self) -> None:
        self.apply(
            next(
                a
                for a in self.cs.legal_actions()
                if a["action"] in {"potion", "drink_potion"}
            )
        )

    def end_turn(self) -> None:
        self.apply(
            next(a for a in self.cs.legal_actions() if a["action"] == "end_turn")
        )

    def reach(self, move: str) -> None:
        for _ in range(8):
            if facts._serialize(self.cs)["encounter"][0]["move_state"] == move:
                return
            self.end_turn()
        raise ValueError(f"未自然走到招式：{move}")

    def case(
        self,
        entity: str,
        category: str,
        split: str,
        question: str,
        sentence: str,
        formula: str,
        measurement: Record,
        start: int,
        path: str,
        answer_text: str | None = None,
    ) -> Record:
        before, after = self.snapshots[start], self.snapshots[-1]
        result = _answer(before, after, measurement)
        unit = {"hand_count": "张", "card_cost": "点能量"}.get(
            measurement["kind"], "点"
        )
        if measurement.get("power") == "ECHO_FORM":
            unit = "层"
        return {
            "id": f"{category}.{entity}.{split}.application",
            "entity_id": entity,
            "category": category,
            "question": question,
            "answer": result,
            "answer_text": answer_text
            or f"{sentence}{result}{unit}。计算为{formula}。",
            "split": split,
            "source": {
                "kind": "engine_execution",
                "path": path,
                "detail": "显式v0.111.0独立机制夹具；先由引擎生成卡牌、敌人和开局效果，再设置题面前提并提交合法动作，答案读取执行后的状态。",
                "fixture": {
                    "game_version": VERSION,
                    "scenario": copy.deepcopy(self.scenario),
                    "events": copy.deepcopy(self.events),
                    "measurement": measurement,
                    "start_after_events": start,
                    "observed_before": _read(before, measurement),
                    "observed_after": _read(after, measurement),
                    "formula": formula,
                    "engine_build": ENGINE.build_info(),
                },
            },
        }


def _cards() -> list[Record]:
    cases = []
    for split, upgraded, discarded in (("train", False, 2), ("exam", True, 1)):
        card = "MEMENTO_MORI" + ("+1" if upgraded else "")
        f = _Fixture(
            character="Silent",
            deck=[card] + ["SURVIVOR"] * discarded + ["ANGER"] * discarded,
        )
        for _ in range(discarded):
            f.play("SURVIVOR")
            f.discard("ANGER")
        start = len(f.events)
        f.play("MEMENTO_MORI")
        question = (
            "本回合已经丢弃了两张牌，再打出铭记死亡，会对没有格挡的敌人造成多少伤害？"
            if split == "train"
            else "升级后的铭记死亡打出前，本回合只有一张牌被丢弃；敌人没有格挡，这次会失去多少生命？"
        )
        cases.append(
            f.case(
                "MEMENTO_MORI",
                "cards",
                split,
                question,
                "这次造成的伤害是",
                "9＋4×2＝17" if not upgraded else "11＋5×1＝16",
                {"kind": "enemy_hp_loss"},
                start,
                f"{facts.CONTENT}/cards/silent/memento_mori.rs",
            )
        )
    for split, upgraded, others in (("train", False, 1), ("exam", True, 3)):
        f = _Fixture(
            character="Silent",
            deck=["PRECISE_CUT" + ("+1" if upgraded else "")] + ["ANGER"] * others,
        )
        f.play("PRECISE_CUT")
        question = (
            "手里只有精确切击和另一张牌，用精确切击攻击没有格挡的敌人，会造成多少伤害？"
            if split == "train"
            else "除升级后的精确切击外，手中还留着三张牌；打出它攻击没有格挡的敌人，实际伤害是多少？"
        )
        cases.append(
            f.case(
                "PRECISE_CUT",
                "cards",
                split,
                question,
                "实际造成的伤害是",
                "13－2×1＝11" if not upgraded else "16－2×3＝10",
                {"kind": "enemy_hp_loss"},
                0,
                f"{facts.CONTENT}/cards/silent/precise_cut.rs",
            )
        )
    for entity, name, setups in (
        ("REAVE", "剥夺", ((False, 3, 0, "10＋3＝13"), (True, 2, 4, "13＋2－4＝11"))),
        ("ANGER", "愤怒", ((False, 2, 0, "6＋2＝8"), (True, 1, 4, "8＋1－4＝5"))),
    ):
        for split, (upgraded, strength, block, formula) in zip(
            ("train", "exam"), setups, strict=True
        ):
            f = _Fixture(deck=[entity + ("+1" if upgraded else "")])
            f.patch(player_powers={"STRENGTH": strength}, enemy_block=block)
            start = len(f.events)
            f.play(entity)
            question = (
                f"你有{strength}点力量，打出{name}攻击没有格挡的敌人，这一下造成多少伤害？"
                if split == "train"
                else f"敌人还有{block}点格挡，你的力量为{strength}；用升级后的{name}攻击它，敌人会失去多少生命？"
            )
            cases.append(
                f.case(
                    entity,
                    "cards",
                    split,
                    question,
                    "敌人失去的生命是",
                    formula,
                    {"kind": "enemy_hp_loss"},
                    start,
                    f"{facts.CONTENT}/cards/{facts.CARD_FILES[entity]}",
                )
            )
    f = _Fixture(character="Defect", deck=["ECHO_FORM_CARD", "ANGER"])
    f.patch(player_powers={"ECHO_FORM": 1})
    f.play("ANGER")
    start = len(f.events)
    f.play("ECHO_FORM_CARD")
    cases.append(
        f.case(
            "ECHO_FORM",
            "cards",
            "train",
            "身上已有一层回响形态，本回合的追加播放已经用过。再打出一张回响形态后，一共有几层？",
            "现在拥有的回响形态层数是",
            "1＋1＝2",
            {"kind": "player_power", "power": "ECHO_FORM"},
            start,
            f"{facts.CONTENT}/cards/defect/echo_form.rs",
        )
    )
    f = _Fixture(character="Defect", deck=["ECHO_FORM_CARD", "ANGER+1"])
    f.play("ECHO_FORM_CARD")
    f.end_turn()
    start = len(f.events)
    f.play("ANGER")
    cases.append(
        f.case(
            "ECHO_FORM",
            "cards",
            "exam",
            "上一回合打出了回响形态，这回合第一张牌是升级后的愤怒，目标没有格挡。这张愤怒及其追加播放总共造成多少伤害？",
            "两次攻击总共造成的伤害是",
            "8×2＝16",
            {"kind": "enemy_hp_loss"},
            start,
            f"{facts.CORE}/combat_loop.rs",
        )
    )
    return cases


def _potions() -> list[Record]:
    cases = []
    definitions = (
        ("FLEX_POTION", "肌肉药水", "STRENGTH", "力量", 5),
        ("STRENGTH_POTION", "力量药水", "STRENGTH", "力量", 2),
        ("DEXTERITY_POTION", "敏捷药水", "DEXTERITY", "敏捷", 2),
    )
    for entity, name, power, label, gain in definitions:
        for split, initial in (("train", 2), ("exam", 4)):
            f = _Fixture(potions=[entity])
            f.patch(player_powers={power: initial})
            start = len(f.events)
            f.drink()
            question = (
                f"已有{initial}点{label}，喝下{name}后立刻变为多少点？"
                if split == "train"
                else f"角色的{label}当前为{initial}。在本回合饮用一瓶{name}，饮用后面板上的{label}是多少？"
            )
            cases.append(
                f.case(
                    entity,
                    "potions",
                    split,
                    question,
                    f"饮用后立即拥有的{label}是",
                    f"{initial}＋{gain}＝{initial + gain}",
                    {"kind": "player_power", "power": power},
                    start,
                    f"{facts.CONTENT}/potions/dispatch/{entity.lower()}.rs",
                )
            )
    for split, block in (("train", 6), ("exam", 13)):
        f = _Fixture(potions=["FIRE_POTION"])
        f.patch(enemy_block=block)
        start = len(f.events)
        f.drink()
        question = (
            f"敌人还有{block}点格挡，向它投掷火焰药水后，会扣掉多少生命？"
            if split == "train"
            else f"用一瓶火焰药水攻击身上有{block}点格挡的敌人，穿透格挡后的实际伤害是多少？"
        )
        cases.append(
            f.case(
                "FIRE_POTION",
                "potions",
                split,
                question,
                "敌人实际失去的生命是",
                f"20－{block}＝{20 - block}",
                {"kind": "enemy_hp_loss"},
                start,
                f"{facts.CONTENT}/potions/dispatch/fire_potion.rs",
            )
        )
    for split, block in (("train", 4), ("exam", 9)):
        f = _Fixture(potions=["BLOCK_POTION"])
        f.patch(player_block=block)
        start = len(f.events)
        f.drink()
        question = (
            f"你已经有{block}点格挡，现在喝下一瓶格挡药水，格挡总量是多少？"
            if split == "train"
            else f"面板显示{block}点格挡；继续饮用格挡药水后，面板应显示多少格挡？"
        )
        cases.append(
            f.case(
                "BLOCK_POTION",
                "potions",
                split,
                question,
                "此时的格挡总量是",
                f"{block}＋12＝{block + 12}",
                {"kind": "player_block"},
                start,
                f"{facts.CONTENT}/potions/dispatch/block_potion.rs",
            )
        )
    return cases


def _relics() -> list[Record]:
    cases = []
    for split, card, gain in (
        ("train", "DEFEND_IRONCLAD", 5),
        ("exam", "DEFEND_IRONCLAD+1", 8),
    ):
        f = _Fixture(deck=[card], relics=["ANCHOR"])
        f.play("DEFEND_IRONCLAD")
        question = (
            "携带锚进入战斗，第一回合又打出一张提供5点格挡的防御，此时共有多少格挡？"
            if split == "train"
            else "锚在开局提供的格挡还在；接着打出提供8点格挡的升级防御，当前格挡总数是多少？"
        )
        cases.append(
            f.case(
                "ANCHOR",
                "relics",
                split,
                question,
                "当前共有格挡",
                f"10＋{gain}＝{10 + gain}",
                {"kind": "player_block"},
                0,
                f"{facts.CORE}/relic_effects/anchor.rs",
            )
        )
    for split, potion, name, gain in (
        ("train", "STRENGTH_POTION", "力量药水", 2),
        ("exam", "FLEX_POTION", "肌肉药水", 5),
    ):
        f = _Fixture(relics=["VAJRA"], potions=[potion])
        f.drink()
        question = (
            "携带金刚杵开战后，马上喝下一瓶力量药水，此时共有几点力量？"
            if split == "train"
            else f"金刚杵已在开局生效，随后饮用{name}，刚饮用完时力量总数是多少？"
        )
        cases.append(
            f.case(
                "VAJRA",
                "relics",
                split,
                question,
                "此时力量总数是",
                f"1＋{gain}＝{1 + gain}",
                {"kind": "player_power", "power": "STRENGTH"},
                0,
                f"{facts.CORE}/relic_effects/vajra.rs",
            )
        )
    for split, hp in (("train", 70), ("exam", 78)):
        f = _Fixture(deck=["ANGER"], relics=["BURNING_BLOOD"])
        f.patch(player_hp=hp, player_max_hp=80, enemy_hp=1)
        start = len(f.events)
        f.play("ANGER")
        question = (
            "最大生命80、当前生命70，携带燃烧之血击败最后一名敌人后，生命变为多少？"
            if split == "train"
            else "战斗胜利前还剩78点生命，最大生命为80；燃烧之血结算后，最终生命值是多少？"
        )
        formula = "70＋6＝76" if hp == 70 else "78＋6＝84，受80点生命上限限制，最终为80"
        cases.append(
            f.case(
                "BURNING_BLOOD",
                "relics",
                split,
                question,
                "战斗胜利后的生命是",
                formula,
                {"kind": "player_hp"},
                start,
                f"{facts.CORE}/relic_effects/burning_blood.rs",
            )
        )
    for split, size in (("train", 10), ("exam", 6)):
        f = _Fixture(deck=["ANGER"] * size, relics=["BAG_OF_PREPARATION"])
        question = (
            "携带准备背包，牌组共10张，首回合原本抽5张。开局抽牌全部结束时，手中有几张牌？"
            if split == "train"
            else "整副牌只有6张，首回合通常抽5张，又携带准备背包；首次抽牌结束后实际拿到几张？"
        )
        formula = "5＋2＝7" if size == 10 else "5＋2＝7，牌组仅有6张，实际抽到6张"
        cases.append(
            f.case(
                "BAG_OF_PREPARATION",
                "relics",
                split,
                question,
                "首回合实际抽到的手牌数是",
                formula,
                {"kind": "hand_count"},
                0,
                f"{facts.CORE}/relic_effects/bag_of_preparation.rs",
            )
        )
    for split, skill, skill_name, cost in (
        ("train", "DEFEND_IRONCLAD", "防御", 1),
        ("exam", "FLAME_BARRIER", "火焰屏障", 2),
    ):
        f = _Fixture(deck=["ECHO_FORM_CARD", skill], relics=["MUMMIFIED_HAND"])
        f.play("ECHO_FORM_CARD")
        question = (
            "携带干瘪之手，打出回响形态后，手里只剩一张原本耗费1能量的防御。这回合防御现在要多少能量？"
            if split == "train"
            else f"干瘪之手触发时，唯一剩余手牌是原本耗费{cost}能量的{skill_name}。它本回合立即打出需要多少能量？"
        )
        cases.append(
            f.case(
                "MUMMIFIED_HAND",
                "relics",
                split,
                question,
                "这张牌本回合立即打出的能量费用是",
                "设为免费，能量费用为0",
                {
                    "kind": "card_cost",
                    "card": "FLAME_BARRIER_CARD" if skill == "FLAME_BARRIER" else skill,
                },
                0,
                f"{facts.CORE}/relic_effects/mummified_hand.rs",
                answer_text="这张牌本回合立即打出不消耗能量。干瘪之手把唯一的候选手牌设为了免费。",
            )
        )
    return cases


def _monsters() -> list[Record]:
    cases = []
    definitions = (
        ("SHRINKER_BEETLE", T.monster_name("SHRINKER_BEETLE"), "CHOMP", T.move_label("SHRINKER_BEETLE", "CHOMP"), 7, 8),
        ("NIBBIT", T.monster_name("NIBBIT"), "BUTT", T.move_label("NIBBIT", "BUTT"), 12, 13),
        ("FUZZY_WURM_CRAWLER", T.monster_name("FUZZY_WURM_CRAWLER"), "FIRST_ACID_GOOP", T.move_label("FUZZY_WURM_CRAWLER", "FIRST_ACID_GOOP"), 4, 6),
        ("LAGAVULIN_MATRIARCH", T.monster_name("LAGAVULIN_MATRIARCH"), "SLASH", T.move_label("LAGAVULIN_MATRIARCH", "SLASH"), 19, 21),
        ("AEONGLASS", T.monster_name("AEONGLASS"), "EBB_MOVE", T.move_label("AEONGLASS", "EBB_MOVE"), 22, 26),
    )
    for entity, name, move, move_name, base, deadly in definitions:
        for split, ascension, strength, block in (
            ("train", 0, 2, 3),
            ("exam", 9, 3, 5),
        ):
            f = _Fixture(monster=entity, ascension=ascension)
            f.reach(move)
            f.patch(enemy_powers={"STRENGTH": strength}, player_block=block)
            start = len(f.events)
            f.end_turn()
            damage = base if ascension == 0 else deadly
            question = (
                f"进阶0的{name}正要使用{move_name}，它有{strength}点力量，你有{block}点格挡。承受这招后会失去多少生命？"
                if split == "train"
                else f"在进阶9，{name}使用{move_name}攻击你；它的力量为{strength}，你的格挡为{block}，这次实际扣血是多少？"
            )
            cases.append(
                f.case(
                    entity,
                    "monsters",
                    split,
                    question,
                    "这次实际失去的生命是",
                    f"{damage}＋{strength}－{block}＝{damage + strength - block}",
                    {"kind": "player_hp_loss"},
                    start,
                    f"{facts.CONTENT}/monsters/{facts.MONSTERS[entity][2]}",
                )
            )
    return cases


def application_cases() -> list[Record]:
    """每实体train/exam各一题；40个答案均由显式版本引擎执行得到。"""
    return _cards() + _relics() + _potions() + _monsters()


def replay_case(case: Record) -> int:
    """按来源夹具重新生成场景、设置前提并执行真实动作，返回实测答案。"""
    fixture = case["source"]["fixture"]
    if fixture["game_version"] != VERSION:
        raise ValueError("应用题版本不符")
    f = _Fixture(**fixture["scenario"])
    for event in fixture["events"]:
        if event["operation"] == "setup":
            f.patch(**event["values"])
        elif event["operation"] == "action":
            f.apply(event["action"])
        else:
            raise ValueError("未知夹具事件")
    before = f.snapshots[fixture["start_after_events"]]
    after = f.snapshots[-1]
    return _answer(before, after, fixture["measurement"])
