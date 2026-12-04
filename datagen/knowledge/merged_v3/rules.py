"""结构知识“通用规则”剩余16个主题的引擎执行核对。

此前 13/29 主题已有原生执行审计（``general_rules_native_audit.json``）；本模块覆盖其余
16 个：伤害修正顺序、格挡修正、进阶0—10、主动洗牌、临时费用持续时间、满手生成牌的
相关效果。战斗夹具复用 ``engine_verify.harness.Fx``（v0.111.0 原生建局，开局只注入状态
层数／敌人生命，之后只走合法动作）；进阶相关用 ``SpireEnv`` 正常开局与 RunManager
的只读生成接口（地图、商店、奖励）。种子从 1000 起，避开评测保留种子 0—19。

结论：pass（全部可执行分句与规则一致）、partial（已执行分句一致，其余分句无法执行）、
fail（执行与规则不符）、unverifiable（没有可执行入口）。
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable
from typing import Any

from datagen.knowledge.engine_verify.harness import Fx
from datagen.knowledge.merged_v3.calc import gamedb
from datagen.knowledge.merged_v3.sources import DATA

Record = dict[str, Any]
SEEDS = range(1000, 1040)
WORK = DATA / "merged_v3_work"
CHECKS: dict[str, Callable[[], Record]] = {}


def check(topic: str) -> Callable[[Callable[[], Record]], Callable[[], Record]]:
    def wrap(fn: Callable[[], Record]) -> Callable[[], Record]:
        CHECKS[topic] = fn
        return fn

    return wrap


def _case(name: str, observed: Any, expected: Any) -> Record:
    return {
        "case": name,
        "observed": observed,
        "expected": expected,
        "ok": observed == expected,
    }


def _verdict(cases: list[Record], missing: str = "") -> Record:
    if not all(c["ok"] for c in cases):
        return {
            "verdict": "fail",
            "cases": cases,
            "note": "存在执行结果与规则文字不符的案例",
        }
    if missing:
        return {
            "verdict": "partial",
            "cases": cases,
            "note": f"已执行分句一致；未执行分句：{missing}",
        }
    return {"verdict": "pass", "cases": cases, "note": ""}


def _env(seed: int, ascension: int, character: str = "Ironclad") -> Any:
    from sim.env import SpireEnv

    return SpireEnv().reset(seed, character, ascension)


def _strike(
    card: str, *, strength: int, weak: bool, vulnerable: bool, enemy_block: int = 0
) -> tuple[int, int]:
    player = {"STRENGTH": strength} if strength else {}
    if weak:
        player["WEAK"] = 2
    f = Fx.new(
        "Ironclad",
        hand=[card],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        enemy_block=[enemy_block] if enemy_block else None,
        player_powers=player or None,
        enemy_powers=[{"VULNERABLE": 2}] if vulnerable else None,
        energy=5,
    )
    hp0 = f.ehp()
    f.play(card.rstrip("+"))
    return hp0 - f.ehp(), f.eblock()


@check("damage_order")
def damage_order() -> Record:
    cases = [
        # 先加力量、合乘0.75×1.5、最后一次取整：（9＋1）×1.125＝11.25→11；逐步取整会得10。
        _case(
            "升级打击＋1力量、虚弱、易伤：只在最后取整",
            _strike("STRIKE_IRONCLAD+", strength=1, weak=True, vulnerable=True)[0],
            11,
        ),
        # （6＋4）×1.125＝11.25→11，格挡吸收3，生命损失8，格挡清零。
        _case(
            "打击＋4力量、虚弱、易伤，目标3格挡：先算伤害再由格挡吸收",
            _strike(
                "STRIKE_IRONCLAD", strength=4, weak=True, vulnerable=True, enemy_block=3
            ),
            (8, 0),
        ),
        _case(
            "打击＋（−10）力量：结果小于0按0计算",
            _strike("STRIKE_IRONCLAD", strength=-10, weak=False, vulnerable=False)[0],
            0,
        ),
    ]
    return _verdict(cases)


def _block(
    card: str | None, *, dexterity: int, frail: bool, potion: bool = False
) -> int:
    player = {"DEXTERITY": dexterity} if dexterity else {}
    if frail:
        player["FRAIL"] = 2
    f = Fx.new(
        "Ironclad",
        hand=[card or "DEFEND_IRONCLAD"],
        monsters=["NIBBIT"],
        potions=["BLOCK_POTION"] if potion else [],
        player_powers=player or None,
        energy=5,
    )
    b0 = f.player["block"]
    if potion:
        f.drink(0)
    else:
        f.play(card or "DEFEND_IRONCLAD")
    return f.player["block"] - b0


@check("block_order")
def block_order() -> Record:
    cases = [
        _case(
            "防御＋4敏捷、脆弱：（5＋4）×0.75＝6.75→6",
            _block("DEFEND_IRONCLAD", dexterity=4, frail=True),
            6,
        ),
        _case(
            "防御＋（−10）敏捷：结果小于0按0计算",
            _block("DEFEND_IRONCLAD", dexterity=-10, frail=False),
            0,
        ),
        _case(
            "格挡药水在4敏捷且脆弱时仍为12",
            _block(None, dexterity=4, frail=True, potion=True),
            12,
        ),
    ]
    return _verdict(cases)


def _elites(seed: int, ascension: int) -> list[int]:
    rm = _env(seed, ascension).rm
    return [
        sum(1 for p in rm.act_map_for(act) or [] if p["point_type"] == "elite")
        for act in (1, 2, 3)
    ]


def _bosses(seed: int, ascension: int) -> list[int]:
    rm = _env(seed, ascension).rm
    return [
        sum(1 for p in rm.act_map_for(act) or [] if p["point_type"] == "boss")
        for act in (1, 2, 3)
    ]


def _start(seed: int, ascension: int, character: str = "Ironclad") -> Record:
    rm = _env(seed, ascension, character).rm
    return {
        "hp": rm.current_hp,
        "max_hp": rm.max_hp,
        "gold": rm.gold,
        "potion_slots": rm.max_potion_slots(),
        "ascenders_bane": sum(1 for c in rm.master_deck() if c == "AscendersBane"),
        "removal_cost": rm.dump_shop()["removal_cost"],
    }


@check("ascension_0")
def ascension_0() -> Record:
    a0 = _start(1000, 0)
    elites = [max(_elites(s, 0)) for s in SEEDS]
    cases = [
        _case(
            "进阶0开局：生命满、99金币、3药水槽、无进阶之灾、商店移除75",
            a0,
            {
                **a0,
                "hp": a0["max_hp"],
                "gold": 99,
                "potion_slots": 3,
                "ascenders_bane": 0,
                "removal_cost": 75,
            },
        ),
        _case("进阶0标准地图每幕精英房不超过5", max(elites) <= 5, True),
        _case(
            "进阶0各幕首领格与进阶9相同（无第二首领）",
            all(_bosses(s, 0) == _bosses(s, 9) for s in list(SEEDS)[:10]),
            True,
        ),
    ]
    return _verdict(cases)


@check("ascension_1")
def ascension_1() -> Record:
    a0 = [e for s in SEEDS for e in _elites(s, 0)]
    a1 = [e for s in SEEDS for e in _elites(s, 1)]
    cases = [
        _case("进阶0每幕精英房≤5", max(a0) <= 5, True),
        _case(
            "进阶1每幕精英房≤8且有幕超过5", (max(a1) <= 8, max(a1) > 5), (True, True)
        ),
        _case(
            "进阶1平均精英房多于进阶0", statistics.mean(a1) > statistics.mean(a0), True
        ),
    ]
    out = _verdict(cases)
    out["observed_summary"] = {
        "a0_mean": round(statistics.mean(a0), 2),
        "a1_mean": round(statistics.mean(a1), 2),
        "a0_max": max(a0),
        "a1_max": max(a1),
    }
    return out


@check("ascension_2")
def ascension_2() -> Record:
    cases = []
    for character in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder"):
        a1, a2 = _start(1000, 1, character), _start(1000, 2, character)
        cases.append(_case(f"{character}进阶1涅奥后生命满", a1["hp"], a1["max_hp"]))
        cases.append(
            _case(
                f"{character}进阶2涅奥后生命＝上限的80%向下取整",
                a2["hp"],
                a2["max_hp"] * 4 // 5,
            )
        )
    return _verdict(
        cases, "“只恢复已损失生命的80%”在非满血进入先古入口时的情形未单独构造"
    )


@check("ascension_3")
def ascension_3() -> Record:
    cases = [
        _case(
            "进阶3初始金币仍为99",
            [_start(s, 3)["gold"] for s in list(SEEDS)[:5]],
            [99] * 5,
        )
    ]
    return _verdict(
        cases,
        "战斗与宝箱金币奖励×3/4需整局推进到奖励结算，当前绑定没有单独的金币奖励生成入口",
    )


@check("ascension_4")
def ascension_4() -> Record:
    cases = [
        _case(f"进阶{a}初始药水栏", _start(1000, a)["potion_slots"], 3 if a < 4 else 2)
        for a in (0, 3, 4, 5, 10)
    ]
    return _verdict(cases)


@check("ascension_5")
def ascension_5() -> Record:
    cases = [
        _case(
            f"进阶{a}初始牌组进阶之灾张数",
            _start(1000, a)["ascenders_bane"],
            1 if a >= 5 else 0,
        )
        for a in (4, 5, 6, 10)
    ]
    return _verdict(cases)


@check("ascension_6")
def ascension_6() -> Record:
    cases = [
        _case(
            f"进阶{a}商店移除首次价格",
            _start(1000, a)["removal_cost"],
            100 if a >= 6 else 75,
        )
        for a in (0, 5, 6, 10)
    ]
    return _verdict(cases, "每次购买后的涨价幅度（25→50）需在商店连续购买移除，未执行")


def _rare_rate(ascension: int, room: str, n: int = 1500) -> float:
    cards = gamedb("cards")
    rares = total = 0
    for seed in range(5000, 5000 + n):
        rm = _env(seed, ascension).rm
        for option in rm.dump_card_reward(3, room):
            total += 1
            rares += cards.get(option["id"], {}).get("rarity") == "Rare"
    return rares / total


@check("ascension_7")
def ascension_7() -> Record:
    r6, r7 = _rare_rate(6, "Elite"), _rare_rate(7, "Elite")
    cases = [_case("新开局首个精英奖励的稀有牌比例：进阶7低于进阶6", r7 < r6, True)]
    result = _verdict(
        cases,
        "新开局的稀有加成初值未公开，基础几率（3%→1.49%、10%→5%、9%→4.5%）与加成幅度无法与初值分离；"
        "普通战斗首个奖励在两档均无稀有牌；非稀有牌升级几率的每幕增幅未执行",
    )
    result["observed_summary"] = {
        "elite_a6": round(r6, 4),
        "elite_a7": round(r7, 4),
        "samples_each": "1500局×3张",
    }
    return result


def _monster_value(monster: str, ascension: int, seed: int = 1001) -> Record | None:
    try:
        f = Fx.new(
            "Ironclad",
            hand=["DEFEND_IRONCLAD"],
            monsters=[monster],
            hp=999,
            max_hp=999,
            seed=seed,
            ascension=ascension,
            raw=True,
        )
    except Exception:  # noqa: BLE001 - 单独出场无法构造的敌人跳过
        return None
    enemy = f.w["encounter"][0]
    attacks = [i["amount"] for i in enemy["intents"] if i.get("kind") == "Attack"]
    return {
        "max_hp": enemy["max_hp"],
        "move": enemy["move_state"],
        "attack": attacks[0] if attacks else None,
    }


@check("ascension_8")
def ascension_8() -> Record:
    rows = []
    for monster in sorted(gamedb("monsters")):
        a7, a8 = _monster_value(monster, 7), _monster_value(monster, 8)
        if a7 and a8:
            rows.append((monster, a7["max_hp"], a8["max_hp"]))
    cases = [
        _case("同种子进阶8敌人生命不低于进阶7", all(b >= a for _, a, b in rows), True),
        _case("有敌人在进阶8生命提高", sum(1 for _, a, b in rows if b > a) > 0, True),
    ]
    out = _verdict(cases, "攻击与格挡的进阶8提高逐敌人不同，未逐项核对")
    out["observed_summary"] = {
        "monsters": len(rows),
        "hp_increased": sum(1 for _, a, b in rows if b > a),
    }
    return out


@check("ascension_9")
def ascension_9() -> Record:
    rows = []
    for monster in sorted(gamedb("monsters")):
        a8, a9 = _monster_value(monster, 8), _monster_value(monster, 9)
        if (
            a8
            and a9
            and a8["attack"] is not None
            and a9["attack"] is not None
            and a8["move"] == a9["move"]
        ):
            rows.append((monster, a8["attack"], a9["attack"]))
    cases = [
        _case(
            "同首回合招式进阶9攻击伤害不低于进阶8",
            all(b >= a for _, a, b in rows),
            True,
        ),
        _case(
            "有敌人在进阶9攻击伤害提高", sum(1 for _, a, b in rows if b > a) > 0, True
        ),
    ]
    out = _verdict(cases, "格挡、段数与增益的提高只按首回合攻击意图抽查")
    out["observed_summary"] = {
        "monsters": len(rows),
        "attack_increased": sum(1 for _, a, b in rows if b > a),
    }
    return out


@check("ascension_10")
def ascension_10() -> Record:
    seeds = list(SEEDS)[:10]
    # 地图导出中首领房按点位计数（每幕基数相同）；比较进阶10相对进阶9的增量。
    diffs = {
        tuple(b - a for a, b in zip(_bosses(s, 9), _bosses(s, 10), strict=True))
        for s in seeds
    }
    cases = [_case("进阶10相对进阶9只在最终幕多1个首领", diffs, {(0, 0, 1)})]
    return _verdict(cases)


@check("explicit_shuffle")
def explicit_shuffle() -> Record:
    f = Fx.new(
        "Ironclad",
        hand=["DEFEND_IRONCLAD", "BASH"],
        draw=["STRIKE_IRONCLAD"] * 3,
        discard=["ANGER"] * 4,
        monsters=["NIBBIT"],
        potions=["BOTTLED_POTENTIAL"],
    )
    total = sum(len(f.w["deck"][p]) for p in ("hand", "draw_pile", "discard_pile"))
    f.drink(0)
    while f.pending():
        f.choose(0)
    w = f.w
    cases = [
        _case("抽牌堆未空时主动洗牌后弃牌堆清空", len(w["deck"]["discard_pile"]), 0),
        _case(
            "弃牌合入抽牌堆后手牌＋抽牌堆张数守恒",
            len(w["deck"]["hand"]) + len(w["deck"]["draw_pile"]),
            total,
        ),
    ]
    return _verdict(cases)


def _bash_cost_after(upgraded: bool, end_turn: bool) -> Record:
    f = Fx.new(
        "Ironclad",
        hand=["ENLIGHTENMENT" + ("+" if upgraded else ""), "BASH"],
        draw=["DEFEND_IRONCLAD"] * 10,
        monsters=["NIBBIT"],
        hp=999,
        max_hp=999,
        energy=5,
    )
    f.play("ENLIGHTENMENT")
    before = next(c for c in f.cards("hand") if c["id"] == "BASH")["cost_override"]
    if end_turn:
        f.end_turn()
    after = next(
        c
        for p in ("hand", "draw_pile", "discard_pile")
        for c in f.cards(p)
        if c["id"] == "BASH"
    )["cost_override"]
    return {"same_turn": before, "next_turn": after}


@check("cost_expiry")
def cost_expiry() -> Record:
    cases = [
        _case(
            "未升级启迪：重击本回合降为1，下回合恢复2（当回合有效）",
            _bash_cost_after(False, True),
            {"same_turn": 1, "next_turn": 2},
        ),
        _case(
            "升级启迪：重击降为1，下回合仍为1（整场战斗有效）",
            _bash_cost_after(True, True),
            {"same_turn": 1, "next_turn": 1},
        ),
    ]
    return _verdict(cases, "“只持续到打出时”在当前内容中没有直接调用的卡牌，未执行")


@check("generated_hooks")
def generated_hooks() -> Record:
    f = Fx.new(
        "Silent",
        hand=["BLADE_DANCE"] + ["DEFEND_SILENT"] * 9,
        draw=["DEFEND_SILENT"] * 5,
        monsters=["NIBBIT"],
        player_powers={"ARSENAL": 1},
        energy=5,
    )
    f.play("BLADE_DANCE")
    shivs_hand = sum(1 for c in f.cards("hand") if c["id"] == "SHIV")
    shivs_discard = sum(1 for c in f.cards("discard_pile") if c["id"] == "SHIV")
    cases = [
        _case(
            "满手（9＋刀刃之舞）生成3把小刀：1把进手、2把进弃牌堆",
            (shivs_hand, shivs_discard),
            (1, 2),
        ),
        _case("武器库对3张生成牌都触发：力量＋3", f.power("STRENGTH"), 3),
    ]
    return _verdict(cases)


TOPICS = (
    "damage_order",
    "block_order",
    *(f"ascension_{i}" for i in range(11)),
    "explicit_shuffle",
    "cost_expiry",
    "generated_hooks",
)


def run_all() -> Record:
    results = {}
    for topic in TOPICS:
        try:
            results[topic] = CHECKS[topic]()
        except Exception as exc:  # noqa: BLE001 - 夹具失败记为无法核对并保留原因
            results[topic] = {
                "verdict": "unverifiable",
                "cases": [],
                "note": f"夹具无法建立：{type(exc).__name__}: {exc}",
            }
    return results


def main() -> None:
    results = run_all()
    out = WORK / "general_rules_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {topic: r["verdict"] for topic, r in results.items()}
    payload = {
        "game_version": "v0.111.0",
        "previously_executed_topics": json.loads(
            (DATA / "general_rules_native_audit.json").read_text()
        )["record_ids"],
        "topics": results,
        "summary": summary,
    }
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
