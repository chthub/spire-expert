"""药水机制断言的引擎检查。"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .checks_cards import PASSIVE, apply_order, hits
from .harness import Fx, Result, cid, gamedb, partial, verdict
from .registry import COOP, HIDDEN, cannot, check

C = "potions"
RANK = {"Basic": 0, "Common": 1, "Uncommon": 2, "Rare": 3}


def P(potion: str, character: str = "Ironclad", **kw: Any) -> Fx:
    kw.setdefault("monsters", PASSIVE)
    return Fx.new(character, potions=[potion], **kw)


def _empty_hand(potion: str) -> Result:
    fx = P(potion, hand=[])
    res = fx.drink(0)
    return verdict(
        fx.pending() is None and not fx.player["potions"],
        f"手牌为空时使用{potion}",
        {"结果": res, "待选": fx.pending(), "药水栏": fx.player["potions"]},
        "空手时仍发起选牌",
    )


@check(C, "ASHWATER")
def ashwater() -> Result:
    return _empty_hand("ASHWATER")


@check(C, "GAMBLERS_BREW")
def gamblers() -> Result:
    return _empty_hand("GAMBLERS_BREW")


@check(C, "ATTACK_POTION")
def attack1() -> Result:
    chars, deck_hit = Counter(), 0
    for s in range(1001, 1021):
        fx = P("ATTACK_POTION", character="Silent", hand=["BASH", "ANGER"], seed=s)
        fx.drink(0)
        for o in (fx.pending() or {}).get("cards", []):
            chars[gamedb()[cid(o["id"])]["character"]] += 1
            deck_hit += cid(o["id"]) in {"BASH", "ANGER"}
    ok = set(chars) == {"silent"} and deck_hit == 0
    return verdict(
        ok,
        "静默手持铁甲牌（痛击、愤怒）使用攻击药水，种子1001—1020",
        {"候选所属": dict(chars), "候选来自手牌/牌组次数": deck_hit},
        "候选不来自角色牌池",
    )


@check(C, "ATTACK_POTION", "2")
def attack2() -> Result:
    ups = []
    for s in range(1001, 1011):
        fx = P("ATTACK_POTION", hand=["STRIKE_IRONCLAD+"], seed=s)
        fx.drink(0)
        ups += [o.get("upgraded") for o in (fx.pending() or {}).get("cards", [])]
    return verdict(
        len(ups) == 30 and not any(ups),
        "手牌为升级打击，使用攻击药水，种子1001—1010",
        {"候选升级": Counter(ups)},
        "候选为升级版",
    )


@check(C, "COLORLESS_POTION")
def colorless1() -> Result:
    dup = 0
    for s in range(1001, 1061):
        fx = P("COLORLESS_POTION", seed=s)
        fx.drink(0)
        ids = [cid(o["id"]) for o in (fx.pending() or {}).get("cards", [])]
        dup += len(ids) != len(set(ids))
    return verdict(
        dup == 0, "使用无色药水，种子1001—1060", {"候选含同名次数": dup}, "候选出现同名"
    )


@check(C, "COLORLESS_POTION", "2")
def colorless2() -> Result:
    ups = []
    for s in range(1001, 1021):
        fx = P("COLORLESS_POTION", seed=s)
        fx.drink(0)
        ups += [o.get("upgraded") for o in (fx.pending() or {}).get("cards", [])]
    return verdict(
        len(ups) == 60 and not any(ups),
        "使用无色药水，种子1001—1020",
        {"候选升级": Counter(ups)},
        "候选为升级版",
    )


@check(C, "DROPLET_OF_PRECOGNITION")
def droplet1() -> Result:
    fx = P("DROPLET_OF_PRECOGNITION", hand=["DEFEND_IRONCLAD"], draw=["BASH"])
    fx.drink(0)
    ok = fx.pending() is None and "BASH" in fx.ids() and fx.ids("draw_pile") == []
    return verdict(
        ok,
        "抽牌堆只剩一张痛击时使用预知之滴",
        {"待选": fx.pending(), "手牌": fx.ids()},
        "仍要求选牌",
    )


@check(C, "DROPLET_OF_PRECOGNITION", "2")
def droplet2() -> Result:
    draw = [
        "OFFERING",
        "UPPERCUT",
        "ANGER",
        "STRIKE_IRONCLAD",
        "IMPERVIOUS",
        "SHRUG_IT_OFF",
        "DEFEND_IRONCLAD",
    ]
    fx = P("DROPLET_OF_PRECOGNITION", hand=["DEFEND_IRONCLAD"], draw=draw)
    fx.drink(0)
    opts = [cid(o["id"]) for o in (fx.pending() or {}).get("cards", [])]
    ranks = [RANK.get(gamedb()[o]["rarity"], 9) for o in opts]
    ok = len(opts) == len(draw) and ranks == sorted(ranks) and opts != draw
    return verdict(
        ok,
        "抽牌堆（顶→底）：稀有、罕见、普通、基础、稀有、普通、基础，使用预知之滴",
        {"抽牌堆": draw, "候选顺序": opts, "稀有度序": ranks},
        "候选未按稀有度排序",
    )


cannot(
    C,
    "ENTROPIC_BREW",
    "1",
    HIDDEN,
    "需要让某次药水入栏失败（栏位状态与入栏结果不一致），公开夹具无法构造入栏失败。",
)


@check(C, "FAIRY_IN_A_BOTTLE")
def fairy() -> Result:
    obs = {}
    for mx in (3, 7, 10):
        fx = Fx.new(
            "Ironclad",
            potions=["FAIRY_IN_A_BOTTLE"],
            hand=["DEFEND_IRONCLAD"],
            monsters=["NIBBIT"],
            hp=1,
            max_hp=mx,
        )
        fx.end_turn()
        obs[f"最大生命{mx}"] = fx.player["hp"]
    ok = obs == {"最大生命3": 1, "最大生命7": 2, "最大生命10": 3}
    return verdict(
        ok,
        "生命1、最大生命3／7／10时被小啃兽(12伤)击倒触发瓶中精灵",
        {"回复后生命": obs},
        "取整或保底不符",
    )


@check(C, "GLOWWATER_POTION")
def glowwater() -> Result:
    fx = P(
        "GLOWWATER_POTION",
        hand=["DEFEND_IRONCLAD"] * 3,
        draw=["STRIKE_IRONCLAD"] * 15,
        player_powers={"DARK_EMBRACE": 1},
    )
    fx.drink(0)
    ok = (
        fx.ids("exhaust_pile").count("DEFEND_IRONCLAD") == 3
        and len(fx.ids("exhaust_pile")) == 3
        and len(fx.ids()) == 10
    )
    return verdict(
        ok,
        "注入黑暗之拥（每消耗一张抽一张），手牌3防御，使用发光水",
        {"消耗堆": fx.ids("exhaust_pile"), "手牌": fx.ids()},
        "消耗中入手的牌被追加",
    )


def _kings(buff: bool) -> Result:
    fx = P(
        "KINGS_COURAGE",
        character="Regent",
        hand=["DEFEND_REGENT"],
        exhaust=["SOVEREIGN_BLADE"],
    )
    old = fx.cards("exhaust_pile")[0]
    fx.drink(0)
    blades = [
        (p, c["stable_idx"], c["base_damage"])
        for p, c in fx.all_cards()
        if c["id"] == "SOVEREIGN_BLADE"
    ]
    new = [b for b in blades if b[1] != old["stable_idx"]]
    oldb = next(b for b in blades if b[1] == old["stable_idx"])
    ok = (
        len(new) == 1
        and new[0][0] == "hand"
        and (not buff or oldb[2] > old["base_damage"])
    )
    return verdict(
        ok,
        "消耗堆已有君王之剑时使用王之勇气",
        {"剑(位置,编号,基础伤害)": blades, "原基础伤害": old["base_damage"]},
        "生成或强化范围不符",
    )


@check(C, "KINGS_COURAGE")
def kings1() -> Result:
    return _kings(False)


@check(C, "KINGS_COURAGE", "2")
def kings2() -> Result:
    return _kings(True)


@check(C, "LIQUID_MEMORIES")
def liquid1() -> Result:
    obs = {}
    for n in (0, 1, 2):
        fx = P("LIQUID_MEMORIES", hand=["DEFEND_IRONCLAD"], discard=["BASH"] * n)
        fx.drink(0)
        obs[n] = {"待选": fx.pending() is not None, "手牌": fx.ids()}
    ok = (
        obs[0]["待选"] is False
        and obs[1]["待选"] is False
        and "BASH" in obs[1]["手牌"]
        and obs[2]["待选"] is True
    )
    return verdict(ok, "液态记忆，弃牌堆0／1／2张", obs, "选牌条件不符")


@check(C, "LIQUID_MEMORIES", "2")
def liquid2() -> Result:
    fx = P("LIQUID_MEMORIES", hand=["DEFEND_IRONCLAD"] * 10, discard=["BASH"])
    fx.drink(0)
    bash = [
        (p, c.get("cost_override"), c.get("combat_vars"))
        for p, c in fx.all_cards()
        if c["id"] == "BASH"
    ]
    ok = bash and bash[0][0] == "discard_pile" and bash[0][1] == 0
    return verdict(
        bool(ok),
        "手牌已满10张，弃牌堆唯一一张痛击，使用液态记忆",
        {"痛击(位置,当前费用,变量)": bash},
        "免费被撤销或位置不符",
    )


@check(C, "OROBIC_ACID")
def orobic() -> Result:
    res = []
    for s in range(1001, 1011):
        fx = P("OROBIC_ACID", hand=[], seed=s)
        fx.drink(0)
        res.append(
            [(gamedb()[c["id"]]["type"], c["cost_override"]) for c in fx.cards()]
        )
    ok = all(
        [t for t, _ in r] == ["Attack", "Skill", "Power"] and all(x == 0 for _, x in r)
        for r in res
    )
    return partial(
        verdict(
            ok,
            "空手使用欧洛巴斯之酸，种子1001—1010，记录入手顺序与当前费用",
            {"(类型,费用)": res[:4]},
            "处理顺序或免费不符",
        ),
        "每类“完成免费设置并送入手牌后才处理下一类”的内部先后（只能观察入手顺序与最终免费）",
    )


@check(C, "POTION_OF_BINDING", "2")
def binding() -> Result:
    fx = P(
        "POTION_OF_BINDING",
        monsters=["NIBBIT", "NIBBIT"],
        enemy_hp=[300, 300],
        player_powers={"SLEIGHT_OF_FLESH": 1},
    )
    u = [m["uid"] for m in fx.w["encounter"]]
    rows = fx.traced(lambda: fx.drink(0))
    seq = [u.index(r["target_uid"]) for r in rows]
    g = P(
        "POTION_OF_BINDING",
        monsters=["NIBBIT"],
        enemy_hp=[300],
        enemy_powers=[{"ARTIFACT": 1}],
    )
    g.drink(0)
    art = g.powers(0)
    ok = (
        seq == [0, 0, 1, 1]
        and art.get("WEAK", 0) == 0
        and art.get("VULNERABLE", 0) == 1
    )
    return verdict(
        ok,
        "注入血肉戏法（每次施加负面状态造成伤害）后对两敌使用缚魂药水，读取施加顺序；另对1层人工制品敌人使用，看被挡下的是哪种减益",
        {"施加顺序(敌人序号)": seq, "人工制品敌人之后状态": art},
        "不是逐敌先虚弱后易伤",
    )


cannot(C, "RADIANT_TINCTURE", "1", COOP, "需要多人战斗中指定队友，单人夹具无法检验。")
cannot(C, "REGEN_POTION", "1", COOP, "需要多人战斗中指定队友，单人夹具无法检验。")


cannot(
    C,
    "SHIP_IN_A_BOTTLE",
    "1",
    HIDDEN,
    "无法让瓶中船的即时格挡被修正为零（注入NO_BLOCK后仍获得10格挡），无法构造断言前提。",
)
cannot(C, "SNECKO_OIL", "1", HIDDEN, "抽牌流程暂停续接的分支无法由公开动作构造。")


@check(C, "SOLDIERS_STEW")
def stew() -> Result:
    found = []
    for seed in range(1001, 1301):
        fx = P(
            "SOLDIERS_STEW",
            hand=["STRIKE_IRONCLAD", "INFERNAL_BLADE"],
            energy=9,
            seed=seed,
        )
        fx.drink(0)
        before = {c["stable_idx"] for _, c in fx.all_cards()}
        fx.play("INFERNAL_BLADE", target=None)
        new = [c for _, c in fx.all_cards() if c["stable_idx"] not in before]
        if new and "Strike" in (gamedb()[new[0]["id"]].get("tags") or []):
            old = [
                c.get("base_replay_count", 0)
                for _, c in fx.all_cards()
                if c["id"] == "STRIKE_IRONCLAD" and c["stable_idx"] in before
            ]
            found.append((seed, new[0]["id"], new[0].get("base_replay_count", 0), old))
            if len(found) >= 3:
                break
    ok = len(found) >= 1 and all(r == 0 and o == [1] for _, _, r, o in found)
    return verdict(
        ok,
        "使用士兵炖汤后打出地狱之刃，直到随机生成一张带“打击”标签的攻击牌（种子1001起）",
        {"(种子,新生成牌,新牌重放,原打击重放)": found},
        "新生成的打击牌获得了重放",
        "以复制方式（双持）得到的打击会连同重放一起复制，不属于断言所说的自动附加。",
    )


@check(C, "BLOOD_POTION")
def blood() -> Result:
    obs = {}
    for mx in (4, 9, 80):
        fx = P("BLOOD_POTION", hand=["DEFEND_IRONCLAD"], hp=1, max_hp=mx)
        fx.drink(0)
        obs[f"最大生命{mx}"] = fx.player["hp"] - 1
    ok = obs == {"最大生命4": 0, "最大生命9": 1, "最大生命80": 16}
    return verdict(
        ok, "生命1、最大生命4／9／80时使用鲜血药水", {"回复量": obs}, "取整或保底不符"
    )


@check(C, "TOUCH_OF_INSANITY")
def insanity() -> Result:
    fx = P("TOUCH_OF_INSANITY", hand=["BASH", "ANGER", "ANGER"])
    fx.drink(0)
    bash = next(c for c in fx.cards() if c["id"] == "BASH")
    ok = fx.pending() is None and bash["cost_override"] == 0
    return verdict(
        ok,
        "手牌：痛击(2费) + 两张0费愤怒（非合格候选），使用癫狂之触",
        {"待选": fx.pending(), "痛击当前费用": bash["cost_override"]},
        "单一候选仍弹出选牌",
    )


def _potion_decay(potion: str, power: str) -> Result:
    fx = P(potion, hand=["DEFEND_IRONCLAD"], enemy_hp=[300])
    fx.drink(0, target=0)
    a = fx.power(power, 0)
    fx.end_turn()
    b = fx.power(power, 0)
    return verdict(
        a == 3 and b == 2,
        f"对原本没有{power}的空行动敌人使用{potion}，结束回合",
        {"施加后": a, "下回合": b},
        "首次衰减被跳过",
    )


@check(C, "VULNERABLE_POTION")
def vuln_potion() -> Result:
    return _potion_decay("VULNERABLE_POTION", "VULNERABLE")


@check(C, "WEAK_POTION")
def weak_potion() -> Result:
    return _potion_decay("WEAK_POTION", "WEAK")


_unused = (apply_order, hits)
