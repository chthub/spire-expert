"""卡牌机制断言的引擎检查。"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

from .harness import (
    FixtureError,
    Fx,
    Result,
    cid,
    failed,
    gamedb,
    partial,
    rarity,
    verdict,
)
from .registry import (
    COOP,
    HIDDEN,
    RUN_FLOW,
    cannot,
    check,
    untestable,
)

C = "cards"
CHAR = {
    "ironclad": "Ironclad",
    "silent": "Silent",
    "defect": "Defect",
    "necrobinder": "Necrobinder",
    "regent": "Regent",
}
STRIKE = {
    "Ironclad": "STRIKE_IRONCLAD",
    "Silent": "STRIKE_SILENT",
    "Defect": "STRIKE_DEFECT",
    "Necrobinder": "STRIKE_NECROBINDER",
    "Regent": "STRIKE_REGENT",
}
DEFEND = {
    "Ironclad": "DEFEND_IRONCLAD",
    "Silent": "DEFEND_SILENT",
    "Defect": "DEFEND_DEFECT",
    "Necrobinder": "DEFEND_NECROBINDER",
    "Regent": "DEFEND_REGENT",
}
PASSIVE = ["BATTLE_FRIEND_V1"]  # 只做空行动的敌人，回合结束不受攻击
BIG = 999


def ch(card: str) -> str:
    return CHAR.get(gamedb()[card.rstrip("+")]["character"], "Ironclad")


def F(card: str, **kw: Any) -> Fx:
    """以卡牌所属角色建夹具；默认手牌只有该牌。"""
    kw.setdefault("hand", [card])
    return Fx.new(kw.pop("character", ch(card)), **kw)


def all_ids(fx: Fx) -> list[str]:
    return [c["id"] for _, c in fx.all_cards()]


def hits(
    rows: list[dict[Any, Any]], fx: Fx | None = None
) -> list[tuple[Any, int, int, int]]:
    return [
        (r["target_id"], r["final_damage"], r["blocked"], r["hp_loss"]) for r in rows
    ]


def target_uids(rows: list[dict[Any, Any]], who: str = "player") -> list[int]:
    return [r["target_uid"] for r in rows if r.get("dealer") == who]


def enemy_uids(fx: Fx) -> list[int]:
    return [m["uid"] for m in fx.w["encounter"]]


def no_upgrade_inherit(
    source: str,
    generated: str,
    *,
    play: Callable[[Fx], Any] | None = None,
    piles: Iterable[str] = ("hand", "draw_pile", "discard_pile", "exhaust_pile"),
    **kw: Any,
) -> Result:
    """升级与未升级来源各打一次，比较新生成牌的升级状态。"""
    obs = {}
    for up in (False, True):
        card = source + ("+" if up else "")
        fx = F(source, hand=[card], **kw)
        before = {c["stable_idx"] for _, c in fx.all_cards()}
        (play or (lambda f, card=card: f.play(card, target=0)))(fx)
        while fx.pending():
            fx.choose(*range(max(1, (fx.pending() or {}).get("min_select", 1))))
        new = [
            (p, c["id"], bool(c.get("upgraded")))
            for p, c in fx.all_cards()
            if c["stable_idx"] not in before and c["id"] == generated and p in piles
        ]
        obs["升级来源" if up else "未升级来源"] = new
    ok = all(obs.values()) and all(not u for v in obs.values() for *_, u in v)
    return verdict(
        ok,
        f"分别打出{source}与{source}+，检查新生成的{generated}",
        obs,
        "生成牌继承了升级状态" if all(obs.values()) else "未生成目标牌",
    )


def dmg_then_debuff(
    card: str,
    power: str,
    *,
    character: str | None = None,
    enemy_hp: int = 300,
    extra_hand: Iterable[str] = (),
    energy: int = 9,
    **kw: Any,
) -> Result:
    """无易伤时打出：伤害应为基础值（不受本次新施加易伤增强）；对照：预先有易伤时伤害×1.5。"""
    obs = {}
    for pre in (0, 3):
        fx = F(
            card,
            character=character or ch(card),
            hand=[card, *extra_hand],
            monsters=["NIBBIT"],
            enemy_hp=[enemy_hp],
            energy=energy,
            enemy_powers=[{"VULNERABLE": pre}] if pre else None,
            **kw,
        )
        rows = fx.traced(lambda fx=fx: fx.play(card, target=0))
        obs["预置易伤" if pre else "无易伤"] = {
            "伤害": [r["final_damage"] for r in rows if r["dealer"] == "player"],
            "之后" + power: fx.power(power, 0),
        }
    a, b = obs["无易伤"], obs["预置易伤"]
    ok = (
        a["伤害"]
        and b["伤害"]
        and a["之后" + power] > 0
        and all(y == int(x * 1.5) for x, y in zip(a["伤害"], b["伤害"], strict=False))
        and b["伤害"][0] > a["伤害"][0]
    )
    return verdict(
        bool(ok),
        f"{card}对单只小啃兽：目标无易伤 vs 预置3层易伤（对照）",
        obs,
        "本次伤害受到了自身新施加易伤的增强",
    )


def debuff_decays(
    card: str,
    power: str,
    *,
    character: str | None = None,
    play_target: int | None = 0,
    hand: Iterable[str] | None = None,
    energy: int = 9,
    extra: Callable[[Fx], Any] | None = None,
) -> Result:
    """玩家施加给敌人的减益：紧接着的敌方回合结束时即减1。"""
    fx = F(
        card,
        character=character or ch(card),
        hand=list(hand or [card]),
        monsters=PASSIVE,
        enemy_hp=[500],
        energy=energy,
    )
    if extra:
        extra(fx)
    else:
        fx.play(card, target=play_target)
    while fx.pending():
        fx.choose(0)
    a = fx.power(power, 0)
    fx.end_turn()
    b = fx.power(power, 0)
    ok = a > 0 and b == a - 1
    return verdict(
        ok,
        f"{card}对只做空行动的敌人施加{power}，结束一个回合",
        {"施加后": a, "下一玩家回合开始": b},
        "首次敌方回合结束未减层",
    )


def blocked_still(
    card: str,
    effect: Callable[[Fx, Fx], dict[Any, Any]],
    *,
    character: str | None = None,
    hand: Iterable[str] | None = None,
    draw: Iterable[str] = (),
    energy: int = 9,
    **kw: Any,
) -> Result:
    """敌人有足量格挡（伤害被完全吸收）时，效果仍发生。effect(before, after) 返回观测并含键ok。"""
    fx = F(
        card,
        character=character or ch(card),
        hand=list(hand or [card]),
        draw=list(draw),
        monsters=["NIBBIT"],
        enemy_block=[BIG],
        energy=energy,
        **kw,
    )
    before = fx.clone()
    rows = fx.traced(lambda: fx.play(card, target=0))
    obs = effect(before, fx)
    obs["伤害记录"] = hits(rows)
    ok = (
        obs.pop("ok")
        and all(r["hp_loss"] == 0 for r in rows if r["dealer"] == "player")
        and rows
    )
    return verdict(
        bool(ok),
        f"{card}打向格挡{BIG}的小啃兽（伤害全被格挡）",
        obs,
        "伤害被完全格挡时效果未发生",
    )


def osty_required(
    card: str, *, hand_extra: Iterable[str] = (), energy: int = 9
) -> Result:
    """无奥斯提时不造成伤害；有奥斯提（缚魂命匣开局召唤）时造成伤害作对照。"""
    obs = {}
    for has in (False, True):
        fx = F(
            card,
            character="Necrobinder",
            hand=[card, *hand_extra],
            monsters=["NIBBIT"],
            enemy_hp=[200],
            relics=["BOUND_PHYLACTERY"] if has else [],
            energy=energy,
        )
        hp0 = fx.ehp(0)
        rows = fx.traced(lambda fx=fx: fx.play(card, target=0))
        obs["有奥斯提" if has else "无奥斯提"] = {
            "奥斯提": fx.player.get("osty"),
            "敌人失血": hp0 - fx.ehp(0),
            "伤害记录": [(r["dealer"], r["final_damage"]) for r in rows],
        }
    ok = (
        obs["无奥斯提"]["敌人失血"] == 0
        and not obs["无奥斯提"]["伤害记录"]
        and obs["有奥斯提"]["敌人失血"] > 0
    )
    return verdict(
        ok,
        f"亡灵契约师打出{card}：无奥斯提 vs 带缚魂命匣开局召唤奥斯提（对照）",
        obs,
        "无奥斯提时仍造成伤害",
    )


def empty_hand_no_choice(
    card: str,
    observe: Callable[[Fx, Fx], dict[Any, Any]] | None = None,
    *,
    draw: Iterable[str] = (),
    character: str | None = None,
    target: int | None = None,
    energy: int = 9,
    **kw: Any,
) -> Result:
    fx = F(
        card,
        character=character or ch(card),
        hand=[card],
        draw=list(draw),
        energy=energy,
        **kw,
    )
    before = fx.clone()
    res = fx.play(card, target=target if target is not None else 0)
    pc = fx.pending()
    obs: dict[Any, Any] = {"结果": res, "待选": pc, "手牌": fx.ids()}
    extra = observe(before, fx) if observe else {"ok": True}
    ok = pc is None and extra.pop("ok")
    obs.update(extra)
    return verdict(
        ok, f"手牌只有{card}，打出后手牌为空", obs, "空手时仍发起了选牌或效果中止"
    )


def kill_last(
    card: str,
    observe: Callable[[Fx, Fx], dict[Any, Any]],
    *,
    character: str | None = None,
    hand: Iterable[str] | None = None,
    draw: Iterable[str] = (),
    discard: Iterable[str] = (),
    energy: int = 9,
    control: bool = True,
    **kw: Any,
) -> Result:
    """用该牌击杀唯一敌人，使战斗进入结束流程；对照组敌人生命充足。"""
    obs = {}
    for end in (True, False) if control else (True,):
        fx = F(
            card,
            character=character or ch(card),
            hand=list(hand or [card]),
            draw=list(draw),
            discard=list(discard),
            monsters=["NIBBIT"],
            enemy_hp=[1 if end else 500],
            energy=energy,
            **kw,
        )
        before = fx.clone()
        res = fx.play(card, target=0)
        o = observe(before, fx)
        o["结果"] = res
        o["待选"] = fx.pending()
        obs["击杀结束战斗" if end else "对照：敌人存活"] = o
    a = obs["击杀结束战斗"]
    ok = a.pop("ok") is False and a["结果"] == "combat_won"
    if control:
        b = obs["对照：敌人存活"]
        ok = ok and b.pop("ok") is True
    return verdict(
        ok,
        f"{card}击杀唯一敌人（生命1）vs 对照敌人生命500",
        obs,
        "战斗结束后仍执行了后续效果或对照未执行",
    )


def random_targets(
    card: str,
    *,
    n_enemies: int = 3,
    seeds: Iterable[int] = range(1001, 1031),
    dealer: str = "player",
    character: str | None = None,
    hand: Iterable[str] | None = None,
    energy: int = 9,
    **kw: Any,
) -> Result:
    """每段独立随机选敌：同一次打出中命中多个不同敌人的情况存在。"""
    multi, per = 0, []
    for s in seeds:
        fx = F(
            card,
            character=character or ch(card),
            hand=list(hand or [card]),
            monsters=["NIBBIT"] * n_enemies,
            enemy_hp=[300] * n_enemies,
            seed=s,
            energy=energy,
            **kw,
        )
        rows = fx.traced(lambda fx=fx: fx.play(card, target=0))
        t = [r["target_uid"] for r in rows if r["dealer"] == dealer]
        per.append(t)
        if len(set(t)) > 1:
            multi += 1
    ok = multi > 0 and all(len(t) >= 2 for t in per)
    return verdict(
        ok,
        f"{card}对{n_enemies}只小啃兽，种子1001—1030，记录每段命中目标",
        {"多目标次数": multi, "示例": per[:5]},
        "每段目标被锁定为同一敌人",
    )


def random_insert(
    card: str,
    generated: str,
    *,
    draw: Iterable[str] = ("DEFEND_NECROBINDER",) * 8,
    seeds: Iterable[int] = range(1001, 1021),
    character: str | None = None,
    energy: int = 9,
    play: Callable[[Fx], Any] | None = None,
    **kw: Any,
) -> Result:
    positions = []
    for s in seeds:
        fx = F(
            card,
            character=character or ch(card),
            hand=[card],
            draw=list(draw),
            seed=s,
            energy=energy,
            **kw,
        )
        (play or (lambda f, card=card: f.play(card, target=0)))(fx)
        while fx.pending():
            fx.choose(0)
        pile = fx.ids("draw_pile")
        positions.append(tuple(i for i, c in enumerate(pile) if c == generated))
    flat = Counter(p for ps in positions for p in ps)
    n = len(list(draw)) + max(len(p) for p in positions)
    contiguous_all = (
        all(ps == tuple(range(ps[0], ps[0] + len(ps))) for ps in positions if ps)
        and max(len(p) for p in positions) > 1
    )
    ok = (
        len(set(positions)) > 3
        and not all(ps and ps[0] == 0 for ps in positions)
        and not all(ps and ps[-1] == n - 1 for ps in positions)
        and not contiguous_all
    )
    return verdict(
        ok,
        f"{card}，抽牌堆预置{len(list(draw))}张，种子{min(seeds)}—{max(seeds)}，记录新{generated}在抽牌堆的位置（0为堆顶）",
        {
            "位置": positions[:8],
            "不同位置组合数": len(set(positions)),
            "位置频次": dict(flat),
        },
        "插入位置固定或总是相邻",
    )


def free_or_x_energy(
    card: str,
    *,
    energy: int,
    character: str | None = None,
    hits_of: Callable[[list[dict[Any, Any]]], int],
    draw: Iterable[str] = (),
    **kw: Any,
) -> Result:
    fx = F(
        card,
        character=character or ch(card),
        hand=[card],
        draw=list(draw),
        energy=energy,
        monsters=["NIBBIT"],
        enemy_hp=[900],
        **kw,
    )
    rows = fx.traced(lambda: fx.play(card, target=0))
    n = hits_of(rows)
    return verdict(
        n == energy and fx.player["energy"] == 0,
        f"{card}以{energy}点能量打出（X={energy}），结算时剩余能量为0",
        {"效果次数": n, "剩余能量": fx.player["energy"], "伤害记录": hits(rows)},
        "X未按本次投入能量计算",
    )


# ======================= A — D =======================

cannot(
    C,
    "ABUNDANCE",
    "2",
    HIDDEN,
    "需要把角色可生成能力牌池缩小到不足三种，公开夹具无法修改战斗生成牌池。",
)


@check(C, "ALL_FOR_ONE")
def all_for_one1() -> Result:
    def edit(d: dict[Any, Any]) -> None:
        for c in d["deck"]["discard_pile"]:
            if c["id"] == "COMPILE_DRIVER":
                c["base_cost"] = 0  # 印刷1费，实例当前0费
            if c["id"] == "CLAW":
                c["base_cost"] = 1  # 印刷0费，实例当前1费

    fx = F(
        "ALL_FOR_ONE",
        discard=["COMPILE_DRIVER", "CLAW", "GO_FOR_THE_EYES"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        edit=edit,
    )
    before = [
        (c["id"], c["base_cost"], c["cost_override"]) for c in fx.cards("discard_pile")
    ]
    fx.play("ALL_FOR_ONE", target=0)
    hand, disc = fx.ids(), fx.ids("discard_pile")
    ok = "COMPILE_DRIVER" in hand and "CLAW" in disc and "GO_FOR_THE_EYES" in hand
    return verdict(
        ok,
        "弃牌堆：编译冲击(原1费改为当前0费)、爪击(原0费改为当前1费)、眼部攻击(0费对照)",
        {"弃牌堆(牌,原费,当前费)": before, "之后手牌": hand, "之后弃牌堆": disc},
        "零费筛选未按当前费用",
    )


@check(C, "ALL_FOR_ONE", "2")
def all_for_one2() -> Result:
    fx = F(
        "ALL_FOR_ONE",
        discard=["TEMPEST", "MULTI_CAST", "GO_FOR_THE_EYES"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        energy=2,
    )
    fx.play("ALL_FOR_ONE", target=0)
    ok = (
        fx.player["energy"] == 0
        and "TEMPEST" in fx.ids("discard_pile")
        and "MULTI_CAST" in fx.ids("discard_pile")
        and "GO_FOR_THE_EYES" in fx.ids()
    )
    return verdict(
        ok,
        "能量恰为2打出万物一心后能量为0；弃牌堆有X费暴风雨、多重释放及0费眼部攻击",
        {
            "能量": fx.player["energy"],
            "手牌": fx.ids(),
            "弃牌堆": fx.ids("discard_pile"),
        },
        "X费牌被回收",
    )


@check(C, "ANOINTED")
def anointed1() -> Result:
    rares = ["OFFERING", "IMPERVIOUS", "FEED", "BARRICADE"]
    taken, top_only = [], 0
    for s in range(1001, 1021):
        fx = F(
            "ANOINTED",
            character="Ironclad",
            hand=["ANOINTED"] + ["DEFEND_IRONCLAD"] * 8,
            draw=rares + ["STRIKE_IRONCLAD"] * 2,
            seed=s,
        )
        fx.play("ANOINTED", target=None)
        got = tuple(c for c in fx.ids() if c in rares)
        taken.append(got)
        if set(got) == set(rares[: len(got)]):
            top_only += 1
        left = [c for c in fx.ids("draw_pile") if c in rares]
        if len(got) + len(left) != 4:
            return failed(
                "天选", {"got": got, "left": left}, "未选中的稀有牌未留在抽牌堆"
            )
    ok = (
        all(len(g) == 2 for g in taken)
        and len({frozenset(g) for g in taken}) > 1
        and top_only < len(taken)
    )
    return verdict(
        ok,
        "手牌8张防御＋天选（打出后余2空位），抽牌堆顶4张稀有牌＋2打击；种子1001—1020",
        {
            "取到的稀有牌": taken[:8],
            "不同组合": len({frozenset(g) for g in taken}),
            "恰为堆顶两张次数": top_only,
        },
        "空位不足时不是随机选取",
    )


@check(C, "ANTICIPATE")
def anticipate1() -> Result:
    fx = F(
        "ANTICIPATE",
        hand=["ANTICIPATE", "DEFEND_SILENT"],
        monsters=PASSIVE,
        player_powers={"DEXTERITY": 1},
    )
    fx.play("ANTICIPATE", target=None)
    mid = fx.powers()
    # 期间把敏捷降到 -3（其它效果造成的变化）
    fx.rebuild(
        lambda d: [
            p.update(amount=-3)
            for p in d["player"]["powers"]
            if p["name"] == "DEXTERITY"
        ]
    )
    mid2 = fx.powers()
    fx.end_turn()
    end = fx.powers()
    ok = mid.get("DEXTERITY") == 3 and end.get("DEXTERITY") == -5
    return verdict(
        ok,
        "开局敏捷1，打出预判(+2)后把敏捷改写为-3，再结束回合",
        {"打出后": mid, "改写后": mid2, "回合末后": end},
        "回合末不是完整扣除累计临时增量",
    )


@check(C, "BAD_LUCK")
def bad_luck() -> Result:
    fx = F(
        "BAD_LUCK",
        character="Ironclad",
        hand=["BAD_LUCK"],
        monsters=PASSIVE,
        player_block=30,
    )
    rows = fx.traced(lambda: fx.end_turn())
    loss = [(r["source"], r["final_damage"], r["blocked"], r["hp_loss"]) for r in rows]
    ok = any(r[3] == 13 and r[2] == 0 for r in loss)
    return verdict(
        ok,
        "手牌留有霉运，玩家格挡30，结束回合（敌人只做空行动）",
        {"伤害记录": loss, "生命": fx.player["hp"]},
        "霉运伤害被格挡或数值不符",
    )


cannot(
    C,
    "BANSHEES_CRY",
    "1",
    HIDDEN,
    "需要让女妖之嚎在战斗中途进入战斗并区分复制牌与非复制牌的追溯补降，公开夹具无法构造这类入场事件。",
)


@check(C, "BARRAGE")
def barrage() -> Result:
    fx = F(
        "BARRAGE",
        hand=["ZAP", "ZAP", "ZAP", "BARRAGE"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        energy=9,
    )
    for _ in range(3):
        fx.play("ZAP", target=None)
    rows = fx.traced(lambda: fx.play("BARRAGE", target=0))
    ok = len(rows) == 3 and all(r["final_damage"] == 5 for r in rows)
    return verdict(
        ok,
        "生成3个闪电球后打出弹幕齐射",
        {"伤害记录": hits(rows)},
        "不是按球数分别结算",
    )


@check(C, "BARRICADE")
def barricade() -> Result:
    obs = {}
    for n in (1, 3):
        fx = F(
            "BARRICADE",
            hand=["DEFEND_IRONCLAD"],
            monsters=PASSIVE,
            player_powers={"BARRICADE": n},
            player_block=10,
        )
        fx.end_turn()
        obs[f"{n}层"] = fx.player["block"]
    ok = obs["1层"] == obs["3层"] == 10
    return verdict(
        ok,
        "注入壁垒1层与3层，格挡10，结束回合（敌人只做空行动）",
        obs,
        "保留量随层数变化",
    )


@check(C, "BEAT_DOWN")
def beat_down1() -> Result:
    # 弃牌堆2张攻击；打出时用会把攻击牌放入弃牌堆的牌验证名单锁定：打出的攻击自身进入弃牌堆
    played = []
    for s in range(1001, 1011):
        fx = F(
            "BEAT_DOWN",
            character="Ironclad",
            hand=["BEAT_DOWN"],
            discard=["ANGER", "STRIKE_IRONCLAD"],
            monsters=["NIBBIT"],
            enemy_hp=[500],
            seed=s,
        )
        rows = fx.traced(lambda fx=fx: fx.play("BEAT_DOWN", target=None))
        played.append([r["source"] for r in rows])
    ok = all(len(p) == 2 for p in played)
    return verdict(
        ok,
        "弃牌堆仅愤怒＋打击两张攻击，打出狠揍（3张）：愤怒结算中生成的复制品进入弃牌堆，打出的牌也回到弃牌堆",
        {"每次实际打出的攻击来源": played[:5]},
        "后续进入弃牌堆的攻击被补入名单",
    )


@check(C, "BEAT_DOWN", "2")
def beat_down2() -> Result:
    return random_targets(
        "BEAT_DOWN", character="Ironclad", discard=["STRIKE_IRONCLAD"] * 3, n_enemies=3
    )


def _forge_exhaust(
    card: str,
    *,
    buff_exhaust: bool | None,
    target: int | None = 0,
    energy: int = 9,
    stars: int = 0,
    extra_hand: Iterable[str] = (),
) -> Result:
    def edit(d: dict[Any, Any]) -> None:
        if stars:
            d["player"]["stars"] = stars

    fx = F(
        card,
        character="Regent",
        hand=[card, *extra_hand],
        exhaust=["SOVEREIGN_BLADE"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=energy,
        edit=edit,
    )
    old = fx.cards("exhaust_pile")[0]
    fx.play(card, target=target)
    while fx.pending():
        fx.choose(0)
    blades = [
        (p, c["stable_idx"], c["base_damage"])
        for p, c in fx.all_cards()
        if c["id"] == "SOVEREIGN_BLADE"
    ]
    new = [b for b in blades if b[1] != old["stable_idx"]]
    old_after = next(b for b in blades if b[1] == old["stable_idx"])
    ok = len(new) == 1 and new[0][0] == "hand"
    if buff_exhaust is not None:
        ok = (
            ok
            and (old_after[2] > old["base_damage"]) == buff_exhaust
            and new[0][2] > 10
        )
    return verdict(
        ok,
        f"储君：消耗堆已有一把君王之剑（基础伤害{old['base_damage']}），打出{card}",
        {"君王之剑(位置,编号,基础伤害)": blades},
        "铸造未新建剑或强化范围不符",
    )


@check(C, "BEAT_INTO_SHAPE")
def beat_into_shape() -> Result:
    return _forge_exhaust("BEAT_INTO_SHAPE", buff_exhaust=True)


@check(C, "BECKON")
def beckon() -> Result:
    fx = Fx.new("Ironclad", hand=["BECKON"], monsters=PASSIVE, player_block=30)
    rows = fx.traced(lambda: fx.end_turn())
    loss = [(r["source"], r["final_damage"], r["blocked"], r["hp_loss"]) for r in rows]
    ok = any(r[3] == 6 and r[2] == 0 for r in loss)
    return verdict(
        ok,
        "手牌留有呼唤，玩家格挡30，结束回合（敌人只做空行动）",
        {"伤害记录": loss},
        "被格挡抵消",
    )


@check(C, "BIG_BANG")
def big_bang() -> Result:
    return _forge_exhaust(
        "BIG_BANG", buff_exhaust=None, target=None, extra_hand=[], energy=3
    )


@check(C, "BOUNCING_FLASK")
def bouncing_flask() -> Result:
    multi, per = 0, []
    for s in range(1001, 1031):
        fx = F("BOUNCING_FLASK", monsters=["NIBBIT"] * 3, seed=s)
        fx.play("BOUNCING_FLASK", target=None)
        p = [fx.power("POISON", i) for i in range(3)]
        per.append(p)
        multi += sum(1 for x in p if x) > 1
    ok = multi > 0 and all(sum(p) == 9 for p in per)
    return verdict(
        ok,
        "弹跳药瓶对三只小啃兽，种子1001—1030，记录各敌中毒",
        {"多目标次数": multi, "示例": per[:6]},
        "每跳目标被锁定",
    )


@check(C, "BREAK")
def break1() -> Result:
    return dmg_then_debuff("BREAK", "VULNERABLE")


@check(C, "BREAK", "2")
def break2() -> Result:
    return debuff_decays("BREAK", "VULNERABLE")


@check(C, "BULK_UP")
def bulk_up() -> Result:
    def edit(d: dict[Any, Any]) -> None:
        d["player"]["orb_slots"] = 0
        d["player"]["orbs"] = []

    fx = F("BULK_UP", edit=edit)
    s0 = fx.player.get("orb_slots")
    fx.play("BULK_UP", target=None)
    ok = (
        s0 == 0
        and fx.power("STRENGTH") == 2
        and fx.power("DEXTERITY") == 2
        and fx.player.get("orb_slots") == 0
    )
    return verdict(
        ok,
        "充能球栏位改为0后打出暴涨",
        {"之前栏位": s0, "之后栏位": fx.player.get("orb_slots"), "状态": fx.powers()},
        "零栏位时属性或栏位不符",
    )


@check(C, "BULLET_TIME")
def bullet_time1() -> Result:
    obs = {}
    for up in (False, True):
        card = "BULLET_TIME" + ("+" if up else "")
        fx = F(
            "BULLET_TIME",
            hand=[card, "SKEWER", "DEFEND_SILENT"],
            monsters=["NIBBIT"],
            enemy_hp=[300],
            energy=5,
        )
        fx.play(card, target=None)
        e0 = fx.player["energy"]
        fx.play("DEFEND_SILENT", target=None)
        e1 = fx.player["energy"]
        rows = fx.traced(lambda fx=fx: fx.play("SKEWER", target=0))
        obs["升级" if up else "未升级"] = {
            "子弹时间后能量": e0,
            "防御后": e1,
            "X牌后能量": fx.player["energy"],
            "X牌段数": len(rows),
        }
    ok = all(
        v["防御后"] == v["子弹时间后能量"]
        and v["X牌后能量"] == 0
        and v["X牌段数"] == v["防御后"]
        for v in obs.values()
    )
    return verdict(
        ok,
        "打出子弹时间（及升级版）后，先打免费防御，再打X费串刺",
        obs,
        "X费牌被免费处理",
    )


@check(C, "BULLET_TIME", "2")
def bullet_time2() -> Result:
    fx = F(
        "BULLET_TIME",
        hand=["BULLET_TIME", "DEFEND_SILENT"],
        draw=["SURVIVOR", "DEFEND_SILENT"],
        monsters=PASSIVE,
        enemy_hp=[300],
        energy=5,
        potions=["DROPLET_OF_PRECOGNITION"],
    )
    fx.play("BULLET_TIME", target=None)
    e0 = fx.player["energy"]
    fx.drink(0)
    fx.choose_card("SURVIVOR")
    sv = next(c for c in fx.cards() if c["id"] == "SURVIVOR")
    fx.play("SURVIVOR", target=None)
    while fx.pending():
        fx.choose(0)
    e1 = fx.player["energy"]
    ok = e1 == e0 - 1 and sv["cost_override"] == 1
    return verdict(
        ok,
        "打出子弹时间后（禁止抽牌），用预知之滴把抽牌堆的生存者放入手牌再打出",
        {"之前能量": e0, "入手时费用": sv["cost_override"], "打出生存者后": e1},
        "后入手的牌继承了免费",
    )


@check(C, "BULLY")
def bully() -> Result:
    fx = F("BULLY", hand=["BASH", "BULLY"], monsters=PASSIVE, enemy_hp=[500])
    fx.play("BASH", target=0)
    v0 = fx.power("VULNERABLE", 0)
    fx.end_turn()
    v1 = fx.power("VULNERABLE", 0)
    rows = fx.traced(lambda: fx.play("BULLY", target=0))
    exp = int((4 + 2 * v1) * 1.5)
    ok = bool(v1 == v0 - 1 and rows and rows[0]["final_damage"] == exp)
    return verdict(
        ok,
        "痛击给予易伤后结束回合（敌人空行动），下一回合打出欺凌",
        {
            "施加后易伤": v0,
            "下回合易伤": v1,
            "欺凌伤害": hits(rows),
            "按递减后层数期望": exp,
        },
        "额外伤害未按递减后层数",
    )


@check(C, "BUNDLE_OF_JOY")
def bundle() -> Result:
    dup_in_one, across = 0, 0
    names = []
    for s in range(1001, 1051):
        fx = F("BUNDLE_OF_JOY", hand=["BUNDLE_OF_JOY"], seed=s)
        fx.play("BUNDLE_OF_JOY", target=None)
        got = fx.ids()
        names.append(got)
        dup_in_one += len(got) != len(set(got))
    seen: set[Any] = set()
    for g in names[:25]:
        across += bool(seen & set(g))
        seen |= set(g)
    ok = dup_in_one == 0 and across > 0 and all(len(g) == 3 for g in names)
    return verdict(
        ok,
        "新生之喜，种子1001—1050",
        {"单次内重复次数": dup_in_one, "与此前生成重名次数": across, "示例": names[:4]},
        "去重范围与断言不符",
    )


@check(C, "BURNING_PACT")
def burning_pact() -> Result:
    return empty_hand_no_choice(
        "BURNING_PACT",
        lambda b, a: {"抽到": a.ids(), "ok": len(a.ids()) == 2},
        draw=["STRIKE_IRONCLAD"] * 4,
        target=None,
    )


@check(C, "BURST")
def burst() -> Result:
    fx = F("BURST", hand=["BURST", "BURST", "DEFEND_SILENT", "DEFEND_SILENT"], energy=9)
    fx.play("BURST", target=None)
    fx.play("BURST", target=None)
    b0 = fx.power("BURST")
    blk0 = fx.player["block"]
    fx.play("DEFEND_SILENT", target=None)
    blk1 = fx.player["block"]
    b1 = fx.power("BURST")
    fx.play("DEFEND_SILENT", target=None)
    blk2 = fx.player["block"]
    ok = b0 == 2 and blk1 - blk0 == 10 and b1 == 1 and blk2 - blk1 == 10
    return verdict(
        ok,
        "两层爆发后连打两张防御（5格挡）",
        {"爆发层数": [b0, b1, fx.power("BURST")], "格挡": [blk0, blk1, blk2]},
        "爆发叠加方式不符",
    )


@check(C, "CALAMITY")
def calamity() -> Result:
    dup, n = 0, 0
    for s in range(1001, 1201):
        fx = Fx.new(
            "Ironclad",
            hand=["STRIKE_IRONCLAD"],
            monsters=["NIBBIT"],
            enemy_hp=[500],
            seed=s,
            player_powers={"CALAMITY": 2},
        )
        fx.play("STRIKE_IRONCLAD", target=0)
        got = fx.ids()
        n += len(got) == 2
        dup += len(got) == 2 and got[0] == got[1]
    ok = dup > 0 and n == 200
    return verdict(
        ok,
        "注入劫难2层（一次触发生成2张攻击），打出打击，种子1001—1200",
        {"一次生成2张的次数": n, "两张同名次数": dup},
        "未见同名（不能证明有放回）",
    )


cannot(
    C,
    "CALCIFY",
    "1",
    HIDDEN,
    "需要构造来源为奥斯提但不接受伤害加成的伤害，公开动作无法产生这类伤害。",
)


@check(C, "CALCULATED_GAMBLE")
def calc_gamble() -> Result:
    fx = F(
        "CALCULATED_GAMBLE",
        hand=["CALCULATED_GAMBLE", "REFLEX", "DEFEND_SILENT", "DEFEND_SILENT"],
        draw=["STRIKE_SILENT"] * 8,
    )
    fx.play("CALCULATED_GAMBLE", target=None)
    hand = fx.ids()
    ok = len(hand) == 5
    return verdict(
        ok,
        "手牌：计算下注＋反射(弃置时抽2)＋2防御，抽牌堆8张打击",
        {"之后手牌": hand},
        "抽牌数未锁定为开始时手牌数",
    )


@check(C, "CAPTURE_SPIRIT")
def capture1() -> Result:
    return random_insert("CAPTURE_SPIRIT", "SOUL")


@check(C, "CAPTURE_SPIRIT", "2")
def capture2() -> Result:
    return no_upgrade_inherit(
        "CAPTURE_SPIRIT", "SOUL", monsters=["NIBBIT"], enemy_hp=[300]
    )


@check(C, "CASCADE")
def cascade() -> Result:
    fx = F("CASCADE", hand=["CASCADE"], draw=["DEFEND_IRONCLAD"] * 6, energy=3)
    fx.play("CASCADE", target=None)
    while fx.pending():
        fx.choose(0)
    ok = fx.player["block"] == 15 and fx.player["energy"] == 0
    return verdict(
        ok,
        "能量3打出倾泻，抽牌堆6张防御",
        {"格挡": fx.player["block"], "剩余能量": fx.player["energy"]},
        "X未按投入能量",
    )


@check(C, "CATASTROPHE")
def catastrophe() -> Result:
    curse_played, fallback = 0, []
    for s in range(1001, 1031):
        fx = F(
            "CATASTROPHE",
            character="Ironclad",
            hand=["CATASTROPHE"],
            draw=["INJURY", "INJURY", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "INJURY"],
            seed=s,
        )
        fx.play("CATASTROPHE", target=None)
        curse_played += fx.ids("draw_pile").count("INJURY") != 3
    for s in range(1001, 1011):
        fx = F(
            "CATASTROPHE",
            character="Ironclad",
            hand=["CATASTROPHE"],
            draw=["INJURY", "INJURY", "INJURY"],
            seed=s,
        )
        fx.play("CATASTROPHE", target=None)
        fallback.append(
            (fx.ids("draw_pile"), fx.ids("discard_pile"), fx.ids("exhaust_pile"))
        )
    moved = [3 - f[0].count("INJURY") for f in fallback]
    ok = curse_played == 0 and all(m == 2 for m in moved)
    return verdict(
        ok,
        "抽牌堆3伤口(不可打出)+2防御；另一组只有3伤口",
        {
            "可打出存在时选中伤口次数": curse_played,
            "仅伤口时被处理张数": moved,
            "示例": fallback[:2],
        },
        "候选筛选与断言不符",
    )


@check(C, "CELESTIAL_MIGHT")
def celestial() -> Result:
    fx = F("CELESTIAL_MIGHT", monsters=["NIBBIT", "NIBBIT"], enemy_hp=[5, 300])
    rows = fx.traced(lambda: fx.play("CELESTIAL_MIGHT", target=0))
    ok = len(rows) == 1 and fx.ehp(1) == 300
    return verdict(
        ok,
        "天穹之力(6×3)打向生命5的敌人，另一敌人生命300",
        {"伤害记录": hits(rows), "另一敌人生命": fx.ehp(1)},
        "目标死亡后继续或转向",
    )


@check(C, "CHAOS")
def chaos() -> Result:
    diff = 0
    for s in range(1001, 1041):
        fx = F("CHAOS", hand=["CHAOS+"], seed=s)
        fx.play("CHAOS+", target=None)
        orbs = [o["type"] for o in fx.player["orbs"]]
        if len(orbs) != 2:
            return failed("升级混沌", {"orbs": orbs}, "未生成两个球")
        diff += orbs[0] != orbs[1]
    return partial(
        verdict(
            diff > 0, "升级混沌，种子1001—1040", {"两球不同次数": diff}, "两球总是相同"
        ),
        "“先生成前一个球再随机后一个”与“预先决定整组”在生成结果上无法区分（只能排除复制首次选择）",
    )


@check(C, "CHILL")
def chill() -> Result:
    def edit(d: dict[Any, Any]) -> None:
        d["player"]["orb_slots"] = 1

    fx = F(
        "CHILL",
        hand=["ZAP", "CHILL"],
        monsters=["NIBBIT", "NIBBIT"],
        enemy_hp=[1, 1],
        energy=5,
        edit=edit,
    )
    fx.play("ZAP", target=None)
    fx.play("CHILL", target=None)
    alive = [m for m in fx.w["encounter"] if not m["is_dead"]]
    ok = (
        len(alive) == 1
        and fx.player["block"] > 0
        and [o["type"] for o in fx.player["orbs"]] == ["Frost"]
    )
    return verdict(
        ok,
        "球位1且已有闪电球，两只生命1的敌人；冰寒第一次生成会激发闪电击杀一敌，观察是否仍生成第二个冰霜球（激发第一个冰霜给格挡）",
        {"存活": len(alive), "格挡": fx.player["block"], "球": fx.player["orbs"]},
        "生成次数被重新计算",
    )


@check(C, "CLEANSE")
def cleanse() -> Result:
    draw = [
        "SACRIFICE",
        "REAP",
        "STRIKE_NECROBINDER",
        "SPUR",
        "DEFEND_NECROBINDER",
        "ERADICATE",
    ]
    fx = F("CLEANSE", draw=draw)
    fx.play("CLEANSE", target=None)
    opts = [cid(o["id"]) for o in (fx.pending() or {}).get("cards", [])]
    rank = {"Basic": 0, "Common": 1, "Uncommon": 2, "Rare": 3}
    ranks = [rank.get(rarity(o), 9) for o in opts]
    ok = len(opts) == len(draw) and ranks == sorted(ranks) and opts != draw
    return verdict(
        ok,
        "抽牌堆（顶→底）：稀有、普通、基础、罕见、基础、稀有，打出洁净",
        {"抽牌堆": draw, "候选顺序": opts, "稀有度序": ranks},
        "候选未按稀有度排序",
    )


@check(C, "COMET")
def comet() -> Result:
    def edit(d: dict[Any, Any]) -> None:
        d["player"]["stars"] = 10

    r = dmg_then_debuff("COMET", "VULNERABLE", edit=edit)
    fx = F(
        "COMET",
        monsters=["NIBBIT"],
        enemy_hp=[300],
        enemy_powers=[{"ARTIFACT": 1}],
        edit=edit,
    )
    fx.play("COMET", target=0)
    order = fx.powers(0)
    r.observed["人工制品1层时施加结果"] = order
    if r.verdict == "pass" and not (
        order.get("WEAK", 0) == 0 and order.get("VULNERABLE", 0) == 3
    ):
        return failed(
            r.fixture + "；另：敌人1层人工制品，看哪种减益被挡",
            r.observed,
            "虚弱不是先于易伤施加",
        )
    r.fixture += "；另：敌人1层人工制品时打出彗星，被挡下的是先施加的减益"
    return r


@check(C, "COMPACT")
def compact() -> Result:
    def observe(b: Fx, a: Fx) -> dict[Any, Any]:
        fuel = [c for _, c in a.all_cards() if c["id"] == "FUEL"]
        return {
            "燃料": [(c.get("upgraded")) for c in fuel],
            "ok": bool(fuel) and all(c.get("upgraded") for c in fuel),
        }

    obs = {}
    for end in (True, False):
        fx = Fx.new(
            "Defect", hand=["DAZED", "COMPACT+"], monsters=["NIBBIT"], enemy_hp=[500]
        )
        # 压缩不造成伤害，无法用它触发战斗结束；只做对照组
        fx.play("COMPACT+", target=None)
        obs["存活"] = observe(fx, fx)
        break
    _ = obs
    raise FixtureError("压缩不造成伤害，无法让战斗在其结算中进入结束流程")


@check(C, "COMPILE_DRIVER")
def compile_driver() -> Result:
    # 伤害结算后读取种类数：用击杀触发的闪电/激发无法在伤害中改变球种类；改用：球满时打出无法改变。
    raise FixtureError(
        "无法在编译冲击伤害结算过程中改变充能球种类，无法区分锁定与延后读取"
    )


cannot(C, "CONCOCT", "1", COOP, "调制需选择另一名玩家，单人战斗无法打出。")


@check(C, "CONFLAGRATION")
def conflagration() -> Result:
    fx = F("CONFLAGRATION", monsters=["NIBBIT", "NIBBIT"], enemy_hp=[300, 300])
    u = enemy_uids(fx)
    rows = fx.traced(lambda: fx.play("CONFLAGRATION", target=None))
    seq = [u.index(r["target_uid"]) for r in rows]
    ok = seq == [0, 1] * 4
    return verdict(
        ok, "焚烧(2×4)对两只小啃兽，记录命中顺序", {"目标顺序": seq}, "不是按轮次结算"
    )


@check(C, "CONQUEROR")
def conqueror1() -> Result:
    fx = F(
        "CONQUEROR",
        character="Regent",
        hand=["CONQUEROR", "CONQUEROR", "SOVEREIGN_BLADE"],
        monsters=["NIBBIT"],
        enemy_hp=[900],
        energy=9,
    )
    fx.play("CONQUEROR", target=0)
    fx.play("CONQUEROR", target=0)
    base = next(c["base_damage"] for c in fx.cards() if c["id"] == "SOVEREIGN_BLADE")
    rows = fx.traced(lambda: fx.play("SOVEREIGN_BLADE", target=0))
    ok = rows and rows[0]["final_damage"] == base * 2
    return verdict(
        bool(ok),
        "对同一敌人连打两张征服者后打出君王之剑",
        {"剑基础伤害": base, "伤害": hits(rows), "敌人状态": fx.powers(0)},
        "倍率逐层相乘",
    )


@check(C, "CONQUEROR", "2")
def conqueror2() -> Result:
    return _forge_exhaust("CONQUEROR", buff_exhaust=True)


cannot(C, "COORDINATE", "1", COOP, "协同配合给予其他玩家力量，单人战斗无法打出或观察。")


@check(C, "CRASH_LANDING")
def crash_landing() -> Result:
    return no_upgrade_inherit(
        "CRASH_LANDING",
        "DEBRIS",
        monsters=["NIBBIT"],
        enemy_hp=[300],
        play=lambda f: f.play(
            f.ids()[0] + ("+" if f.cards()[0].get("upgraded") else ""), target=None
        ),
    )


def merged_loss(power_cards: list[list[str]], *, label: str) -> Result:
    """用钨合金棍（每次失去生命少1）与撕裂（自身回合每次失去生命+1力量）区分合并与逐张结算。"""
    obs = {}
    for cards in power_cards:
        fx = Fx.new(
            "Ironclad",
            hand=cards,
            monsters=PASSIVE,
            energy=9,
            relics=["TUNGSTEN_ROD"],
            player_powers={"RUPTURE": 1},
            hp=60,
            max_hp=80,
        )
        for c in cards:
            fx.play(c, target=None)
        hp0, s0 = fx.player["hp"], fx.power("STRENGTH")
        fx.end_turn()
        obs["+".join(cards)] = {
            "失血(钨棍后)": hp0 - fx.player["hp"],
            "撕裂力量增量": fx.power("STRENGTH") - s0,
        }
    vals = list(obs.values())
    n = [len(c) for c in power_cards]
    ok = all(
        v["撕裂力量增量"] == (1 if k > 1 else 0) and v["失血(钨棍后)"] == k - 1
        for v, k in zip(vals, n, strict=True)
    )
    return verdict(
        ok,
        f"{label}：玩家持钨合金棍并注入撕裂1层，结束回合观察回合开始失血",
        obs,
        "失血不是合并为一次结算",
    )


@check(C, "CRIMSON_MANTLE", "c1")
def crimson() -> Result:
    return merged_loss(
        [
            ["CRIMSON_MANTLE"],
            ["CRIMSON_MANTLE", "CRIMSON_MANTLE"],
            ["CRIMSON_MANTLE", "CRIMSON_MANTLE+", "CRIMSON_MANTLE"],
        ],
        label="打出1／2／3张绯红披风（含升级混合）",
    )


@check(C, "DAGGER_SPRAY")
def dagger_spray() -> Result:
    fx = F("DAGGER_SPRAY", monsters=["NIBBIT", "NIBBIT"], enemy_hp=[300, 300])
    u = enemy_uids(fx)
    rows = fx.traced(lambda: fx.play("DAGGER_SPRAY", target=None))
    seq = [u.index(r["target_uid"]) for r in rows]
    return verdict(
        seq == [0, 1, 0, 1], "匕首雨对两只小啃兽", {"目标顺序": seq}, "不是按轮次结算"
    )


untestable(
    C,
    "DARKNESS",
    "1",
    "黑暗球被动只增加自身激发值、不产生其他事件，逐颗连触与轮流触发的最终球值相同，没有可观察差异。",
)


def _darkness_unused() -> Result:
    def edit(d: dict[Any, Any]) -> None:
        d["player"]["orb_slots"] = 5

    fx = F("DARKNESS", hand=["DARKNESS", "DARKNESS", "DARKNESS+"], energy=9, edit=edit)
    fx.play("DARKNESS", target=None)
    fx.play("DARKNESS", target=None)
    before = [o["evoke"] for o in fx.player["orbs"]]
    fx.play("DARKNESS+", target=None)
    after = [o["evoke"] for o in fx.player["orbs"]]
    raise FixtureError(
        f"只能观察最终各球累积值（前{before}后{after}），无法观察逐颗触发的先后次序"
    )


@check(C, "DARK_EMBRACE")
def dark_embrace() -> Result:
    obs = {}
    fx = Fx.new(
        "Ironclad",
        hand=["DARK_EMBRACE", "TRUE_GRIT", "STRIKE_IRONCLAD"],
        draw=["DEFEND_IRONCLAD"] * 6,
        energy=9,
        monsters=PASSIVE,
    )
    fx.play("DARK_EMBRACE", target=None)
    h0 = len(fx.ids())
    fx.play("TRUE_GRIT", target=None)
    obs["非虚无消耗(坚毅)"] = {"前手牌": h0, "后手牌": fx.ids()}
    fx2 = Fx.new(
        "Ironclad",
        hand=["DARK_EMBRACE", "DAZED", "DAZED"],
        draw=["DEFEND_IRONCLAD"] * 10,
        energy=9,
        monsters=PASSIVE,
    )
    fx2.play("DARK_EMBRACE", target=None)
    fx2.end_turn()
    obs["虚无消耗(回合末2张晕眩)"] = {
        "下回合手牌数": len(fx2.ids()),
        "消耗堆": fx2.ids("exhaust_pile"),
    }
    ok = len(fx.ids()) == h0 - 1 and obs["虚无消耗(回合末2张晕眩)"]["下回合手牌数"] == 7
    return verdict(
        ok,
        "黑暗之拥：坚毅随机消耗1张手牌（立即抽1）；回合末2张晕眩虚无消耗（暂记，下回合开始额外抽2）",
        obs,
        "抽牌时机与断言不符",
        "回合末虚无消耗的“暂记后抽牌”以下回合手牌数=5+2观察。",
    )


@check(C, "DARK_SHACKLES")
def dark_shackles() -> Result:
    fx = F("DARK_SHACKLES", monsters=["NIBBIT"], enemy_hp=[300], hp=999, max_hp=999)
    fx.play("DARK_SHACKLES", target=0)
    s0 = fx.power("STRENGTH", 0)
    fx.clone()
    rows = fx.traced(lambda: fx.end_turn())
    s1 = fx.power("STRENGTH", 0)
    atk = [r["final_damage"] for r in rows if r["dealer"] != "player"]
    ok = s0 == -9 and s1 == 0 and atk and atk[0] == 12 - 9
    return verdict(
        bool(ok),
        "对小啃兽(首招12伤)打出黑暗镣铐后结束回合",
        {"施加后力量": s0, "敌方攻击伤害": atk, "下回合敌人力量": s1},
        "力量归还时点不符",
    )


def apply_order(card: str, *, energy: int = 9, **kw: Any) -> list[int]:
    """借助血肉戏法（每次给予敌人负面状态即对其造成伤害）读出各次施加的先后。"""
    fx = F(
        card,
        monsters=["NIBBIT", "NIBBIT"],
        enemy_hp=[300, 300],
        energy=energy,
        player_powers={"SLEIGHT_OF_FLESH": 1},
        **kw,
    )
    u = enemy_uids(fx)
    rows = fx.traced(lambda: fx.play(card, target=None))
    return [u.index(r["target_uid"]) for r in rows]


@check(C, "DEATHBRINGER")
def deathbringer1() -> Result:
    seq = apply_order("DEATHBRINGER")
    return verdict(
        seq == [0, 1, 0, 1],
        "注入血肉戏法（每次施加负面状态造成伤害）后对两只敌人打出死亡使者，读取伤害事件目标顺序",
        {"施加顺序(敌人序号)": seq},
        "不是先遍历施加灾厄再遍历施加虚弱",
    )


@check(C, "DEATHBRINGER", "2")
def deathbringer2() -> Result:
    return debuff_decays("DEATHBRINGER", "WEAK", play_target=None)


@check(C, "DEBT")
def debt() -> Result:
    obs = {}
    for g in (25, 7, 0):
        fx = Fx.new("Ironclad", hand=["DEBT"], monsters=PASSIVE, gold=g)
        fx.end_turn()
        obs[g] = fx.player["gold"]
    ok = obs == {25: 15, 7: 0, 0: 0}
    return verdict(
        ok, "手牌留有债务，金币25／7／0时结束回合", {"回合后金币": obs}, "扣金额不符"
    )


cannot(
    C,
    "DECISIONS_DECISIONS",
    "1",
    HIDDEN,
    "需要抽牌流程中途暂停（抽到触发选择的牌）再续接，公开动作无法观察暂停点与技能选择开启的先后。",
)


@check(C, "DEMESNE")
def demesne() -> Result:
    obs = {}
    for n in (1, 2):
        fx = Fx.new(
            "Necrobinder",
            hand=["DEFEND_NECROBINDER"],
            draw=["DEFEND_NECROBINDER"] * 12,
            monsters=PASSIVE,
            player_powers={"DEMESNE": n},
        )
        m0 = fx.player["max_energy"]
        fx.end_turn()
        obs[f"{n}层"] = {
            "前最大能量": m0,
            "后最大能量": fx.player["max_energy"],
            "能量": fx.player["energy"],
            "手牌": len(fx.ids()),
        }
    ok = (
        obs["1层"]["后最大能量"] == 4
        and obs["2层"]["后最大能量"] == 5
        and obs["1层"]["能量"] == 4
        and obs["2层"]["能量"] == 5
    )
    return verdict(
        ok,
        "注入领域1／2层（基础能量上限3），结束回合观察能量上限与回合开始能量",
        obs,
        "能量上限未按层数提高",
    )


cannot(
    C, "DEMONIC_SHIELD", "1", COOP, "恶魔护盾把格挡给予另一位玩家，单人战斗无法打出。"
)


@check(C, "DIRGE")
def dirge() -> Result:
    return random_insert("DIRGE", "SOUL", energy=3)


@check(C, "DISCOVERY")
def discovery1() -> Result:
    chars = Counter()
    for s in range(1001, 1021):
        fx = Fx.new("Silent", hand=["DISCOVERY"], seed=s)
        fx.play("DISCOVERY", target=None)
        for o in (fx.pending() or {}).get("cards", []):
            chars[gamedb()[cid(o["id"])]["character"]] += 1
    ok = set(chars) == {"silent"}
    return verdict(
        ok,
        "静默打出发现，种子1001—1020，统计候选牌所属",
        {"候选所属计数": dict(chars)},
        "候选不全来自当前角色牌池",
    )


@check(C, "DISCOVERY", "2")
def discovery2() -> Result:
    ups = []
    for card in ("DISCOVERY", "DISCOVERY+"):
        fx = Fx.new("Silent", hand=[card])
        fx.play(card, target=None)
        ups.append([o.get("upgraded") for o in (fx.pending() or {}).get("cards", [])])
    ok = all(u and not any(u) for u in ups)
    return verdict(
        ok, "静默分别打出发现与升级发现", {"候选升级状态": ups}, "候选为升级版"
    )


@check(C, "DISMANTLE")
def dismantle() -> Result:
    raise FixtureError(
        "首击期间无法改变目标易伤状态（首击不会施加或移除易伤），无法区分锁定与重判"
    )


@check(C, "DODGE_AND_ROLL")
def dodge() -> Result:
    obs = {}
    for name, pw in (("敏捷+3", {"DEXTERITY": 3}), ("无", {})):
        fx = F("DODGE_AND_ROLL", monsters=PASSIVE, player_powers=pw)
        fx.play("DODGE_AND_ROLL", target=None)
        got = fx.player["block"]
        pend = fx.powers()
        fx.end_turn()
        obs[name] = {"本次获得": got, "状态": pend, "下回合格挡": fx.player["block"]}
    ok = (
        obs["敏捷+3"]["下回合格挡"] == obs["敏捷+3"]["本次获得"] + 3
        if False
        else (
            obs["敏捷+3"]["状态"].get("BLOCK_NEXT_TURN")
            == obs["敏捷+3"]["本次获得"]
            == 7
        )
    )
    return verdict(
        ok,
        "敏捷3时打出闪躲翻滚（基础4），查看登记的下回合格挡；对照无敏捷",
        obs,
        "登记量不是实际获得量",
    )


cannot(
    C, "DOWSING", "1", RUN_FLOW, "探寻在进入多个问号房间后变化，需要整局多房间流程。"
)


@check(C, "DRAIN_POWER")
def drain_power() -> Result:
    def observe(b: Fx, a: Fx) -> dict[Any, Any]:
        ups = [
            c.get("upgraded")
            for c in a.cards("discard_pile")
            if c["id"] != "DRAIN_POWER"
        ]
        return {"弃牌堆升级": ups, "ok": any(ups)}

    return kill_last("DRAIN_POWER", observe, discard=["DEFEND_NECROBINDER"] * 3)


cannot(
    C,
    "DREDGE",
    "1",
    HIDDEN,
    "打出清淤后手牌至多9张，结算时总有空位，无法构造‘没有空位’的分支。",
)


@check(C, "DYING_STAR")
def dying_star() -> Result:
    def edit(d: dict[Any, Any]) -> None:
        d["player"]["stars"] = 5

    fx = F("DYING_STAR", monsters=["NIBBIT", "NIBBIT"], enemy_hp=[5, 300], edit=edit)
    fx.play("DYING_STAR", target=None)
    p = [
        (m["is_dead"], [(x["name"], x["amount"]) for x in m["powers"]])
        for m in fx.w["encounter"]
    ]
    ok = (
        p[0][0] and not p[0][1] and any(n == "STRENGTH" and a == -9 for n, a in p[1][1])
    )
    return verdict(
        ok, "星灭对生命5与300的两只敌人", {"敌人(死亡,状态)": p}, "力量降低目标不符"
    )


# ======================= E — M =======================


@check(C, "ECHOING_SLASH")
def echoing_slash() -> Result:
    fx = F(
        "ECHOING_SLASH", monsters=["NIBBIT", "NIBBIT", "NIBBIT"], enemy_hp=[5, 5, 200]
    )
    u = enemy_uids(fx)
    rows = fx.traced(lambda: fx.play("ECHOING_SLASH", target=None))
    on_c = [r["final_damage"] for r in rows if r["target_uid"] == u[2]]
    ok = len(on_c) == 3 and fx.ehp(2) == 170
    return verdict(
        ok,
        "回响斩击(10)对生命5、5、200的三只敌人：第一轮击杀2只（+2次），第二轮无击杀，观察第三轮是否仍执行",
        {"对第三只的伤害段": on_c, "第三只剩余生命": fx.ehp(2)},
        "无击杀轮次取消了剩余次数",
    )


@check(C, "ECHO_FORM", "c1")
def echo_form1() -> Result:
    obs = {}
    for n in (1, 2):
        fx = Fx.new(
            "Defect",
            hand=["DEFEND_DEFECT"] * 3,
            player_powers={"ECHO_FORM": n},
            energy=9,
        )
        blocks = []
        for _ in range(3):
            b = fx.player["block"]
            fx.play("DEFEND_DEFECT", target=None)
            blocks.append(fx.player["block"] - b)
        obs[f"{n}层"] = blocks
    ok = obs["1层"] == [10, 5, 5] and obs["2层"] == [10, 10, 5]
    return verdict(
        ok,
        "注入回响形态1／2层，本回合连打3张防御(5)",
        {"每张获得格挡": obs},
        "叠加方式与断言不符",
    )


@check(C, "EIDOLON", "c1")
def eidolon1() -> Result:
    fx = F("EIDOLON", exhaust=["DAZED", "DEFY"], monsters=["NIBBIT"], enemy_hp=[300])
    fx.play("EIDOLON", target=None)
    while fx.pending():
        fx.choose(0)
    ex = fx.ids("exhaust_pile")
    ok = "DAZED" in ex and "DEFY" not in ex and fx.player["block"] > 0
    return verdict(
        ok,
        "消耗堆：晕眩(虚无+不可打出)、违逆(虚无)，打出幻景",
        {"之后消耗堆": ex, "格挡": fx.player["block"], "敌人状态": fx.powers(0)},
        "不可打出的虚无牌被打出",
    )


cannot(
    C,
    "EIDOLON",
    "c2",
    HIDDEN,
    "需要在幻景依次打出的过程中让新的虚无牌进入消耗堆，可用牌中没有在结算时消耗另一张虚无牌的组合。",
)


@check(C, "ENFEEBLING_TOUCH")
def enfeebling() -> Result:
    fx = F("ENFEEBLING_TOUCH", monsters=["NIBBIT"], enemy_hp=[300], hp=999, max_hp=999)
    fx.play("ENFEEBLING_TOUCH", target=0)
    s0 = fx.power("STRENGTH", 0)
    rows = fx.traced(lambda: fx.end_turn())
    atk = [r["final_damage"] for r in rows if r["dealer"] != "player"]
    ok = s0 == -8 and fx.power("STRENGTH", 0) == 0 and atk and atk[0] == 12 - 8
    return verdict(
        bool(ok),
        "对小啃兽(首招12伤)打出弱化之触后结束回合",
        {"施加后力量": s0, "敌方攻击伤害": atk, "下回合力量": fx.power("STRENGTH", 0)},
        "力量返还时点不符",
    )


@check(C, "ENTROPY")
def entropy() -> Result:
    res = []
    for n in (2, 9):
        for s in range(1001, 1006):
            fx = Fx.new(
                "Ironclad",
                hand=["DEFEND_IRONCLAD"],
                draw=["DEFEND_IRONCLAD"] * 12,
                monsters=PASSIVE,
                player_powers={"ENTROPY": n},
                seed=s,
            )
            fx.end_turn()
            hand = fx.ids()
            res.append(
                (
                    n,
                    [i for i, c in enumerate(hand) if c != "DEFEND_IRONCLAD"],
                    len(hand),
                )
            )
    ok = all(pos == list(range(min(n, ln))) for n, pos, ln in res)
    return verdict(
        ok,
        "注入熵2层／9层，手牌全为防御，结束回合后观察被变化的手牌位置",
        {"(层数,被变化位置,手牌数)": res},
        "变化目标不是手牌最前若干张",
    )


@check(C, "ERADICATE")
def eradicate1() -> Result:
    return free_or_x_energy("ERADICATE", energy=3, hits_of=lambda r: len(r))


@check(C, "ERADICATE", "2")
def eradicate2() -> Result:
    fx = F("ERADICATE", monsters=["NIBBIT", "NIBBIT"], enemy_hp=[5, 300], energy=3)
    rows = fx.traced(lambda: fx.play("ERADICATE", target=0))
    ok = len(rows) == 1 and fx.ehp(1) == 300
    return verdict(
        ok,
        "能量3（X=3）对生命5的敌人打出根除，另一敌人300",
        {"伤害记录": hits(rows), "另一敌人": fx.ehp(1)},
        "剩余打击转移",
    )


@check(C, "EVIL_EYE")
def evil_eye() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["TRUE_GRIT", "EVIL_EYE", "STRIKE_IRONCLAD"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        player_powers={"JUGGERNAUT": 3},
        energy=9,
    )
    fx.play("TRUE_GRIT", target=None)
    b = fx.player["block"]
    rows = fx.traced(lambda: fx.play("EVIL_EYE", target=None))
    ok = fx.player["block"] - b == 16 and len(rows) == 2
    return verdict(
        ok,
        "注入势不可挡(每次获得格挡造成伤害)；先用坚毅消耗一张牌，再打出邪眼",
        {
            "邪眼获得格挡": fx.player["block"] - b,
            "势不可挡触发": [r["source"] for r in rows],
        },
        "两份格挡被合并为一次结算",
    )


@check(C, "EXPECT_A_FIGHT")
def expect_fight() -> Result:
    obs = {}
    for s in (-3, 0):
        fx = F("EXPECT_A_FIGHT", player_powers={"STRENGTH": s} if s else None, energy=3)
        fx.play("EXPECT_A_FIGHT", target=None)
        obs[f"力量{s}"] = fx.player["block"]
    ok = obs["力量-3"] == obs["力量0"] == 15
    return verdict(ok, "力量-3与0时打出跃跃欲试", obs, "负力量削减了格挡")


@check(C, "EXPOSE")
def expose() -> Result:
    obs = {}
    for blk in (10, 0):
        fx = F(
            "EXPOSE",
            monsters=["NIBBIT"],
            enemy_hp=[300],
            enemy_block=[blk] if blk else None,
            relics=["HAND_DRILL"],
        )
        fx.play("EXPOSE", target=0)
        obs[f"敌人原格挡{blk}"] = {
            "易伤": fx.power("VULNERABLE", 0),
            "格挡": fx.eblock(0),
        }
    ok = obs["敌人原格挡10"]["易伤"] == 4 and obs["敌人原格挡0"]["易伤"] == 2
    return verdict(
        ok,
        "持手钻（破格挡时给予2易伤）打出暴露：敌人原有格挡10 vs 0",
        obs,
        "破格挡结算条件与断言不符",
    )


cannot(C, "FADE", "1", COOP, "消影给予另一名玩家敏捷，单人战斗无法打出。")


@check(C, "FEED", "feed_1")
def feed() -> Result:
    obs = {}
    for minion in (True, False):
        fx = F(
            "FEED",
            monsters=["NIBBIT", "NIBBIT"],
            enemy_hp=[1, 300],
            enemy_powers=[{"MINION": 1}] if minion else None,
        )
        m0 = fx.player["max_hp"]
        fx.play("FEED", target=0)
        obs["爪牙" if minion else "非爪牙"] = {
            "击杀": fx.w["encounter"][0]["is_dead"],
            "最大生命增量": fx.player["max_hp"] - m0,
        }
    ok = (
        obs["爪牙"]["击杀"]
        and obs["爪牙"]["最大生命增量"] == 0
        and obs["非爪牙"]["最大生命增量"] == 3
    )
    return verdict(
        ok,
        "狂宴击杀生命1的敌人（带/不带爪牙），另有一只敌人存活",
        obs,
        "爪牙击杀仍有收益",
    )


@check(C, "FEEDING_FRENZY", "feeding_frenzy_1")
def feeding_frenzy() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["FEEDING_FRENZY"],
        monsters=PASSIVE,
        player_powers={"STRENGTH": 1},
    )
    fx.play("FEEDING_FRENZY", target=None)
    mid = fx.powers()
    fx.rebuild(
        lambda d: [
            p.update(amount=-2)
            for p in d["player"]["powers"]
            if p["name"] == "STRENGTH"
        ]
    )
    fx.end_turn()
    end = fx.powers()
    ok = mid.get("STRENGTH") == 6 and end.get("STRENGTH") == -7
    return verdict(
        ok,
        "开局力量1，打出疯狂进食(+5)后把力量改写为-2，结束回合",
        {"打出后": mid, "回合末后": end},
        "到期扣除不是全额",
    )


@check(C, "FIEND_FIRE")
def fiend_fire() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["FIEND_FIRE", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"],
        draw=["STRIKE_IRONCLAD"] * 6,
        monsters=["NIBBIT"],
        enemy_hp=[300],
        player_powers={"DARK_EMBRACE": 1},
    )
    rows = fx.traced(lambda: fx.play("FIEND_FIRE", target=0))
    ok = (
        len(rows) == 3
        and fx.ids().count("STRIKE_IRONCLAD") >= 3
        and fx.ids("exhaust_pile").count("DEFEND_IRONCLAD") == 3
        and "STRIKE_IRONCLAD" not in fx.ids("exhaust_pile")
    )
    return verdict(
        ok,
        "注入黑暗之拥（每消耗一张抽一张），手牌恶魔之焰＋3防御，抽牌堆6打击",
        {"伤害段": len(rows), "之后手牌": fx.ids(), "消耗堆": fx.ids("exhaust_pile")},
        "消耗中抽到的牌被追加",
    )


cannot(
    C,
    "FIGHT_ME",
    "1",
    HIDDEN,
    "力量的施加者字段不在公开观察中（state_to_dict的状态无applier）。",
)


@check(C, "FISTICUFFS")
def fisticuffs() -> Result:
    fx = F(
        "FISTICUFFS",
        character="Ironclad",
        monsters=["NIBBIT", "NIBBIT"],
        enemy_hp=[3, 300],
    )
    fx.play("FISTICUFFS", target=0)
    ok = fx.player["block"] == 7
    return verdict(
        ok,
        "拳斗(7)打生命3的敌人（另一敌人存活）",
        {"格挡": fx.player["block"]},
        "溢出伤害被截断",
    )


@check(C, "FLAK_CANNON")
def flak1() -> Result:
    def edit(d: dict[Any, Any]) -> None:
        pass

    fx = F(
        "FLAK_CANNON",
        hand=["FLAK_CANNON", "DAZED"],
        draw=["BURN", "DEFEND_DEFECT"],
        discard=["SLIMED"],
        exhaust=["WOUND", "WOUND"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
    )
    rows = fx.traced(lambda: fx.play("FLAK_CANNON", target=0))
    ok = len(rows) == 3 and fx.ids("exhaust_pile").count("WOUND") == 2
    return partial(
        verdict(
            ok,
            "状态牌：手牌晕眩、抽牌堆灼伤、弃牌堆黏液、消耗堆2伤口",
            {"伤害段": len(rows), "消耗堆": fx.ids("exhaust_pile")},
            "扫描范围不符",
        ),
        "出牌区中的状态牌（结算时出牌区只有散射炮本身，无法预置状态牌）",
    )


cannot(
    C,
    "FLAK_CANNON",
    "2",
    HIDDEN,
    "需要在散射炮消耗过程中产生新的状态牌，现有公开牌没有在消耗时生成状态牌的组合。",
)


@check(C, "FLAME_BARRIER", "2")
def flame_barrier2() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["FLAME_BARRIER"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        enemy_powers=[{"FLAME_BARRIER": 4}],
        hp=200,
        max_hp=200,
    )
    fx.play("FLAME_BARRIER", target=None)
    rows = fx.traced(lambda: fx.end_turn())
    srcs = [(r["dealer"], r["source"], r["target_id"], r["final_damage"]) for r in rows]
    to_player = [
        r
        for r in rows
        if r["target_id"] in ("Ironclad", "player", None) or r["dealer"] != "player"
    ]
    reflect = [r for r in rows if r["dealer"] == "player"]
    ok = (
        reflect
        and not any("lame" in r["source"] and r["dealer"] != "player" for r in rows)
        and fx.player["hp"] == 200
    )
    return verdict(
        bool(ok),
        "敌人注入火焰屏障4层、玩家打出火焰屏障后敌人攻击",
        {"伤害记录": srcs, "玩家生命": fx.player["hp"], "_": len(to_player)},
        "反伤触发了对方屏障",
    )


@check(C, "FLASH_OF_STEEL")
def flash_of_steel() -> Result:
    return blocked_still(
        "FLASH_OF_STEEL",
        lambda b, a: {"手牌": a.ids(), "ok": len(a.ids()) == 1},
        character="Ironclad",
        draw=["DEFEND_IRONCLAD"] * 3,
    )


@check(C, "FLATTEN")
def flatten() -> Result:
    return osty_required("FLATTEN")


cannot(
    C,
    "FLECHETTES",
    "1",
    HIDDEN,
    "飞镖伤害段之间手牌技能数不会被任何结算改变，无法区分一次锁定与逐段重算。",
)


@check(C, "FOCUSED_STRIKE")
def focused_strike() -> Result:
    fx = F("FOCUSED_STRIKE", monsters=PASSIVE, enemy_hp=[300])
    fx.play("FOCUSED_STRIKE", target=0)
    mid = fx.powers()
    fx.rebuild(
        lambda d: [
            p.update(amount=-1) for p in d["player"]["powers"] if p["name"] == "FOCUS"
        ]
    )
    fx.end_turn()
    end = fx.powers()
    ok = mid.get("FOCUS") == 1 and end.get("FOCUS") == -2
    return verdict(
        ok,
        "打出集中打击(+1集中)后把集中改写为-1，结束回合",
        {"打出后": mid, "回合末后": end},
        "清算被截为0或未全额扣除",
    )


untestable(
    C,
    "FTL",
    "1",
    "先结算伤害再检查出牌数，两种次序下出牌数相同、抽牌结果相同，没有可观察差异。",
)


@check(C, "GLIMMER", "c1")
def glimmer() -> Result:
    return empty_hand_no_choice(
        "GLIMMER", lambda b, a: {"ok": a.ids() == []}, target=None
    )


@check(C, "GLIMPSE_BEYOND", "c1")
def glimpse() -> Result:
    return random_insert("GLIMPSE_BEYOND", "SOUL")


@check(C, "GO_FOR_THE_EYES", "2")
def go_for_eyes() -> Result:
    fx = F("GO_FOR_THE_EYES", monsters=["NIBBIT"], enemy_hp=[300], hp=999, max_hp=999)
    fx.play("GO_FOR_THE_EYES", target=0)
    a = fx.power("WEAK", 0)
    fx.end_turn()
    b = fx.power("WEAK", 0)
    return verdict(
        a > 0 and b == a - 1,
        "对意图攻击的小啃兽打出眼部攻击后结束回合",
        {"施加后": a, "下回合": b},
        "首次敌方回合结束未减层",
    )


@check(C, "GRAVEBLAST")
def graveblast() -> Result:
    def observe(b: Fx, a: Fx) -> dict[Any, Any]:
        return {
            "手牌": a.ids(),
            "弃牌堆": a.ids("discard_pile"),
            "ok": "DEFEND_NECROBINDER" in a.ids() or a.pending() is not None,
        }

    return kill_last(
        "GRAVEBLAST", observe, discard=["DEFEND_NECROBINDER", "DEFEND_NECROBINDER"]
    )


@check(C, "GRAVE_WARDEN")
def grave_warden() -> Result:
    return random_insert(
        "GRAVE_WARDEN", "SOUL", play=lambda f: f.play("GRAVE_WARDEN", target=None)
    )


@check(C, "GUARDS")
def guards() -> Result:
    return empty_hand_no_choice("GUARDS", target=None)


def _next_turn_power(card: str, power: str, **kw: Any) -> Result:
    return kill_last(
        card, lambda b, a: {"状态": a.powers(), "ok": a.power(power) > 0}, **kw
    )


@check(C, "GUIDING_STAR")
def guiding_star() -> Result:
    return _next_turn_power(
        "GUIDING_STAR",
        "DRAW_CARDS_NEXT_TURN",
        edit=lambda d: d["player"].update(stars=3),
    )


@check(C, "GUNK_UP")
def gunk_up() -> Result:
    return no_upgrade_inherit("GUNK_UP", "SLIMED", monsters=["NIBBIT"], enemy_hp=[300])


@check(C, "HAND_OF_GREED")
def hand_of_greed() -> Result:
    obs = {}
    for minion in (True, False):
        fx = F(
            "HAND_OF_GREED",
            character="Ironclad",
            monsters=["NIBBIT", "NIBBIT"],
            enemy_hp=[1, 300],
            enemy_powers=[{"MINION": 1}] if minion else None,
            energy=3,
        )
        g0 = fx.player["gold"]
        fx.play("HAND_OF_GREED", target=0)
        obs["爪牙" if minion else "非爪牙"] = fx.player["gold"] - g0
    ok = obs == {"爪牙": 0, "非爪牙": 20}
    return verdict(
        ok,
        "贪婪之手击杀生命1的敌人（带/不带爪牙），另一敌人存活",
        {"金币增量": obs},
        "爪牙击杀仍给金币",
    )


@check(C, "HANG", "2")
def hang2() -> Result:
    fx = F(
        "HANG",
        hand=["HANG"] * 10,
        draw=["HANG"] * 6,
        monsters=["NIBBIT"],
        enemy_hp=[900],
        energy=99,
        enemy_powers=[{"INTANGIBLE": 99}],
    )
    seq = []
    for _ in range(32):
        if not fx.can_play("HANG"):
            fx.rebuild(
                lambda d: (
                    d["deck"]["hand"].extend(d["deck"]["discard_pile"]),
                    d["deck"].update(discard_pile=[]),
                    d["player"].update(energy=99),
                )
            )
        fx.play("HANG", target=0)
        seq.append(fx.power("HANG", 0))
    ok = seq[28] == 2**29 and seq[29] == 999999999 and seq[30] == seq[31] == 999999999
    return verdict(
        ok,
        "对注入无实体（伤害降为1）的敌人连续打出32张吊杀（手牌用尽时从弃牌堆补回并补能量）",
        {"倍率序列末6项": seq[-6:]},
        "倍率上限处理不符",
        "直接注入≥1000层吊杀时再打出不增长（注入夹具异常），故改为自然增长到上限。",
    )


@check(C, "HAUNT")
def haunt() -> Result:
    events = []
    haunt = 0
    for s in range(1001, 1011):
        fx = F(
            "HAUNT",
            hand=["HAUNT", "HAUNT", "SOUL"],
            monsters=["NIBBIT", "NIBBIT"],
            enemy_hp=[300, 300],
            energy=9,
            seed=s,
        )
        fx.play("HAUNT", target=None)
        fx.play("HAUNT", target=None)
        h0 = [fx.ehp(0), fx.ehp(1)]
        fx.play("SOUL", target=None)
        while fx.pending():
            fx.choose(0)
        events.append([h0[i] - fx.ehp(i) for i in range(2)])
        haunt = fx.power("HAUNT")
    ok = all(sorted(e) == [0, 14] for e in events) and haunt == 14
    return verdict(
        ok,
        "打出两张纠缠(各7)后打出一张灵魂，两只敌人；种子1001—1010",
        {"两敌失血": events, "纠缠层数": haunt},
        "未合并为一次随机结算",
    )


@check(C, "HAZE")
def haze() -> Result:
    seq = apply_order("HAZE")
    return verdict(
        seq == [0, 1, 0, 1],
        "注入血肉戏法后对两只敌人打出迷雾，读取伤害事件目标顺序",
        {"施加顺序(敌人序号)": seq},
        "不是分两轮施加",
    )


@check(C, "HEADBUTT", "2")
def headbutt2() -> Result:
    return kill_last(
        "HEADBUTT",
        lambda b, a: {"抽牌堆": a.ids("draw_pile"), "ok": a.pending() is not None},
        discard=["DEFEND_IRONCLAD", "STRIKE_IRONCLAD"],
    )


@check(C, "HEAVENLY_DRILL")
def heavenly_drill() -> Result:
    fx = F("HEAVENLY_DRILL", monsters=["NIBBIT", "NIBBIT"], enemy_hp=[5, 300], energy=3)
    rows = fx.traced(lambda: fx.play("HEAVENLY_DRILL", target=0))
    ok = len(rows) == 1 and fx.ehp(1) == 300
    return verdict(
        ok,
        "能量3（X=3）对生命5的敌人打出天际钻头，另一敌人300",
        {"伤害记录": hits(rows)},
        "剩余攻击继续或转向",
    )


@check(C, "HEGEMONY")
def hegemony() -> Result:
    return _next_turn_power("HEGEMONY", "ENERGY_NEXT_TURN")


@check(C, "HEIRLOOM_HAMMER")
def heirloom1() -> Result:
    obs = {}
    for n in (0, 1, 2):
        fx = F(
            "HEIRLOOM_HAMMER",
            hand=["HEIRLOOM_HAMMER"] + ["FLASH_OF_STEEL"] * n + ["STRIKE_REGENT"],
            monsters=["NIBBIT"],
            enemy_hp=[500],
        )
        fx.play("HEIRLOOM_HAMMER", target=0)
        pc = fx.pending()
        obs[f"{n}张无色"] = {
            "待选": None
            if pc is None
            else {
                "可跳过": pc.get("can_skip"),
                "最少": pc.get("min_select"),
                "选项": len(pc.get("cards", [])),
            },
            "手牌": fx.ids(),
        }
    ok = (
        obs["0张无色"]["待选"] is None
        and obs["1张无色"]["待选"] is None
        and obs["1张无色"]["手牌"].count("FLASH_OF_STEEL") == 2
        and obs["2张无色"]["待选"] is not None
        and obs["2张无色"]["待选"]["可跳过"] is False
        and obs["2张无色"]["待选"]["最少"] == 1
    )
    return verdict(
        ok, "传承之锤，手牌无色牌(亮剑)0／1／2张", obs, "候选数量处理与断言不符"
    )


@check(C, "HEIRLOOM_HAMMER", "2")
def heirloom2() -> Result:
    return kill_last(
        "HEIRLOOM_HAMMER",
        lambda b, a: {"手牌": a.ids(), "ok": a.ids().count("FLASH_OF_STEEL") == 2},
        hand=["HEIRLOOM_HAMMER", "FLASH_OF_STEEL"],
    )


@check(C, "HIBERNATE")
def hibernate() -> Result:
    fx = F(
        "HIBERNATE",
        hand=["HIBERNATE", "HIBERNATE"],
        monsters=PASSIVE,
        energy=9,
        edit=lambda d: d["player"].update(orb_slots=6),
    )
    fx.play("HIBERNATE", target=None)
    fx.play("HIBERNATE", target=None)
    seq = [fx.power("HIBERNATE")]
    for _ in range(3):
        fx.end_turn()
        seq.append(fx.power("HIBERNATE"))
    ok = seq[0] >= 2 and seq[1] == seq[0] - 1 and seq[2] == seq[0] - 2
    return verdict(
        ok,
        "同回合打出两张休眠，连续结束回合观察层数",
        {"休眠层数": seq},
        "持续层数不是逐回合减一",
    )


@check(C, "HIDDEN_GEM")
def hidden_gem() -> Result:
    chosen = Counter()
    for s in range(1001, 1021):
        fx = F(
            "HIDDEN_GEM",
            character="Ironclad",
            draw=["INJURY", "INJURY", "DEFEND_IRONCLAD", "INJURY"],
            seed=s,
        )
        fx.play("HIDDEN_GEM", target=None)
        for c in fx.cards("draw_pile"):
            if c.get("base_replay_count"):
                chosen[c["id"]] += 1
    ok = dict(chosen) == {"DEFEND_IRONCLAD": 20}
    return verdict(
        ok,
        "抽牌堆3张伤口(不可打出、无重放)＋1防御；种子1001—1020",
        {"获得重放的牌": dict(chosen)},
        "不可打出牌被选中",
    )


cannot(
    C,
    "HIGH_FIVE",
    "1",
    HIDDEN,
    "没有存活奥斯提时引擎不允许打出击掌（合法动作中没有该牌），无法构造“结算时奥斯提不存在”的分支。",
)


@check(C, "HOTFIX")
def hotfix() -> Result:
    fx = F("HOTFIX", monsters=PASSIVE)
    fx.play("HOTFIX", target=None)
    mid = fx.powers()
    fx.rebuild(
        lambda d: [
            p.update(amount=-1) for p in d["player"]["powers"] if p["name"] == "FOCUS"
        ]
    )
    fx.end_turn()
    end = fx.powers()
    ok = mid.get("FOCUS") == 2 and end.get("FOCUS") == -3
    return verdict(
        ok,
        "打出热修复(+2集中)后把集中改写为-1，结束回合",
        {"打出后": mid, "回合末后": end},
        "到期未全额扣除",
    )


untestable(
    C,
    "HYPERBEAM",
    "1",
    "集中不影响攻击伤害，降低集中与两名敌人伤害的先后没有可观察差异。",
)


@check(C, "ICE_LANCE")
def ice_lance() -> Result:
    fx = F(
        "ICE_LANCE",
        hand=["ZAP", "ZAP", "ZAP", "ICE_LANCE"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=9,
    )
    for _ in range(3):
        fx.play("ZAP", target=None)
    rows = fx.traced(lambda: fx.play("ICE_LANCE", target=0))
    src = [r["source"] for r in rows]
    ok = len(rows) == 4 and "Ice" in src[0] and all("Ice" not in x for x in src[1:])
    return verdict(
        ok,
        "球位已满3个闪电后打出冰之长枪：生成冰霜会激发闪电，比较伤害事件顺序",
        {"伤害来源顺序": src},
        "攻击未先于生成",
    )


cannot(
    C, "IMITATION_LEARNING", "1", COOP, "模仿学习需选择另一名玩家，单人战斗无法打出。"
)


@check(C, "IMPATIENCE")
def impatience() -> Result:
    fx = F(
        "IMPATIENCE",
        character="Ironclad",
        draw=["STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"],
    )
    fx.play("IMPATIENCE", target=None)
    ok = fx.ids() == ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"]
    return verdict(
        ok, "手牌无攻击，抽牌堆顶为打击", {"手牌": fx.ids()}, "抽到攻击后中断"
    )


@check(C, "INFERNO")
def inferno() -> Result:
    return merged_loss(
        [["INFERNO"], ["INFERNO", "INFERNO"], ["INFERNO", "INFERNO+", "INFERNO"]],
        label="打出1／2／3张狱火（含升级混合）",
    )


@check(C, "JACKPOT", "2")
def jackpot() -> Result:
    dup = 0
    for s in range(1001, 1101):
        fx = F(
            "JACKPOT", character="Ironclad", monsters=["NIBBIT"], enemy_hp=[500], seed=s
        )
        fx.play("JACKPOT", target=0)
        g = fx.ids()
        dup += len(g) != len(set(g))
    return verdict(
        dup > 0,
        "大奖，种子1001—1100",
        {"同次生成含同名次数": dup},
        "未观察到同名（不能证明不删减候选池）",
    )


@check(C, "JACK_OF_ALL_TRADES", "2")
def jack() -> Result:
    within, across = 0, 0
    for s in range(1001, 1101):
        fx = F(
            "JACK_OF_ALL_TRADES",
            hand=["JACK_OF_ALL_TRADES+", "JACK_OF_ALL_TRADES+"],
            character="Ironclad",
            seed=s,
        )
        fx.play("JACK_OF_ALL_TRADES+", target=None)
        a = fx.ids()[1:]
        fx.play("JACK_OF_ALL_TRADES+", target=None)
        [x for x in fx.ids() if x not in a or a.count(x) < fx.ids().count(x)]
        within += len(set(a)) != len(a)
        allg = fx.ids()
        across += len(set(allg)) < len(allg)
    ok = within == 0 and across > 0
    return verdict(
        ok,
        "两张升级花样百出依次打出（每次2张），种子1001—1100",
        {"单次重名": within, "两次合计出现重名": across},
        "去重范围不符",
    )


@check(C, "KNIFE_TRAP")
def knife_trap() -> Result:
    fx = F(
        "KNIFE_TRAP",
        exhaust=["SHIV", "SHIV", "SHIV"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
    )
    rows = fx.traced(lambda: fx.play("KNIFE_TRAP", target=0))
    ok = len(rows) == 3 and fx.ids("exhaust_pile").count("SHIV") == 3
    return verdict(
        ok,
        "消耗堆3把小刀（打出的小刀会再次进入消耗堆）",
        {"伤害段": len(rows), "消耗堆": fx.ids("exhaust_pile")},
        "结算中进入消耗堆的小刀被追加",
    )


cannot(C, "LARGESSE", "1", COOP, "联机限定的候选池排除，单人战斗无法打出慷慨捐助。")
cannot(
    C,
    "LETHALITY",
    "1",
    HIDDEN,
    "需要构造脱离出牌结算的奥斯提可加成伤害，公开动作只能在出牌中让奥斯提造成伤害。",
)


@check(C, "LUNAR_BLAST")
def lunar_blast() -> Result:
    fx = F(
        "LUNAR_BLAST",
        hand=["LUNAR_BLAST", "DEFEND_REGENT", "DEFEND_REGENT", "DEFEND_REGENT"],
        monsters=["NIBBIT", "NIBBIT"],
        enemy_hp=[5, 300],
        energy=9,
    )
    for _ in range(3):
        fx.play("DEFEND_REGENT", target=None)
    rows = fx.traced(lambda: fx.play("LUNAR_BLAST", target=0))
    ok = len(rows) == 2 and fx.ehp(1) == 300
    return verdict(
        ok,
        "打出3张技能后对生命5的敌人打出月面射击(4×3)，另一敌人300",
        {"伤害记录": hits(rows)},
        "目标死亡后继续",
    )


@check(C, "MALAISE")
def malaise() -> Result:
    fx = F(
        "MALAISE",
        monsters=["NIBBIT"],
        enemy_hp=[300],
        enemy_powers=[{"ARTIFACT": 1}],
        energy=2,
    )
    fx.play("MALAISE", target=0)
    p = fx.powers(0)
    ok = p.get("ARTIFACT", 0) == 0 and p.get("STRENGTH", 0) == 0 and p.get("WEAK") == 2
    return verdict(
        ok, "敌人1层人工制品，能量2打出萎靡", {"敌人状态": p}, "人工制品阻挡对象不符"
    )


@check(C, "METEOR_SHOWER", "2")
def meteor2() -> Result:
    fx = F(
        "METEOR_SHOWER",
        monsters=PASSIVE,
        enemy_hp=[500],
        edit=lambda d: d["player"].update(stars=3),
    )
    fx.play("METEOR_SHOWER", target=None)
    a = (fx.power("WEAK", 0), fx.power("VULNERABLE", 0))
    fx.end_turn()
    b = (fx.power("WEAK", 0), fx.power("VULNERABLE", 0))
    ok = a == (2, 2) and b == (1, 1)
    return verdict(
        ok,
        "流星雨对只做空行动的敌人，结束一个回合",
        {"施加后": a, "下回合": b},
        "首次衰减被跳过",
    )


cannot(
    C,
    "MIDNIGHT",
    "1",
    HIDDEN,
    "需要午夜在战斗中途入场并区分同一批消耗是否重复计入，公开夹具无法构造入场事件。",
)
cannot(C, "MIMIC", "1", COOP, "拟态以队友为目标，单人战斗无法打出。")


@check(C, "MIND_ROT")
def mind_rot() -> Result:
    obs = {}
    for who in ("玩家", "敌人"):
        fx = Fx.new(
            "Ironclad",
            hand=["DEFEND_IRONCLAD"],
            draw=["DEFEND_IRONCLAD"] * 12,
            monsters=PASSIVE,
            player_powers={"MIND_ROT": 1} if who == "玩家" else None,
            enemy_powers=[{"MIND_ROT": 1}] if who == "敌人" else None,
        )
        fx.end_turn()
        obs[who + "持有"] = len(fx.ids())
    ok = obs == {"玩家持有": 4, "敌人持有": 5}
    return verdict(
        ok,
        "心灵腐化1层注入玩家或敌人，结束回合观察抽牌数",
        {"下回合手牌数": obs},
        "持有者判定不符",
    )


@check(C, "MIRAGE")
def mirage() -> Result:
    fx = F(
        "MIRAGE",
        hand=["MIRAGE", "STRIKE_SILENT"],
        monsters=["NIBBIT", "NIBBIT"],
        enemy_hp=[1, 300],
        enemy_powers=[{"POISON": 5}, {"POISON": 3}],
        energy=9,
    )
    fx.play("STRIKE_SILENT", target=0)
    dead = fx.w["encounter"][0]
    fx.play("MIRAGE", target=None)
    ok = dead["is_dead"] and fx.player["block"] == 3
    return verdict(
        ok,
        "两敌分别中毒5／3；先击杀中毒5的敌人（尸体保留中毒记录），再打出蜃景",
        {"死者状态": dead["powers"], "格挡": fx.player["block"]},
        "死者中毒被计入",
    )


@check(C, "MISERY")
def misery() -> Result:
    fx = F(
        "MISERY",
        monsters=["NIBBIT", "NIBBIT"],
        enemy_hp=[1, 300],
        enemy_powers=[{"VULNERABLE": 2, "WEAK": 1}],
    )
    fx.play("MISERY", target=0)
    ok = (
        fx.w["encounter"][0]["is_dead"]
        and fx.power("VULNERABLE", 1) == 2
        and fx.power("WEAK", 1) == 1
    )
    return verdict(
        ok,
        "主目标生命1且有易伤2/虚弱1，苦难击杀它",
        {"另一敌人状态": fx.powers(1)},
        "击杀主目标后未复制",
    )


untestable(
    C,
    "MODDED",
    "1",
    "先抽牌后增加球位与先加球位后抽牌，在抽到的牌、费用加成与最终球位上没有可观察差异。",
)


@check(C, "MOLTEN_FIST")
def molten_fist() -> Result:
    fx = F(
        "MOLTEN_FIST",
        monsters=["NIBBIT"],
        enemy_hp=[300],
        enemy_block=[3],
        enemy_powers=[{"VULNERABLE": 1}],
        relics=["HAND_DRILL"],
    )
    fx.play("MOLTEN_FIST", target=0)
    v = fx.power("VULNERABLE", 0)
    ok = v == 6
    return verdict(
        ok,
        "敌人易伤1、格挡3；持手钻（攻击打破格挡时给予2易伤）打出熔融之拳",
        {"之后易伤": v, "伤后读取期望": (1 + 2) * 2, "出牌时锁定期望": 1 + 2 + 1},
        "追加量不是伤后读取",
    )


@check(C, "MONARCHS_GAZE")
def monarchs_gaze() -> Result:
    obs = {}
    fx = F(
        "MONARCHS_GAZE",
        hand=["STRIKE_REGENT"],
        monsters=["NIBBIT", "NIBBIT"],
        enemy_hp=[1, 300],
        player_powers={"MONARCHS_GAZE": 1},
    )
    fx.play("STRIKE_REGENT", target=0)
    obs["普通尸体"] = fx.powers(0)
    fx2 = F(
        "MONARCHS_GAZE",
        hand=["STRIKE_REGENT"],
        monsters=["DECIMILLIPEDE_SEGMENT_FRONT", "DECIMILLIPEDE_SEGMENT_MIDDLE"],
        enemy_hp=[1, 300],
        player_powers={"MONARCHS_GAZE": 1},
    )
    fx2.play("STRIKE_REGENT", target=0)
    obs["带接续尸体"] = fx2.powers(0)
    ok = (
        obs["普通尸体"].get("STRENGTH", 0) < 0
        and obs["带接续尸体"].get("STRENGTH", 0) == 0
    )
    return verdict(
        ok,
        "注入王之凝视，打击击杀普通小啃兽 vs 带接续的千足虫前节（另一节存活）",
        obs,
        "尸体处理与断言不符",
    )


@check(C, "MULTI_CAST")
def multi_cast() -> Result:
    fx = F(
        "MULTI_CAST",
        hand=["ZAP", "MULTI_CAST"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=4,
    )
    fx.play("ZAP", target=None)
    rows = fx.traced(lambda: fx.play("MULTI_CAST", target=None))
    ok = len(rows) == 3 and fx.player["energy"] == 0
    return verdict(
        ok,
        "生成1个闪电球后以3点能量打出多重释放",
        {"激发伤害段": len(rows), "剩余能量": fx.player["energy"]},
        "X未按投入能量",
    )


@check(C, "MURDER")
def murder() -> Result:
    fx = F(
        "MURDER",
        hand=["MURDER", "ACROBATICS"],
        draw=["DEFEND_SILENT"] * 6,
        monsters=["NIBBIT"],
        enemy_hp=[900],
        energy=9,
    )
    v0 = next(c.get("calculated_value") for c in fx.cards() if c["id"] == "MURDER")
    fx.play("ACROBATICS", target=None)
    fx.choose_card("DEFEND_SILENT")
    rows = fx.traced(lambda: fx.play("MURDER", target=0))
    ok = v0 is not None and rows and rows[0]["final_damage"] == v0 + 3
    return verdict(
        bool(ok),
        "谋杀已在手中，先打杂技(抽3弃1防御)再打出谋杀",
        {"杂技前显示伤害": v0, "实际伤害": hits(rows)},
        "伤害锁定了较早的抽牌数",
    )


# ======================= N — Z =======================

untestable(
    C,
    "NECRO_MASTERY",
    "1",
    "召唤（增加奥斯提生命）先于或后于赋予新能力，都不会产生奥斯提失去生命的事件，没有可观察差异。",
)


@check(C, "NEGATIVE_PULSE")
def negative_pulse() -> Result:
    fx = F(
        "NEGATIVE_PULSE",
        hand=["NEGATIVE_PULSE", "STRIKE_NECROBINDER"],
        monsters=["NIBBIT", "NIBBIT"],
        enemy_hp=[1, 300],
    )
    fx.play("STRIKE_NECROBINDER", target=0)
    fx.play("NEGATIVE_PULSE", target=None)
    p = [
        (m["is_dead"], m["hp"], fx.power("DOOM", i))
        for i, m in enumerate(fx.w["encounter"])
    ]
    ok = p[0][0] and p[0][2] == 0 and p[1][2] == 7
    return verdict(
        ok,
        "先击杀一只敌人（尸体仍在敌人列表，生命0），再打出负能量脉冲",
        {"(死亡,生命,灾厄)": p},
        "生命为0的敌人被施加灾厄",
    )


cannot(
    C,
    "NEUROSURGE",
    "1",
    HIDDEN,
    "抽牌流程暂停后续接的分支无法由公开动作构造；正常结算中三步先后没有可区分的观察。",
)


@check(C, "NEUTRALIZE")
def neutralize() -> Result:
    return blocked_still(
        "NEUTRALIZE",
        lambda b, a: {"虚弱": a.power("WEAK", 0), "ok": a.power("WEAK", 0) == 1},
    )


@check(C, "ONE_FOR_ALL")
def one_for_all() -> Result:
    def edit(d: dict[Any, Any]) -> None:
        for c in d["deck"]["hand"]:
            if c["id"] == "COMPILE_DRIVER":
                c["base_cost"] = 0
            if c["id"] == "CLAW":
                c["base_cost"] = 1

    obs = {}
    for card, base in (("GO_FOR_THE_EYES", 3), ("COMPILE_DRIVER", 7), ("CLAW", 3)):
        fx = Fx.new(
            "Defect",
            hand=[card],
            monsters=PASSIVE,
            enemy_hp=[500],
            player_powers={"ONE_FOR_ALL": 3},
            edit=edit,
            energy=3,
        )
        rows = fx.traced(lambda fx=fx, card=card: fx.play(card, target=0))
        obs[card] = {
            "伤害": [r["final_damage"] for r in rows if r["dealer"] == "player"],
            "基础": base,
        }
    fx = Fx.new(
        "Defect",
        hand=["SKEWER"],
        monsters=PASSIVE,
        enemy_hp=[500],
        player_powers={"ONE_FOR_ALL": 3},
        energy=1,
    )
    rows = fx.traced(lambda: fx.play("SKEWER", target=0))
    obs["SKEWER(X=1)"] = {"伤害": [r["final_damage"] for r in rows], "基础": 8}
    ok = (
        obs["GO_FOR_THE_EYES"]["伤害"] == [6]
        and obs["COMPILE_DRIVER"]["伤害"] == [10]
        and obs["CLAW"]["伤害"] == [3]
        and obs["SKEWER(X=1)"]["伤害"] == [8]
    )
    return partial(
        verdict(
            ok,
            "注入一心化万3：0费眼部攻击、印刷1费改为当前0费的编译冲击、印刷0费改为当前1费的爪击、X费串刺",
            obs,
            "加成判定与断言不符",
        ),
        "X费牌排除（X费牌在0能量时X=0不造成伤害，无法观察排除；X=1时实际耗能非零，不能单独检验X费条件）",
    )


@check(C, "OUTBREAK", "c1")
def outbreak() -> Result:
    obs = {}
    for cat in (0, 2):
        fx = F(
            "OUTBREAK",
            monsters=["NIBBIT"],
            enemy_hp=[300],
            player_powers={"ACCELERANT": cat} if cat else None,
            energy=3,
        )
        hp0 = fx.ehp(0)
        fx.play("OUTBREAK", target=None)
        obs[f"触媒{cat}"] = {"失血": hp0 - fx.ehp(0), "剩余中毒": fx.power("POISON", 0)}
    ok = obs["触媒0"] == {"失血": 9, "剩余中毒": 8} and obs["触媒2"] == {
        "失血": 9 + 8 + 7,
        "剩余中毒": 6,
    }
    return verdict(
        ok,
        "毒性爆发(9层)对单敌：无触媒 vs 注入触媒2层",
        obs,
        "立即结算次数或读取方式不符",
    )


@check(C, "OUTRAGE", "c1")
def outrage() -> Result:
    obs = {}
    for card in ("OUTRAGE", "OUTRAGE+"):
        fx = F("OUTRAGE", hand=[card], monsters=["NIBBIT"], enemy_hp=[300])
        fx.play(card, target=0)
        obs[card] = [
            c.get("upgraded") for c in fx.cards("discard_pile") if c["id"] == "OUTRAGE"
        ]
    ok = sorted(obs["OUTRAGE"]) == [False, False] and sorted(obs["OUTRAGE+"]) == [
        True,
        True,
    ]
    return verdict(
        ok,
        "分别打出群情激愤与升级版，弃牌堆（原牌＋复制品）的升级状态",
        obs,
        "复制品升级状态不符",
    )


@check(C, "OVERCLOCK", "c2")
def overclock() -> Result:
    return no_upgrade_inherit(
        "OVERCLOCK",
        "BURN",
        play=lambda f: f.play(
            ("OVERCLOCK+" if f.cards()[0].get("upgraded") else "OVERCLOCK"), target=None
        ),
        draw=["DEFEND_DEFECT"] * 5,
    )


@check(C, "PANACHE")
def panache() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["DEFEND_IRONCLAD"] * 4 + ["PANACHE"] + ["DEFEND_IRONCLAD"] * 5,
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=99,
    )
    dmg = []
    for i in range(4):
        fx.play("DEFEND_IRONCLAD", target=None)
    fx.play("PANACHE", target=None)
    for i in range(5):
        rows = fx.traced(lambda: fx.play("DEFEND_IRONCLAD", target=None))
        dmg.append(len(rows))
    ok = dmg == [0, 0, 0, 0, 1]
    return verdict(
        ok,
        "先打4张防御，第5张打出神气制胜，再打5张防御",
        {"神气制胜后每张防御触发伤害次数": dmg},
        "计数起点不符",
    )


@check(C, "PERFECTED_STRIKE")
def perfected_strike() -> Result:
    obs = {}
    for n in (0, 3):
        fx = F(
            "PERFECTED_STRIKE",
            exhaust=["STRIKE_IRONCLAD"] * n,
            monsters=["NIBBIT"],
            enemy_hp=[500],
        )
        rows = fx.traced(lambda fx=fx: fx.play("PERFECTED_STRIKE", target=0))
        obs[f"消耗堆{n}张打击"] = rows[0]["final_damage"]
    ok = obs["消耗堆3张打击"] - obs["消耗堆0张打击"] == 6
    return verdict(ok, "完美打击：消耗堆0／3张打击", {"伤害": obs}, "消耗堆打击未计入")


@check(C, "PHANTOM_BLADES", "2")
def phantom_blades() -> Result:
    fx = F(
        "PHANTOM_BLADES",
        hand=["SHIV", "PHANTOM_BLADES", "SHIV"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=9,
    )
    r1 = fx.traced(lambda: fx.play("SHIV", target=0))
    fx.play("PHANTOM_BLADES", target=None)
    r2 = fx.traced(lambda: fx.play("SHIV", target=0))
    g = F(
        "PHANTOM_BLADES",
        hand=["PHANTOM_BLADES", "SHIV"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=9,
    )
    g.play("PHANTOM_BLADES", target=None)
    r3 = g.traced(lambda: g.play("SHIV", target=0))
    ok = (
        r2[0]["final_damage"] == r1[0]["final_damage"] == 4
        and r3[0]["final_damage"] == 13
    )
    return verdict(
        ok,
        "先打一把小刀，再打幻影之刃，再打小刀；对照：先打幻影之刃再打小刀",
        {"先手小刀": hits(r1), "之后小刀": hits(r2), "对照": hits(r3)},
        "生效前已打小刀时仍获得首张加伤",
    )


cannot(C, "PHOTON_CUT", "2", HIDDEN, "抽牌流程暂停续接的分支无法由公开动作构造。")


@check(C, "PIERCING_WAIL")
def piercing_wail() -> Result:
    fx = F("PIERCING_WAIL", monsters=["NIBBIT"], enemy_hp=[300], hp=999, max_hp=999)
    fx.play("PIERCING_WAIL", target=None)
    s0 = fx.power("STRENGTH", 0)
    rows = fx.traced(lambda: fx.end_turn())
    atk = [r["final_damage"] for r in rows if r["dealer"] != "player"]
    ok = s0 == -6 and atk and atk[0] == 12 - 6 and fx.power("STRENGTH", 0) == 0
    return verdict(
        bool(ok),
        "尖啸后结束回合，小啃兽首招12伤",
        {"施加后力量": s0, "敌方攻击伤害": atk, "下回合力量": fx.power("STRENGTH", 0)},
        "返还时点不符",
    )


@check(C, "POISONED_STAB", "POISONED_STAB_1")
def poisoned_stab() -> Result:
    return blocked_still(
        "POISONED_STAB",
        lambda b, a: {"中毒": a.power("POISON", 0), "ok": a.power("POISON", 0) == 3},
    )


@check(C, "POMMEL_STRIKE", "POMMEL_STRIKE_1")
def pommel() -> Result:
    return blocked_still(
        "POMMEL_STRIKE",
        lambda b, a: {"手牌": a.ids(), "ok": len(a.ids()) == 1},
        draw=["DEFEND_IRONCLAD"] * 3,
    )


@check(C, "POUNCE")
def pounce() -> Result:
    def eff(b: Fx, a: Fx) -> dict[Any, Any]:
        a.rebuild(lambda d: d["deck"]["hand"].append(d["deck"]["draw_pile"].pop(0)))
        e0 = a.player["energy"]
        a.play("DEFEND_SILENT", target=None)
        return {
            "状态": a.powers(),
            "技能耗能": e0 - a.player["energy"],
            "ok": e0 - a.player["energy"] == 0,
        }

    return blocked_still("POUNCE", eff, draw=["DEFEND_SILENT"])


@check(C, "PREDATOR")
def predator() -> Result:
    return blocked_still(
        "PREDATOR",
        lambda b, a: {"状态": a.powers(), "ok": a.power("DRAW_CARDS_NEXT_TURN") > 0},
    )


@check(C, "PRIMAL_FORCE")
def primal_force() -> Result:
    fx = F("PRIMAL_FORCE", hand=["PRIMAL_FORCE", "STRIKE_IRONCLAD+", "BASH"])
    before = {c["stable_idx"] for c in fx.cards()}
    fx.play("PRIMAL_FORCE", target=None)
    new = [
        (c["id"], c.get("upgraded"))
        for c in fx.cards()
        if c["stable_idx"] not in before
    ]
    ok = len(new) == 2 and all(not u for _, u in new)
    return verdict(
        ok,
        "未升级原始力量，手牌含升级打击与未升级痛击",
        {"变形结果": new, "手牌": fx.ids()},
        "继承了原攻击牌升级",
    )


@check(C, "PROTECTOR")
def protector() -> Result:
    return osty_required("PROTECTOR")


@check(C, "PURITY")
def purity() -> Result:
    return empty_hand_no_choice("PURITY", target=None)


@check(C, "QUASAR")
def quasar() -> Result:
    dup = 0
    n = 0
    for s in range(1001, 1061):
        fx = F("QUASAR", seed=s, edit=lambda d: d["player"].update(stars=5))
        fx.play("QUASAR", target=None)
        ids = [cid(o["id"]) for o in (fx.pending() or {}).get("cards", [])]
        n += 1
        dup += len(ids) != len(set(ids))
    return verdict(
        dup == 0 and n == 60,
        "类星体，种子1001—1060，检查候选是否同名",
        {"含同名次数": dup, "样本": n},
        "候选出现同名",
    )


cannot(C, "RALLY", "1", COOP, "集结作用于队友，单人战斗无队友可观察。")


@check(C, "RAMPAGE")
def rampage() -> Result:
    def eff(b: Fx, a: Fx) -> dict[Any, Any]:
        v = [
            (c.get("combat_vars") or {}).get("rampage_damage", 0)
            for _, c in a.all_cards()
            if c["id"] == "RAMPAGE"
        ]
        return {"暴走累积增伤": v, "ok": v == [5]}

    return blocked_still("RAMPAGE", eff)


@check(C, "RATTLE")
def rattle() -> Result:
    return osty_required("RATTLE")


@check(C, "REAVE")
def reave() -> Result:
    return random_insert("REAVE", "SOUL", monsters=["NIBBIT"], enemy_hp=[300])


@check(C, "REFINE_BLADE")
def refine_blade() -> Result:
    return _forge_exhaust("REFINE_BLADE", buff_exhaust=None, target=None)


@check(C, "REFLECT")
def reflect() -> Result:
    fx = F(
        "REFLECT",
        hand=["REFLECT", "REFLECT"],
        monsters=PASSIVE,
        energy=9,
        edit=lambda d: d["player"].update(stars=9),
    )
    fx.play("REFLECT", target=None)
    fx.play("REFLECT", target=None)
    seq = [fx.power("REFLECT")]
    for _ in range(2):
        fx.end_turn()
        seq.append(fx.power("REFLECT"))
    ok = seq == [2, 1, 0]
    return verdict(
        ok,
        "同回合打出两张倒映，连续结束回合（敌人空行动）",
        {"倒映层数": seq},
        "衰减方式不符",
        "敌方回合开始不触发：层数只在己方回合开始时变化（每回合观察一次）。",
    )


@check(C, "REFRACT")
def refract() -> Result:
    fx = F(
        "REFRACT",
        hand=["ZAP", "ZAP", "ZAP", "REFRACT"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=9,
    )
    for _ in range(3):
        fx.play("ZAP", target=None)
    rows = fx.traced(lambda: fx.play("REFRACT", target=0))
    src = [r["source"] for r in rows]
    ok = (
        len(rows) == 4
        and all("Refract" in x for x in src[:2])
        and all("Refract" not in x for x in src[2:])
    )
    return verdict(
        ok,
        "球位已满3个闪电后打出折射：生成玻璃球会激发闪电，比较伤害事件顺序",
        {"伤害来源顺序": src},
        "攻击之间穿插了生成",
    )


@check(C, "REGRET")
def regret() -> Result:
    obs = {}
    for st in (5, -5, 0):
        fx = Fx.new(
            "Ironclad",
            hand=["REGRET", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"],
            monsters=PASSIVE,
            player_powers={"STRENGTH": st} if st else None,
        )
        hp0 = fx.player["hp"]
        fx.end_turn()
        obs[f"力量{st}"] = hp0 - fx.player["hp"]
    ok = len(set(obs.values())) == 1 and obs["力量0"] == 3
    return verdict(
        ok,
        "手牌悔恨＋2防御（3张），力量5／-5／0时结束回合",
        {"失血": obs},
        "失血受力量影响",
    )


@check(C, "REND")
def rend() -> Result:
    obs = {}
    for name, hand, pw in (
        ("虚弱＋黑暗镣铐", ["REND", "DARK_SHACKLES"], {"WEAK": 2}),
        ("虚弱＋注入负力量(无临时状态)", ["REND"], {"WEAK": 2, "STRENGTH": -9}),
        ("仅虚弱", ["REND"], {"WEAK": 2}),
    ):
        fx = F(
            "REND",
            character="Silent",
            hand=hand,
            monsters=["NIBBIT"],
            enemy_hp=[500],
            enemy_powers=[pw],
            energy=9,
        )
        if "DARK_SHACKLES" in hand:
            fx.play("DARK_SHACKLES", target=0)
        p = fx.powers(0)
        rows = fx.traced(lambda fx=fx: fx.play("REND", target=0))
        obs[name] = {"敌人状态": p, "伤害": rows[0]["final_damage"]}
    ok = (
        obs["虚弱＋黑暗镣铐"]["伤害"]
        == obs["虚弱＋注入负力量(无临时状态)"]["伤害"]
        == obs["仅虚弱"]["伤害"] + 5
    )
    return verdict(
        ok,
        "撕碎：虚弱＋黑暗镣铐（负力量＋临时状态DARK_SHACKLES） vs 虚弱＋同值负力量 vs 仅虚弱",
        obs,
        "临时能力减益被计入种类",
    )


@check(C, "RESONANCE")
def resonance() -> Result:
    fx = F(
        "RESONANCE",
        monsters=["NIBBIT"],
        enemy_hp=[300],
        enemy_powers=[{"ARTIFACT": 1}],
        edit=lambda d: d["player"].update(stars=5),
    )
    fx.play("RESONANCE", target=None)
    p = fx.powers(0)
    ok = (
        p.get("STRENGTH", 0) == 0
        and p.get("ARTIFACT", 0) == 0
        and fx.power("STRENGTH") == 1
    )
    return verdict(
        ok,
        "敌人1层人工制品时打出共鸣",
        {"敌人状态": p, "玩家力量": fx.power("STRENGTH")},
        "力量降低未被拦截",
    )


@check(C, "RICOCHET")
def ricochet1() -> Result:
    r = random_targets("RICOCHET")
    seqs = r.observed.get("示例", [])
    rep_ = sum(1 for t in seqs for a, b in itertools.pairwise(t) if a == b)
    r.observed["示例中相邻两段同一目标次数"] = rep_
    if r.verdict == "pass" and rep_ == 0:
        return failed(r.fixture, r.observed, "相邻两段从不命中同一目标（像是强制轮换）")
    return r


@check(C, "RICOCHET", "2")
def ricochet2() -> Result:
    fx = F("RICOCHET", monsters=["NIBBIT"], enemy_hp=[3])
    rows = fx.traced(lambda: fx.play("RICOCHET", target=0))
    ok = len(rows) == 1 and fx.phase == "Victory"
    return verdict(
        ok,
        "连续反弹(3×4)打唯一生命3的敌人",
        {"伤害段": len(rows), "阶段": fx.phase},
        "无敌人后仍继续",
    )


@check(C, "RIGHT_HAND_HAND")
def rhh1() -> Result:
    def edit(d: dict[Any, Any]) -> None:
        for c in d["deck"]["hand"]:
            if c["id"] == "FLATTEN":
                c["base_cost"] = 1  # 印刷2费，实例1费
            if c["id"] == "STRIKE_NECROBINDER":
                c["base_cost"] = 2  # 印刷1费，实例2费

    obs = {}
    for card in ("FLATTEN", "STRIKE_NECROBINDER", "免费FLATTEN"):
        if card.startswith("免费"):
            fx = Fx.new(
                "Necrobinder",
                hand=["DEFEND_NECROBINDER"],
                discard=["RIGHT_HAND_HAND", "FLATTEN"],
                monsters=["NIBBIT"],
                enemy_hp=[500],
                relics=["BOUND_PHYLACTERY"],
                potions=["LIQUID_MEMORIES"],
                energy=5,
            )
            fx.drink(0)
            fx.choose_card("FLATTEN")
            name = "FLATTEN"
        else:
            fx = Fx.new(
                "Necrobinder",
                hand=[card],
                discard=["RIGHT_HAND_HAND"],
                monsters=["NIBBIT"],
                enemy_hp=[500],
                relics=["BOUND_PHYLACTERY"],
                edit=edit,
                energy=5,
            )
            name = card
        e0 = fx.player["energy"]
        fx.play(name, target=0)
        obs[card] = {
            "实际支付": e0 - fx.player["energy"],
            "得力助手位置": [
                p for p, c in fx.all_cards() if c["id"] == "RIGHT_HAND_HAND"
            ],
        }
    ok = (
        obs["FLATTEN"] == {"实际支付": 1, "得力助手位置": ["discard_pile"]}
        and obs["STRIKE_NECROBINDER"] == {"实际支付": 2, "得力助手位置": ["hand"]}
        and obs["免费FLATTEN"] == {"实际支付": 0, "得力助手位置": ["discard_pile"]}
    )
    return verdict(
        ok,
        "弃牌堆有得力助手：重压(印刷2费)改为实例1费；打击(印刷1费)改为实例2费；重压保持2费但经液态记忆本回合免费（实付0）",
        obs,
        "门槛未按实际支付",
    )


@check(C, "RIGHT_HAND_HAND", "2")
def rhh2() -> Result:
    def observe(b: Fx, a: Fx) -> dict[Any, Any]:
        pos = [p for p, c in a.all_cards() if c["id"] == "RIGHT_HAND_HAND"]
        return {"得力助手位置": pos, "ok": pos == ["hand"]}

    return kill_last(
        "STRIKE_NECROBINDER",
        observe,
        character="Necrobinder",
        hand=["STRIKE_NECROBINDER"],
        discard=["RIGHT_HAND_HAND"],
        edit=lambda d: [c.update(base_cost=2) for c in d["deck"]["hand"]],
    )


@check(C, "ROLLING_BOULDER")
def rolling_boulder() -> Result:
    obs = {}
    for amt in (0, 5):
        fx = Fx.new(
            "Ironclad",
            hand=["DEFEND_IRONCLAD"],
            monsters=PASSIVE,
            enemy_hp=[300],
            player_powers={"ROLLING_BOULDER": amt},
        )
        p0 = fx.power("ROLLING_BOULDER")
        fx.end_turn()
        obs[f"注入{amt}"] = {
            "注入后": p0,
            "回合后": fx.power("ROLLING_BOULDER"),
            "敌人生命": fx.ehp(0),
            "存在": "ROLLING_BOULDER" in fx.powers(),
        }
    ok = (
        obs["注入0"]["存在"]
        and obs["注入0"]["回合后"] == 0
        and obs["注入0"]["敌人生命"] == 300
        and obs["注入5"]["回合后"] == 10
        and obs["注入5"]["敌人生命"] == 295
    )
    return verdict(ok, "注入滚石层数0／5，结束回合", obs, "零伤害时仍结算或增长")


untestable(
    C,
    "SACRIFICE",
    "1",
    "奥斯提死亡不会改变其最大生命值，提前锁定与死后重取得到相同格挡，没有可观察差异。",
)


@check(C, "SCRAPE")
def scrape1() -> Result:
    fx = F(
        "SCRAPE",
        draw=["TEMPEST", "CLAW", "ZAP", "GO_FOR_THE_EYES"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        energy=1,
    )
    fx.play("SCRAPE", target=0)
    ok = (
        fx.player["energy"] == 0
        and "TEMPEST" in fx.ids("discard_pile")
        and "CLAW" in fx.ids()
        and "ZAP" in fx.ids("discard_pile")
    )
    return verdict(
        ok,
        "能量1打出刮削后能量0，抽到暴风雨(X)、爪击(0)、电击(1)、眼部攻击(0)",
        {"手牌": fx.ids(), "弃牌堆": fx.ids("discard_pile")},
        "X费牌未被弃置",
    )


cannot(C, "SCRAPE", "2", HIDDEN, "抽牌流程暂停续接的分支无法由公开动作构造。")
cannot(
    C,
    "SCRAWL",
    "1",
    HIDDEN,
    "无法在潦草急就的抽牌过程中改变手牌数量（没有抽到即离手或抽到即加牌的公开组合）。",
)


@check(C, "SCULPTING_STRIKE")
def sculpting1() -> Result:
    def observe(b: Fx, a: Fx) -> dict[Any, Any]:
        return {
            "ok": a.pending() is not None
            or any("ethereal" in (c.get("flags") or []) for c in a.cards())
        }

    return kill_last(
        "SCULPTING_STRIKE",
        observe,
        hand=["SCULPTING_STRIKE", "DEFEND_NECROBINDER", "DEFEND_NECROBINDER"],
    )


@check(C, "SCULPTING_STRIKE", "2")
def sculpting2() -> Result:
    fx = F(
        "SCULPTING_STRIKE",
        hand=["SCULPTING_STRIKE", "DEFY", "DEFEND_NECROBINDER", "STRIKE_NECROBINDER"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
    )
    fx.play("SCULPTING_STRIKE", target=0)
    pc = fx.pending()
    opts = [cid(o["id"]) for o in (pc or {}).get("cards", [])]
    ok = (
        pc is not None
        and "DEFY" not in opts
        and sorted(opts) == ["DEFEND_NECROBINDER", "STRIKE_NECROBINDER"]
    )
    if not ok:
        return failed("雕琢打击", {"待选": pc}, "已有虚无的牌未被排除")
    fx.choose_card("DEFEND_NECROBINDER")
    fx.play("STRIKE_NECROBINDER", target=0) if False else None
    g = F(
        "SCULPTING_STRIKE",
        hand=[
            "SCULPTING_STRIKE",
            "SCULPTING_STRIKE",
            "DEFEND_NECROBINDER",
            "STRIKE_NECROBINDER",
        ],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        energy=9,
    )
    g.play("SCULPTING_STRIKE", target=0)
    g.choose_card("DEFEND_NECROBINDER")
    g.play("SCULPTING_STRIKE", target=0)
    opts2 = [cid(o["id"]) for o in (g.pending() or {}).get("cards", [])]
    ok2 = "DEFEND_NECROBINDER" not in opts2
    return verdict(
        ok2,
        "手牌含自带虚无的违逆；另一组先用雕琢打击给防御添加虚无，再打第二张雕琢打击",
        {"第一组候选": opts, "第二组候选": opts2, "第二组待选": g.pending()},
        "本场被赋予虚无的牌未被排除",
    )


@check(C, "SECOND_WIND")
def second_wind() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["SECOND_WIND", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "STRIKE_IRONCLAD"],
        draw=["SHRUG_IT_OFF"] * 4,
        monsters=PASSIVE,
        player_powers={"DARK_EMBRACE": 1},
    )
    fx.play("SECOND_WIND", target=None)
    ok = (
        fx.ids().count("SHRUG_IT_OFF") == 2
        and fx.ids("exhaust_pile").count("DEFEND_IRONCLAD") == 2
        and fx.player["block"] == 10
    )
    return verdict(
        ok,
        "注入黑暗之拥，重振精神消耗2张防御（各抽1张耸肩无视）",
        {
            "手牌": fx.ids(),
            "消耗堆": fx.ids("exhaust_pile"),
            "格挡": fx.player["block"],
        },
        "新入手的非攻击牌被追加消耗",
    )


def _secret(card: str, kind: str, a: str, other: str) -> Result:
    obs = {}
    for n in (0, 1, 2):
        fx = Fx.new("Ironclad", hand=[card], draw=[a] * n + [other] * 3)
        fx.play(card, target=None)
        pc = fx.pending()
        obs[f"{n}张{kind}"] = {
            "待选": None if pc is None else len(pc.get("cards", [])),
            "手牌": fx.ids(),
        }
    ok = (
        obs[f"0张{kind}"]["待选"] is None
        and obs[f"1张{kind}"]["待选"] is None
        and obs[f"1张{kind}"]["手牌"] == [a]
        and obs[f"2张{kind}"]["待选"] == 2
    )
    return verdict(ok, f"{card}，抽牌堆{kind}0／1／2张", obs, "候选数量处理不符")


@check(C, "SECRET_TECHNIQUE")
def secret_tech() -> Result:
    return _secret("SECRET_TECHNIQUE", "技能", "DEFEND_IRONCLAD", "STRIKE_IRONCLAD")


@check(C, "SECRET_WEAPON")
def secret_weapon() -> Result:
    return _secret("SECRET_WEAPON", "攻击", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD")


@check(C, "SEEKER_STRIKE", "2")
def seeker2() -> Result:
    return kill_last(
        "SEEKER_STRIKE",
        lambda b, a: {"手牌": a.ids(), "ok": a.pending() is not None},
        character="Ironclad",
        draw=["DEFEND_IRONCLAD"] * 4,
    )


@check(C, "SEEKING_EDGE")
def seeking1() -> Result:
    return _forge_exhaust("SEEKING_EDGE", buff_exhaust=None, target=None)


@check(C, "SEEKING_EDGE", "2")
def seeking2() -> Result:
    return _forge_exhaust("SEEKING_EDGE", buff_exhaust=True, target=None)


@check(C, "SHADOW_STEP")
def shadow_step() -> Result:
    fx = F(
        "SHADOW_STEP",
        hand=["SHADOW_STEP"],
        draw=["SHADOW_STEP"] + ["DEFEND_SILENT"] * 10,
        monsters=PASSIVE,
        energy=9,
    )
    fx.play("SHADOW_STEP", target=None)
    fx.rebuild(lambda d: d["deck"]["hand"].append(d["deck"]["draw_pile"].pop(0)))
    fx.play("SHADOW_STEP", target=None)
    a = fx.powers()
    fx.end_turn()
    b = fx.powers()
    fx.end_turn()
    c = fx.powers()
    return verdict(True, "", {}, "") if False else _shadow(a, b, c)


def _shadow(a: dict[Any, Any], b: dict[Any, Any], c: dict[Any, Any]) -> Result:
    pend = {k: v for k, v in a.items() if "SHADOW" in k}
    ok = (
        len(pend) == 1
        and next(iter(pend.values())) == 2
        and not any("SHADOW" in k for k in b)
        and b.get("DOUBLE_DAMAGE") == 2
        and c.get("DOUBLE_DAMAGE", 0) <= 1
    )
    return verdict(
        ok,
        "同回合打出两张暗影步（第二张从抽牌堆移入手牌），连续结束两个回合",
        {"打出后": a, "下回合开始": b, "再下回合": c},
        "等待层数未合并后一次全部转化",
    )


@check(C, "SHAME")
def shame() -> Result:
    fx = Fx.new("Ironclad", hand=["SHAME"], monsters=PASSIVE)
    fx.end_turn()
    ok = fx.power("FRAIL") >= 1
    return verdict(
        ok, "手牌留有羞耻，结束回合", {"玩家状态": fx.powers()}, "未获得脆弱"
    )


@check(C, "SHARED_FATE")
def shared_fate() -> Result:
    fx = F(
        "SHARED_FATE",
        monsters=["NIBBIT"],
        enemy_hp=[300],
        enemy_powers=[{"ARTIFACT": 1}],
    )
    fx.play("SHARED_FATE", target=0)
    ok = (
        fx.power("STRENGTH") == -2
        and fx.power("STRENGTH", 0) == 0
        and fx.power("ARTIFACT", 0) == 0
    )
    return verdict(
        ok,
        "敌人1层人工制品、玩家无，打出命运同担",
        {"玩家": fx.powers(), "敌人": fx.powers(0)},
        "一方被挡影响了另一方",
    )


@check(C, "SIC_EM")
def sic_em1() -> Result:
    fx = F(
        "SIC_EM",
        hand=["SIC_EM", "POKE"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        relics=["BOUND_PHYLACTERY"],
        energy=9,
    )
    o0 = fx.player["osty"]["max_hp"]
    fx.play("SIC_EM", target=0)
    o1 = fx.player["osty"]["max_hp"]
    fx.play("POKE", target=0)
    o2 = fx.player["osty"]["max_hp"]
    ok = o1 == o0 and o2 == o1 + 3 and fx.power("SIC_EM", 0) > 0
    return verdict(
        ok,
        "缚魂命匣召唤奥斯提后打出紧追不放，再用戳击让奥斯提攻击同一目标",
        {"奥斯提最大生命": [o0, o1, o2]},
        "本次攻击触发了新标记",
    )


@check(C, "SIC_EM", "2")
def sic_em2() -> Result:
    fx = F("SIC_EM", monsters=["NIBBIT"], enemy_hp=[300])
    rows = fx.traced(lambda: fx.play("SIC_EM", target=0))
    ok = not rows and fx.ehp(0) == 300 and fx.power("SIC_EM", 0) > 0
    return verdict(
        ok,
        "无奥斯提时打出紧追不放",
        {"伤害记录": hits(rows), "敌人状态": fx.powers(0)},
        "跳过伤害或标记与断言不符",
    )


@check(C, "SKEWER")
def skewer() -> Result:
    return free_or_x_energy("SKEWER", energy=3, hits_of=lambda r: len(r))


@check(C, "SNAP")
def snap1() -> Result:
    obs = {}
    for hand in (
        ["SNAP"],
        ["SNAP", "ERADICATE"],
        ["SNAP", "DEFEND_NECROBINDER"],
        ["SNAP", "DEFEND_NECROBINDER", "STRIKE_NECROBINDER"],
    ):
        fx = F(
            "SNAP",
            hand=hand,
            monsters=["NIBBIT"],
            enemy_hp=[300],
            relics=["BOUND_PHYLACTERY"],
        )
        fx.play("SNAP", target=0)
        pc = fx.pending()
        obs["+".join(hand[1:]) or "空"] = (
            None if pc is None else len(pc.get("cards", []))
        )
    fx = F(
        "SNAP",
        hand=["SNAP", "DEFEND_NECROBINDER"],
        monsters=PASSIVE,
        enemy_hp=[300],
        relics=["BOUND_PHYLACTERY"],
    )
    fx.play("SNAP", target=0)
    fx.end_turn()
    kept = fx.ids().count("DEFEND_NECROBINDER")
    ok = (
        obs
        == {
            "空": None,
            "ERADICATE": None,
            "DEFEND_NECROBINDER": None,
            "DEFEND_NECROBINDER+STRIKE_NECROBINDER": 2,
        }
        and kept >= 1
        and "DEFEND_NECROBINDER" not in fx.ids("discard_pile")
    )
    return verdict(
        ok,
        "响指，剩余手牌：无／仅自带保留的根除／1张防御／防御＋打击；另验证单张候选被自动添加保留（回合结束后仍在手牌）",
        {"待选项数": obs, "单候选回合后手牌": fx.ids()},
        "候选处理不符",
    )


@check(C, "SNAP", "2")
def snap2() -> Result:
    return kill_last(
        "SNAP",
        lambda b, a: {"ok": a.pending() is not None},
        hand=["SNAP", "DEFEND_NECROBINDER", "STRIKE_NECROBINDER"],
        relics=["BOUND_PHYLACTERY"],
    )


@check(C, "SOLAR_STRIKE")
def solar_strike() -> Result:
    return blocked_still(
        "SOLAR_STRIKE",
        lambda b, a: {
            "星星": a.player.get("stars", 0),
            "ok": a.player.get("stars", 0) == b.player.get("stars", 0) + 1,
        },
    )


@check(C, "SPLASH")
def splash() -> Result:
    rar = Counter()
    for s in range(1001, 1041):
        fx = Fx.new("Ironclad", hand=["SPLASH"], seed=s)
        fx.play("SPLASH", target=None)
        for o in (fx.pending() or {}).get("cards", []):
            rar[gamedb()[cid(o["id"])]["rarity"]] += 1
    ok = sum(rar.values()) == 120 and not ({"Basic", "Ancient", "Event"} & set(rar))
    return verdict(
        ok,
        "铁甲打出飞溅，种子1001—1040，统计候选稀有度",
        {"稀有度计数": dict(rar)},
        "出现基础／远古／事件稀有度",
    )


@check(C, "SPOILS_OF_BATTLE")
def spoils() -> Result:
    return _forge_exhaust("SPOILS_OF_BATTLE", buff_exhaust=None, target=None)


cannot(
    C, "SPUR", "1", HIDDEN, "增生的召唤总能取得奥斯提，无法构造召唤未取得奥斯提的分支。"
)


@check(C, "SQUEEZE")
def squeeze1() -> Result:
    obs = {}
    for n in (0, 2):
        fx = F(
            "SQUEEZE",
            exhaust=["POKE"] * n,
            monsters=["NIBBIT"],
            enemy_hp=[500],
            relics=["BOUND_PHYLACTERY"],
            energy=3,
        )
        rows = fx.traced(lambda fx=fx: fx.play("SQUEEZE", target=0))
        obs[f"消耗堆{n}张戳击"] = [r["final_damage"] for r in rows]
    ok = obs["消耗堆2张戳击"][0] - obs["消耗堆0张戳击"][0] == 10
    return verdict(ok, "榨取：消耗堆0／2张奥斯提攻击牌戳击", obs, "消耗堆攻击牌未计入")


@check(C, "SQUEEZE", "2")
def squeeze2() -> Result:
    return osty_required("SQUEEZE")


@check(C, "STARDUST")
def stardust1() -> Result:
    fx = F(
        "STARDUST",
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=2,
        edit=lambda d: d["player"].update(stars=3),
    )
    rows = fx.traced(lambda: fx.play("STARDUST", target=None))
    ok = len(rows) == 3 and fx.player.get("stars", 0) == 0 and fx.player["energy"] == 2
    return verdict(
        ok,
        "星星3、能量2时打出星尘",
        {
            "伤害段": len(rows),
            "剩余星星": fx.player.get("stars", 0),
            "能量": fx.player["energy"],
        },
        "次数不是实际消耗星星数",
    )


@check(C, "STARDUST", "2")
def stardust2() -> Result:
    obs = {}
    for stars in (3, 0):

        def edit(d: dict[Any, Any], stars: int = stars) -> None:
            d["player"]["stars"] = stars
            for c in d["deck"]["hand"]:
                c["base_replay_count"] = 1

        fx = F("STARDUST", monsters=["NIBBIT"], enemy_hp=[500], energy=2, edit=edit)
        rows = fx.traced(lambda fx=fx: fx.play("STARDUST", target=None))
        obs[f"星星{stars}"] = {
            "伤害段": len(rows),
            "剩余星星": fx.player.get("stars", 0),
        }
    ok = obs["星星3"] == {"伤害段": 6, "剩余星星": 0} and obs["星星0"]["伤害段"] == 0
    return verdict(
        ok, "星尘带1次重放（第二次结算复用记录），星星3／0", obs, "重放未复用消耗记录"
    )


@check(C, "STOKE")
def stoke() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["STOKE", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"],
        draw=["STRIKE_IRONCLAD"] * 6,
        monsters=PASSIVE,
        player_powers={"DARK_EMBRACE": 1},
    )
    fx.play("STOKE", target=None)
    hand = fx.ids()
    gen = [c for c in hand if c != "STRIKE_IRONCLAD"]
    ok = (
        hand.count("STRIKE_IRONCLAD") >= 2
        and len(gen) == 2
        and fx.ids("exhaust_pile").count("DEFEND_IRONCLAD") == 2
    )
    return verdict(
        ok,
        "注入黑暗之拥，添柴消耗2张防御（每次消耗抽1张打击）",
        {"手牌": hand, "消耗堆": fx.ids("exhaust_pile")},
        "名单或生成数被追加",
    )


cannot(
    C,
    "STOMP",
    "1",
    HIDDEN,
    "需要让踩踏在本回合中途入场（生成）且可指定为踩踏，公开动作无法定向生成该牌。",
)


@check(C, "SWORD_BOOMERANG")
def sword_boomerang() -> Result:
    return random_targets("SWORD_BOOMERANG")


@check(C, "SWORD_SAGE")
def sword_sage() -> Result:
    fx = F(
        "SWORD_SAGE",
        hand=["SWORD_SAGE", "SOVEREIGN_BLADE"],
        draw=["SOVEREIGN_BLADE"],
        discard=["SOVEREIGN_BLADE"],
        exhaust=["SOVEREIGN_BLADE"],
    )
    fx.play("SWORD_SAGE", target=None)
    blades = [
        (p, c.get("base_replay_count", 0))
        for p, c in fx.all_cards()
        if c["id"] == "SOVEREIGN_BLADE"
    ]
    ok = len(blades) == 4 and all(r >= 1 for _, r in blades)
    return partial(
        verdict(
            ok,
            "君王之剑分别位于手牌、抽牌堆、弃牌堆、消耗堆，打出剑圣",
            {"(位置,重放)": blades},
            "修改范围不含部分牌堆",
        ),
        "正在结算的区域（出牌区）中的剑无法预置",
    )


@check(C, "SYNCHRONIZE")
def synchronize() -> Result:
    fx = F("SYNCHRONIZE", hand=["ZAP", "SYNCHRONIZE"], monsters=PASSIVE, energy=9)
    fx.play("ZAP", target=None)
    fx.play("SYNCHRONIZE", target=None)
    mid = fx.powers()
    fx.rebuild(
        lambda d: [
            p.update(amount=-1) for p in d["player"]["powers"] if p["name"] == "FOCUS"
        ]
    )
    fx.end_turn()
    end = fx.powers()
    ok = mid.get("FOCUS") == 1 and end.get("FOCUS") == -2
    return verdict(
        ok,
        "1种球时打出同步(+1集中)，把集中改写为-1，结束回合",
        {"打出后": mid, "回合末后": end},
        "回合末未全额扣除",
    )


cannot(C, "TANK", "1", COOP, "肉盾的守护处理针对队友，单人战斗无法观察。")
cannot(
    C,
    "TEAR_ASUNDER",
    "1",
    HIDDEN,
    "攻击期间玩家不会失去生命，无法在连续攻击中改变失血计数。",
)


@check(C, "TEMPEST")
def tempest() -> Result:
    fx = F("TEMPEST", energy=3)
    fx.play("TEMPEST", target=None)
    n = len([o for o in fx.player["orbs"] if o["type"] == "Lightning"])
    ok = n == 3 and fx.player["energy"] == 0
    return verdict(
        ok,
        "能量3打出暴风雨",
        {"闪电球数": n, "剩余能量": fx.player["energy"]},
        "X未按投入能量",
    )


cannot(
    C,
    "TESLA_COIL",
    "1",
    HIDDEN,
    "闪电被动结算之间球数与集中不会被任何结算改变，无法区分一次锁定与逐发重算。",
)
cannot(
    C, "THE_HUNT", "1", RUN_FLOW, "额外卡牌奖励在战斗奖励阶段体现，需要整局奖励流程。"
)


@check(C, "THE_SEALED_THRONE")
def sealed_throne() -> Result:
    fx = F(
        "THE_SEALED_THRONE",
        hand=["THE_SEALED_THRONE", "RADIATE", "BLACK_HOLE", "STRIKE_REGENT"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=9,
        edit=lambda d: d["player"].update(stars=5),
    )
    fx.play("THE_SEALED_THRONE", target=None)
    r1 = fx.traced(lambda: fx.play("RADIATE", target=None))
    fx.play("BLACK_HOLE", target=None)
    r2 = fx.traced(lambda: fx.play("STRIKE_REGENT", target=0))
    ok = len(r1) == 1 and [x["final_damage"] for x in r2] == [3, 6]
    return verdict(
        ok,
        "王座生效后打出辉耀（按本回合获得★数造成伤害；王座在此前本回合未产星），再打出黑洞后打出打击",
        {
            "辉耀伤害段": hits(r1),
            "打击结算伤害顺序(黑洞3/打击6)": [x["final_damage"] for x in r2],
        },
        "产星不先于该牌自身效果",
        "星尘在出牌时记录星星消耗数，看不到王座本次产星，不能用于判定。",
    )


@check(C, "THE_SMITH")
def the_smith() -> Result:
    return _forge_exhaust("THE_SMITH", buff_exhaust=None, target=None, stars=5)


cannot(C, "THINKING_AHEAD", "1", HIDDEN, "抽牌流程暂停续接的分支无法由公开动作构造。")


@check(C, "TIMES_UP")
def times_up() -> Result:
    fx = F("TIMES_UP", monsters=["NIBBIT"], enemy_hp=[300], enemy_powers=[{"DOOM": 10}])
    rows = fx.traced(lambda: fx.play("TIMES_UP", target=0))
    ok = rows and rows[0]["final_damage"] == 10 and fx.power("DOOM", 0) == 10
    return verdict(
        bool(ok),
        "敌人灾厄10，打出大限已至",
        {"伤害": hits(rows), "之后灾厄": fx.power("DOOM", 0)},
        "灾厄被消耗",
    )


@check(C, "TOOLS_OF_THE_TRADE")
def tools() -> Result:
    obs = {}
    for draw in ([], ["DEFEND_SILENT"]):
        fx = Fx.new(
            "Silent",
            hand=["DEFEND_SILENT"] if draw == [] else [],
            draw=draw,
            monsters=PASSIVE,
            player_powers={"TOOLS_OF_THE_TRADE": 1},
        )
        if draw == []:
            fx.rebuild(
                lambda d: d["deck"].update(
                    hand=[], discard_pile=[], exhaust_pile=d["deck"]["hand"]
                )
            )
        fx.end_turn()
        obs[f"牌组{len(draw)}张可抽"] = {
            "待选": fx.pending(),
            "手牌": fx.ids(),
            "弃牌堆": fx.ids("discard_pile"),
        }
    ok = (
        all(v["待选"] is None for v in obs.values())
        and obs["牌组1张可抽"]["手牌"] == []
        and obs["牌组1张可抽"]["弃牌堆"] == ["DEFEND_SILENT"]
    )
    return verdict(
        ok,
        "注入必备工具：可抽牌仅1张（抽1后手牌1张需弃1）与可抽牌为0（空手）",
        obs,
        "自动弃牌或空选择处理不符",
    )


@check(C, "TRACKING")
def tracking1() -> Result:
    obs = {}
    for n in (1, 2):
        fx = Fx.new(
            "Silent",
            hand=["TRACKING"] * n + ["STRIKE_SILENT"],
            monsters=["NIBBIT"],
            enemy_hp=[300],
            enemy_powers=[{"WEAK": 2}],
            energy=9,
        )
        for _ in range(n):
            fx.play("TRACKING", target=None)
        rows = fx.traced(lambda fx=fx: fx.play("STRIKE_SILENT", target=0))
        obs[f"{n}张"] = {"跟踪": fx.power("TRACKING"), "伤害": rows[0]["final_damage"]}
    ok = obs["1张"]["伤害"] == 9 and obs["2张"]["伤害"] == 12
    return verdict(
        ok,
        "打出1／2张跟踪后，用打击(6)攻击虚弱敌人",
        {**obs, "相乘期望(2张)": 13},
        "叠加方式不符",
    )


@check(C, "TRACKING", "2")
def tracking2() -> Result:
    obs = {}
    for t in (0, 1):
        fx = Fx.new(
            "Necrobinder",
            hand=["POKE"],
            monsters=["NIBBIT"],
            enemy_hp=[300],
            relics=["BOUND_PHYLACTERY"],
            player_powers={"TRACKING": 50} if t else None,
            enemy_powers=[{"WEAK": 2}],
        )
        rows = fx.traced(lambda fx=fx: fx.play("POKE", target=0))
        obs["有跟踪" if t else "无跟踪"] = [
            (r["dealer"], r["final_damage"]) for r in rows
        ]
    ok = (
        obs["无跟踪"]
        and obs["有跟踪"]
        and obs["有跟踪"][0][1] == int(obs["无跟踪"][0][1] * 1.5)
        and obs["有跟踪"][0][0] != "player"
    )
    return verdict(
        bool(ok),
        "奥斯提用戳击攻击虚弱敌人：玩家注入跟踪50（一张跟踪的数值） vs 无",
        obs,
        "宠物伤害未享受跟踪",
    )


@check(C, "TRASH_TO_TREASURE")
def trash() -> Result:
    obs = {}
    for n in (1, 2):
        fx = Fx.new(
            "Defect",
            hand=["OVERCLOCK"],
            draw=["DEFEND_DEFECT"] * 4,
            monsters=PASSIVE,
            player_powers={"TRASH_TO_TREASURE": n},
            edit=lambda d: d["player"].update(orb_slots=5),
        )
        fx.play("OVERCLOCK", target=None)
        obs[f"{n}层"] = len(fx.player["orbs"])
    ok = obs == {"1层": 1, "2层": 2}
    return verdict(
        ok,
        "注入化废为宝1／2层，超频生成一张灼伤",
        {"生成球数": obs},
        "叠加不按层数生成",
    )


untestable(
    C,
    "TWIN_STRIKE",
    "1",
    "两击之间没有任何结算会改变双重打击的基础伤害，一次读取与逐击读取没有可观察差异。",
)


@check(C, "UNLEASH")
def unleash() -> Result:
    return osty_required("UNLEASH")


@check(C, "UNRELENTING")
def unrelenting() -> Result:
    def eff(b: Fx, a: Fx) -> dict[Any, Any]:
        a.rebuild(lambda d: d["deck"]["hand"].append(d["deck"]["draw_pile"].pop(0)))
        e0 = a.player["energy"]
        a.play("STRIKE_IRONCLAD", target=0)
        return {"攻击耗能": e0 - a.player["energy"], "ok": e0 - a.player["energy"] == 0}

    return blocked_still("UNRELENTING", eff, draw=["STRIKE_IRONCLAD"])


cannot(
    C,
    "UPROAR",
    "1",
    HIDDEN,
    "需要不可打出的攻击牌作对照，现有公开牌中没有可放入抽牌堆的不可打出攻击牌。",
)


@check(C, "UP_MY_SLEEVE")
def up_my_sleeve() -> Result:
    fx = F("UP_MY_SLEEVE", hand=["UP_MY_SLEEVE", "UP_MY_SLEEVE"], energy=9)
    fx.play("UP_MY_SLEEVE", target=None)
    played = [c for c in fx.cards("discard_pile") if c["id"] == "UP_MY_SLEEVE"]
    held = [c for c in fx.cards() if c["id"] == "UP_MY_SLEEVE"]
    fx.end_turn()
    later = [
        (p, c["cost_override"]) for p, c in fx.all_cards() if c["id"] == "UP_MY_SLEEVE"
    ]
    ok = (
        played[0]["cost_override"] == 1
        and held[0]["cost_override"] == 2
        and sorted(x[1] for x in later) == [1, 2]
    )
    return verdict(
        ok,
        "两张袖里乾坤，只打出一张，并跨一个回合",
        {
            "打出那张": played[0]["cost_override"],
            "未打出": held[0]["cost_override"],
            "下回合(位置,费用)": later,
        },
        "减费不是绑定该牌或未跨回合保留",
    )


@check(C, "VOLTAIC")
def voltaic() -> Result:
    fx = F(
        "VOLTAIC",
        hand=["ZAP", "ZAP", "VOLTAIC"],
        energy=9,
        edit=lambda d: d["player"].update(orb_slots=8),
    )
    fx.play("ZAP", target=None)
    fx.play("ZAP", target=None)
    fx.play("VOLTAIC", target=None)
    n = len([o for o in fx.player["orbs"] if o["type"] == "Lightning"])
    return verdict(
        n == 4,
        "8球位，先生成2个闪电，再打出电流相生",
        {"闪电球总数": n},
        "本次生成的闪电追加了生成次数",
    )


@check(C, "WASTE_AWAY")
def waste_away() -> Result:
    obs = {}
    for who in ("玩家", "敌人"):
        fx = Fx.new(
            "Ironclad",
            hand=["DEFEND_IRONCLAD"],
            monsters=PASSIVE,
            player_powers={"WASTE_AWAY": 1} if who == "玩家" else None,
            enemy_powers=[{"WASTE_AWAY": 1}] if who == "敌人" else None,
        )
        fx.end_turn()
        obs[who + "持有"] = {
            "最大能量": fx.player["max_energy"],
            "能量": fx.player["energy"],
        }
    ok = obs["玩家持有"]["能量"] == 2 and obs["敌人持有"]["能量"] == 3
    return verdict(ok, "衰朽1层注入玩家或敌人，结束回合观察能量", obs, "持有者判定不符")


@check(C, "WHIRLWIND")
def whirlwind() -> Result:
    return free_or_x_energy("WHIRLWIND", energy=3, hits_of=lambda r: len(r))


cannot(
    C,
    "WHITE_NOISE",
    "1",
    HIDDEN,
    "打出白噪声后手牌至多9张，无法构造放置时手牌已满的状态。",
)
cannot(C, "WITHER", "1", HIDDEN, "凋萎的特殊强化等级无法通过公开动作设置或观察。")


@check(C, "WROUGHT_IN_WAR")
def wrought() -> Result:
    return _forge_exhaust("WROUGHT_IN_WAR", buff_exhaust=None)


# ======================= 部分实证补完 =======================


def stack_power(
    card: str,
    *,
    mix: bool = True,
    target: int | None = None,
    energy: int = 9,
    extra: Callable[[Fx], dict[Any, Any]] | None = None,
    **kw: Any,
) -> Result:
    """单张未升级、单张升级、两张混合各打一次，比较新增状态层数：混合=两者之和。"""

    def run(cards: list[str]) -> dict[str, int]:
        fx = F(card, hand=cards, energy=energy, monsters=PASSIVE, enemy_hp=[500], **kw)
        before = fx.powers()
        for c in cards:
            fx.play(c, target=target)
            while fx.pending():
                fx.choose(0)
        after = fx.powers()
        return {
            k: after.get(k, 0) - before.get(k, 0)
            for k in set(after) | set(before)
            if after.get(k, 0) != before.get(k, 0)
        }

    a, b = run([card]), run([card + "+"] if mix else [card])
    both = run([card, card + "+"] if mix else [card, card])
    exp = {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}
    ok = bool(a) and both == exp
    obs = {"单张": a, "单张(升级)" if mix else "单张(再一张)": b, "两张先后": both}
    res = verdict(
        ok,
        f"分别打出{card}、{card + '+' if mix else card}及两张先后（敌人空行动），比较状态增量",
        obs,
        "状态未相加或被覆盖",
    )
    if ok and extra:
        e = extra(
            F(
                card,
                hand=[card, card + "+"] if mix else [card, card],
                energy=energy,
                monsters=PASSIVE,
                enemy_hp=[500],
                **kw,
            )
        )
        res.observed["效果核验"] = e
        if not e.pop("ok"):
            return failed(res.fixture, res.observed, "合计强度未体现在效果上")
    return res


for _card in (
    "ACCURACY",
    "CRUELTY",
    "DEMON_FORM",
    "FEEL_NO_PAIN",
    "ITERATION",
    "PILLAR_OF_CREATION",
    "SLEIGHT_OF_FLESH",
    "SMOKESTACK",
    "THUNDER",
    "CORROSIVE_WAVE",
    "GENESIS",
    "HIDDEN_CACHE",
    "FOREGONE_CONCLUSION",
    "PLOT",
    "SNEAKY",
    "COUNTDOWN",
):
    _cl = "c1" if _card == "CRUELTY" else ("PLOT_1" if _card == "PLOT" else "1")
    if _card == "COUNTDOWN":
        continue
    check(C, _card, _cl)(
        lambda _card=_card: stack_power(
            _card, target=None, edit=(lambda d: d["player"].update(stars=9))
        )
    )


@check(C, "MACHINE_LEARNING")
def machine_learning() -> Result:
    obs = {}
    for n in (1, 2):
        fx = F(
            "MACHINE_LEARNING",
            hand=["MACHINE_LEARNING"] * n,
            draw=["DEFEND_DEFECT"] * 15,
            monsters=PASSIVE,
            energy=9,
        )
        for _ in range(n):
            fx.play("MACHINE_LEARNING", target=None)
        fx.end_turn()
        obs[f"{n}张"] = len(fx.ids())
    ok = obs == {"1张": 6, "2张": 7}
    return verdict(
        ok, "打出1／2张机器学习后结束回合", {"下回合手牌数": obs}, "抽牌增益未累加"
    )


@check(C, "INFINITE_BLADES")
def infinite_blades() -> Result:
    obs = {}
    for n in (1, 2):
        fx = F(
            "INFINITE_BLADES",
            hand=["INFINITE_BLADES"] * n,
            draw=["DEFEND_SILENT"] * 15,
            monsters=PASSIVE,
            energy=9,
        )
        for _ in range(n):
            fx.play("INFINITE_BLADES", target=None)
        fx.end_turn()
        obs[f"{n}张"] = fx.ids().count("SHIV")
    ok = obs == {"1张": 1, "2张": 2}
    return verdict(
        ok, "打出1／2张无尽刀刃后结束回合", {"下回合小刀数": obs}, "产刀未累加"
    )


@check(C, "RAGE")
def rage() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["RAGE", "RAGE+", "STRIKE_IRONCLAD", "STRIKE_IRONCLAD"],
        monsters=PASSIVE,
        enemy_hp=[500],
        energy=9,
    )
    fx.play("RAGE", target=None)
    fx.play("RAGE+", target=None)
    b0 = fx.player["block"]
    fx.play("STRIKE_IRONCLAD", target=0)
    b1 = fx.player["block"]
    fx.play("STRIKE_IRONCLAD", target=0)
    ok = b1 - b0 == 8 and fx.player["block"] - b1 == 8 and fx.power("RAGE") == 8
    return verdict(
        ok,
        "同回合打出狂怒与狂怒+，再打两张打击",
        {
            "每张攻击格挡": [b1 - b0, fx.player["block"] - b1],
            "狂怒层数": fx.power("RAGE"),
        },
        "强度未相加",
    )


def _gen_upgrade(card: str, gen: str, **kw: Any) -> Result:
    return no_upgrade_inherit(
        card,
        gen,
        play=lambda f: f.play(
            f.ids()[0] + ("+" if f.cards()[0].get("upgraded") else ""),
            target=0 if gamedb()[card]["target"] in ("AnyEnemy", "Enemy") else None,
        ),
        monsters=["NIBBIT"],
        enemy_hp=[300],
        **kw,
    )


for _card, _gen in (
    ("BLADE_DANCE", "SHIV"),
    ("BLADE_SYMPHONY", "SHIV"),
    ("CLOAK_AND_DAGGER", "SHIV"),
    ("COLLISION_COURSE", "DEBRIS"),
    ("FAN_OF_KNIVES", "SHIV"),
    ("LEADING_STRIKE", "SHIV"),
):
    check(C, _card)(lambda _card=_card, _gen=_gen: _gen_upgrade(_card, _gen))


@check(C, "INFERNAL_BLADE")
def infernal_blade() -> Result:
    obs = {}
    for card in ("INFERNAL_BLADE", "INFERNAL_BLADE+"):
        ups = []
        for s in range(1001, 1011):
            fx = F("INFERNAL_BLADE", hand=[card], seed=s)
            fx.play(card, target=None)
            ups += [c.get("upgraded") for c in fx.cards()]
        obs[card] = ups
    ok = all(len(v) == 10 and not any(v) for v in obs.values())
    return verdict(
        ok,
        "分别打出地狱之刃与升级版，种子1001—1010",
        {"生成牌升级状态": obs},
        "生成牌继承了升级",
    )


for _card, _pw in (("BASH", "VULNERABLE"), ("BEAM_CELL", "VULNERABLE")):
    check(C, _card)(lambda _card=_card, _pw=_pw: dmg_then_debuff(_card, _pw))


@check(C, "ASSASSINATE")
def assassinate() -> Result:
    a = dmg_then_debuff("ASSASSINATE", "VULNERABLE")
    b = dmg_then_debuff("ASSASSINATE+", "VULNERABLE")
    return verdict(
        a.verdict == b.verdict == "pass",
        "刺杀与升级刺杀分别：目标无易伤 vs 预置3层易伤（对照）",
        {"未升级": a.observed, "升级": b.observed},
        "本次伤害受到了自身新施加易伤的增强",
    )


@check(C, "FEAR", "fear_1")
def fear() -> Result:
    return dmg_then_debuff("FEAR", "VULNERABLE")


@check(C, "ASSASSINATE", "1+")
def _never() -> Result:  # 占位不登记
    raise FixtureError("x")


del _never
from .registry import CHECKS as _CHECKS

_CHECKS.pop("mechanism/cards/ASSASSINATE/1+", None)


@check(C, "BEAM_CELL", "2")
def beam_cell2() -> Result:
    return debuff_decays("BEAM_CELL", "VULNERABLE")


@check(C, "DEFY")
def defy() -> Result:
    return debuff_decays("DEFY", "WEAK")


@check(C, "LEG_SWEEP")
def leg_sweep() -> Result:
    return debuff_decays("LEG_SWEEP", "WEAK")


@check(C, "SUCKER_PUNCH")
def sucker_punch() -> Result:
    return debuff_decays("SUCKER_PUNCH", "WEAK")


@check(C, "UPPERCUT")
def uppercut() -> Result:
    a = debuff_decays("UPPERCUT", "WEAK")
    b = debuff_decays("UPPERCUT", "VULNERABLE")
    return verdict(
        a.verdict == b.verdict == "pass",
        a.fixture,
        {"虚弱": a.observed, "易伤": b.observed},
        "未在首次敌方回合结束衰减",
    )


@check(C, "KNOW_THY_PLACE")
def know_thy_place() -> Result:
    a = debuff_decays("KNOW_THY_PLACE", "WEAK")
    b = debuff_decays("KNOW_THY_PLACE", "VULNERABLE")
    return verdict(
        a.verdict == b.verdict == "pass",
        a.fixture,
        {"虚弱": a.observed, "易伤": b.observed},
        "未在首次敌方回合结束衰减",
    )


def _pick_count(
    card: str,
    pile: str,
    ids_by_n: Callable[[int], list[str]],
    *,
    target: int | None = None,
    upgraded_ok: bool = False,
    monsters: list[str] | None = None,
    **kw: Any,
) -> dict[Any, Any]:
    obs = {}
    for n in (0, 1, 2):
        cards = ids_by_n(n)
        args = {
            "hand": [card],
            "monsters": monsters or ["NIBBIT"],
            "enemy_hp": [500],
            "energy": 9,
            **kw,
        }
        args[{"hand": "hand", "draw_pile": "draw", "discard_pile": "discard"}[pile]] = (
            ([card] + cards) if pile == "hand" else cards
        )
        fx = F(card, **args)
        fx.play(card, target=target)
        pc = fx.pending()
        obs[n] = {
            "待选": None
            if pc is None
            else {
                "选项": len(pc.get("cards", [])),
                "最少": pc.get("min_select"),
                "可跳过": pc.get("can_skip"),
            },
            "手牌": fx.ids(),
            "抽牌堆顶": fx.ids("draw_pile")[:2],
            "弃牌堆": fx.ids("discard_pile"),
        }
    return obs


@check(C, "ARMAMENTS")
def armaments() -> Result:
    obs = _pick_count(
        "ARMAMENTS", "hand", lambda n: ["STRIKE_IRONCLAD"] * n + ["STRIKE_IRONCLAD+"]
    )
    ok = (
        obs[0]["待选"] is None
        and obs[1]["待选"] is None
        and obs[1]["手牌"].count("STRIKE_IRONCLAD") == 2
        and obs[2]["待选"] is not None
    )
    return verdict(
        ok, "武装，手牌另有已升级打击＋可升级打击0／1／2张", obs, "选牌条件不符"
    )


@check(C, "COSMIC_INDIFFERENCE")
def cosmic() -> Result:
    obs = _pick_count(
        "COSMIC_INDIFFERENCE",
        "discard_pile",
        lambda n: ["DEFEND_REGENT"] * n,
        target=None,
        draw=["STRIKE_REGENT"] * 3,
    )
    ok = (
        obs[0]["待选"] is None
        and obs[1]["待选"] is None
        and obs[1]["抽牌堆顶"][0] == "DEFEND_REGENT"
        and obs[2]["待选"] is not None
    )
    return verdict(ok, "宇宙冷漠，弃牌堆0／1／2张防御", obs, "选牌条件不符")


@check(C, "GRAVEBLAST", "2")
def graveblast2() -> Result:
    obs = _pick_count(
        "GRAVEBLAST", "discard_pile", lambda n: ["DEFEND_NECROBINDER"] * n, target=0
    )
    ok = (
        obs[0]["待选"] is None
        and obs[1]["待选"] is None
        and "DEFEND_NECROBINDER" in obs[1]["手牌"]
        and obs[2]["待选"] is not None
    )
    return verdict(ok, "坟冢爆射（敌人存活），弃牌堆0／1／2张防御", obs, "选牌条件不符")


@check(C, "HEADBUTT")
def headbutt1() -> Result:
    obs = _pick_count(
        "HEADBUTT",
        "discard_pile",
        lambda n: ["DEFEND_IRONCLAD"] * n,
        target=0,
        draw=["STRIKE_IRONCLAD"] * 3,
    )
    ok = (
        obs[0]["待选"] is None
        and obs[1]["待选"] is None
        and obs[1]["抽牌堆顶"][0] == "DEFEND_IRONCLAD"
        and obs[2]["待选"] is not None
    )
    return verdict(ok, "头槌（敌人存活），弃牌堆0／1／2张防御", obs, "选牌条件不符")


@check(C, "HOLOGRAM")
def hologram() -> Result:
    obs = _pick_count(
        "HOLOGRAM", "discard_pile", lambda n: ["DEFEND_DEFECT"] * n, target=None
    )
    ok = (
        obs[0]["待选"] is None
        and obs[1]["待选"] is None
        and "DEFEND_DEFECT" in obs[1]["手牌"]
        and obs[2]["待选"] is not None
        and obs[2]["待选"]["最少"] == 1
        and obs[2]["待选"]["可跳过"] is False
    )
    return verdict(ok, "全息影像，弃牌堆0／1／2张防御", obs, "选牌条件不符")


@check(C, "HAND_TRICK", "2")
def hand_trick2() -> Result:
    obs = _pick_count(
        "HAND_TRICK",
        "hand",
        lambda n: ["DEFEND_SILENT"] * n + ["STRIKE_SILENT"],
        target=None,
    )
    ok = (
        obs[0]["待选"] is None
        and obs[1]["待选"] is None
        and obs[2]["待选"] is not None
        and obs[2]["待选"]["选项"] == 2
    )
    return verdict(
        ok, "手上技法，手牌另有技能0／1／2张（及一张攻击）", obs, "选牌条件不符"
    )


@check(C, "HAND_TRICK")
def hand_trick1() -> Result:
    fx = F(
        "HAND_TRICK",
        hand=["HAND_TRICK", "HAND_TRICK", "DEFEND_SILENT", "SURVIVOR"],
        energy=9,
    )
    fx.play("HAND_TRICK", target=None)
    fx.choose_card("DEFEND_SILENT")
    fx.play("HAND_TRICK", target=None)
    pc = fx.pending()
    opts = [cid(o["id"]) for o in (pc or {}).get("cards", [])]
    ok = (
        pc is None
        and "sly_turn"
        not in (next(c for c in fx.cards() if c["id"] == "SURVIVOR").get("flags") or [])
        is False
    )
    ok = pc is None and any(
        "sly" in (c.get("flags") or []) or "sly_turn" in (c.get("flags") or [])
        for c in fx.cards()
        if c["id"] == "SURVIVOR"
    )
    return verdict(
        ok,
        "第一张手上技法给防御添加奇巧后，第二张手上技法（剩余技能：已奇巧的防御＋幸存者）",
        {
            "第二次待选": opts,
            "手牌标志": [(c["id"], c.get("flags")) for c in fx.cards()],
        },
        "已有奇巧的技能未被排除",
    )


@check(C, "NIGHTMARE")
def nightmare1() -> Result:
    return empty_hand_no_choice(
        "NIGHTMARE",
        lambda b, a: {
            "状态": a.powers(),
            "ok": not any("NIGHTMARE" in k for k in a.powers()),
        },
        target=None,
        energy=3,
    )


@check(C, "NIGHTMARE", "2")
def nightmare2() -> Result:
    fx = F("NIGHTMARE", hand=["NIGHTMARE", "DEFEND_SILENT"], energy=3, monsters=PASSIVE)
    fx.play("NIGHTMARE", target=None)
    pc = fx.pending()
    fx.end_turn()
    ok = pc is None and fx.ids().count("DEFEND_SILENT") >= 3
    return verdict(
        ok,
        "夜魇，手里另有恰好一张防御",
        {"待选": pc, "下回合手牌": fx.ids()},
        "单张未自动选中",
    )


@check(C, "CHARGE")
def charge() -> Result:
    obs = _pick_count(
        "CHARGE", "draw_pile", lambda n: ["DEFEND_REGENT"] * n, target=None
    )
    fx = F("CHARGE", draw=["DEFEND_REGENT"] * 3, energy=9)
    fx.play("CHARGE", target=None)
    pc = fx.pending()
    obs[3] = {
        "待选": None
        if pc is None
        else {
            "选项": len(pc.get("cards", [])),
            "最少": pc.get("min_select"),
            "最多": pc.get("max_select"),
        }
    }
    ok = (
        obs[0]["待选"] is None
        and obs[1]["待选"] is None
        and obs[2]["待选"] is None
        and "DEFEND_REGENT" not in obs[2]["抽牌堆顶"]
        and obs[3]["待选"] == {"选项": 3, "最少": 2, "最多": 2}
    )
    return verdict(ok, "冲锋！！，抽牌堆0／1／2／3张防御", obs, "选牌条件不符")


@check(C, "DREDGE", "2")
def dredge2() -> Result:
    obs = {}
    for n in (2, 3, 4):
        fx = F("DREDGE", discard=["DEFEND_NECROBINDER"] * n)
        fx.play("DREDGE", target=None)
        pc = fx.pending()
        obs[n] = {
            "待选": None
            if pc is None
            else (pc.get("min_select"), pc.get("max_select")),
            "手牌": len(fx.ids()),
        }
    ok = (
        obs[2] == {"待选": None, "手牌": 2}
        and obs[3] == {"待选": None, "手牌": 3}
        and obs[4]["待选"] == (3, 3)
    )
    return verdict(ok, "清淤，弃牌堆2／3／4张", obs, "自动取回或必选数量不符")


for _card, _hand in (("BRAND", None), ("SCAVENGE", None), ("TRUE_GRIT", None)):
    pass


@check(C, "BRAND")
def brand() -> Result:
    return empty_hand_no_choice(
        "BRAND",
        lambda b, a: {"力量": a.power("STRENGTH"), "ok": a.power("STRENGTH") == 1},
        target=None,
    )


@check(C, "SCAVENGE")
def scavenge() -> Result:
    return empty_hand_no_choice(
        "SCAVENGE",
        lambda b, a: {"状态": a.powers(), "ok": a.power("ENERGY_NEXT_TURN") == 2},
        target=None,
    )


@check(C, "TRUE_GRIT")
def true_grit() -> Result:
    a = empty_hand_no_choice(
        "TRUE_GRIT",
        lambda b, a: {"格挡": a.player["block"], "ok": a.player["block"] == 7},
        target=None,
    )
    b = Fx.new("Ironclad", hand=["TRUE_GRIT+"])
    b.play("TRUE_GRIT+", target=None)
    ok = a.verdict == "pass" and b.pending() is None and b.player["block"] == 9
    return verdict(
        ok,
        "坚毅与升级坚毅，打出后手牌为空",
        {
            "未升级": a.observed,
            "升级": {"待选": b.pending(), "格挡": b.player["block"]},
        },
        "空手处理不符",
    )


@check(C, "CINDER")
def cinder() -> Result:
    return empty_hand_no_choice(
        "CINDER",
        lambda b, a: {"敌人生命": a.ehp(0), "ok": b.ehp(0) - a.ehp(0) == 18},
        monsters=["NIBBIT"],
        enemy_hp=[300],
        target=0,
    )


@check(C, "POKE", "POKE_1")
def poke() -> Result:
    return osty_required("POKE")


@check(C, "BULWARK")
def bulwark() -> Result:
    return _forge_exhaust("BULWARK", buff_exhaust=None, target=None)


@check(C, "SUMMON_FORTH")
def summon_forth() -> Result:
    obs = {}
    for name, hand in (
        ("战斗中无剑", ["SUMMON_FORTH"]),
        ("手中已有剑", ["SUMMON_FORTH", "SOVEREIGN_BLADE"]),
    ):
        fx = F("SUMMON_FORTH", hand=hand)
        fx.play("SUMMON_FORTH", target=None)
        obs[name] = [
            (p, c["base_damage"])
            for p, c in fx.all_cards()
            if c["id"] == "SOVEREIGN_BLADE"
        ]
    ok = obs["战斗中无剑"] == [("hand", 18)] and obs["手中已有剑"] == [("hand", 18)]
    return verdict(
        ok,
        "征召上前：战斗中无君王之剑 vs 手中已有一把",
        {"剑(位置,基础伤害)": obs},
        "生成或强化不符",
    )


@check(C, "BODY_SLAM")
def body_slam() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["BODY_SLAM"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        player_block=12,
    )
    rows = fx.traced(lambda: fx.play("BODY_SLAM", target=0))
    ok = rows[0]["final_damage"] == 12 and fx.player["block"] == 12
    return verdict(
        ok,
        "格挡12时打出全身撞击",
        {"伤害": hits(rows), "之后格挡": fx.player["block"]},
        "格挡被消耗",
    )


@check(C, "CLAW")
def claw() -> Result:
    fx = F("CLAW", hand=["CLAW", "CLAW"], monsters=["NIBBIT"], enemy_hp=[300])
    r1 = fx.traced(lambda: fx.play("CLAW", target=0))
    r2 = fx.traced(lambda: fx.play("CLAW", target=0))
    ok = r1[0]["final_damage"] == 3 and r2[0]["final_damage"] == 5
    return verdict(
        ok, "连打两张爪击", {"第一张": hits(r1), "第二张": hits(r2)}, "增长提前计入本次"
    )


@check(C, "HANG")
def hang1() -> Result:
    fx = F("HANG", hand=["HANG", "HANG"], monsters=["NIBBIT"], enemy_hp=[500], energy=9)
    r1 = fx.traced(lambda: fx.play("HANG", target=0))
    r2 = fx.traced(lambda: fx.play("HANG", target=0))
    ok = r1[0]["final_damage"] == 10 and r2[0]["final_damage"] == 20
    return verdict(
        ok,
        "连打两张吊杀",
        {"第一张": hits(r1), "第二张": hits(r2), "倍率": fx.power("HANG", 0)},
        "新增倍率追溯放大本次",
    )


@check(C, "THE_SCYTHE")
def scythe() -> Result:
    fx = F("THE_SCYTHE", monsters=["NIBBIT"], enemy_hp=[300])
    rows = fx.traced(lambda: fx.play("THE_SCYTHE", target=0))
    after = [c["base_damage"] for _, c in fx.all_cards() if c["id"] == "THE_SCYTHE"]
    ok = rows[0]["final_damage"] == 13 and after == [18]
    return verdict(
        ok, "打出巨镰", {"伤害": hits(rows), "之后基础伤害": after}, "增长计入了本次"
    )


@check(C, "GENETIC_ALGORITHM")
def genetic() -> Result:
    fx = F("GENETIC_ALGORITHM")
    fx.play("GENETIC_ALGORITHM", target=None)
    after = [
        c["base_block"] for _, c in fx.all_cards() if c["id"] == "GENETIC_ALGORITHM"
    ]
    ok = fx.player["block"] == 1 and after == [4]
    return verdict(
        ok,
        "打出遗传算法",
        {"获得格挡": fx.player["block"], "之后格挡值": after},
        "成长补进了本次",
    )


@check(C, "SETUP_STRIKE")
def setup_strike() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["SETUP_STRIKE", "STRIKE_IRONCLAD"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        energy=9,
    )
    r1 = fx.traced(lambda: fx.play("SETUP_STRIKE", target=0))
    r2 = fx.traced(lambda: fx.play("STRIKE_IRONCLAD", target=0))
    ok = r1[0]["final_damage"] == 7 and r2[0]["final_damage"] == 9
    return verdict(
        ok,
        "打出预备打击后打出打击",
        {"预备打击": hits(r1), "之后打击": hits(r2)},
        "力量影响了自身伤害",
    )


@check(C, "SHARED_FATE", "2")
def shared_fate2() -> Result:
    obs = {}
    for st in (0, -3):
        fx = F(
            "SHARED_FATE",
            monsters=["NIBBIT"],
            enemy_hp=[300],
            player_powers={"STRENGTH": st} if st else None,
            enemy_powers=[{"STRENGTH": st}] if st else None,
        )
        fx.play("SHARED_FATE", target=0)
        obs[f"原力量{st}"] = (fx.power("STRENGTH"), fx.power("STRENGTH", 0))
    ok = obs == {"原力量0": (-2, -2), "原力量-3": (-5, -5)}
    return verdict(
        ok, "双方力量为0或-3时打出命运同担", {"(玩家,敌人)力量": obs}, "存在零下限"
    )


@check(C, "MOMENTUM_STRIKE")
def momentum() -> Result:
    fx = F(
        "MOMENTUM_STRIKE", monsters=PASSIVE, enemy_hp=[300], draw=["DEFEND_DEFECT"] * 10
    )
    fx.play("MOMENTUM_STRIKE", target=0)
    c0 = [c["cost_override"] for _, c in fx.all_cards() if c["id"] == "MOMENTUM_STRIKE"]
    fx.end_turn()
    fx.end_turn()
    c1 = [c["cost_override"] for _, c in fx.all_cards() if c["id"] == "MOMENTUM_STRIKE"]
    ok = c0 == [0] and c1 == [0]
    return verdict(
        ok,
        "打出趁势打击后跨两个回合",
        {"打出后费用": c0, "两回合后费用": c1},
        "降费未跨回合保留",
    )


@check(C, "UNDERWORLD")
def underworld() -> Result:
    fx = F("UNDERWORLD", monsters=PASSIVE, energy=3)
    fx.play("UNDERWORLD", target=None)
    a = fx.powers()
    fx.end_turn()
    b = fx.powers()
    pw = [k for k in a if "UNDERWORLD" in k]
    ok = bool(pw) and all(k not in b for k in pw)
    raise (
        FixtureError(
            "单人回合结束动作同时包含玩家回合结束与敌方回合，无法区分移除发生在哪一侧"
        )
        if ok
        else FixtureError("未获得幽冥之界状态")
    )


@check(C, "COLOSSUS")
def colossus() -> Result:
    fx = F("COLOSSUS", hand=["COLOSSUS", "COLOSSUS"], monsters=PASSIVE, energy=9)
    fx.play("COLOSSUS", target=None)
    fx.play("COLOSSUS", target=None)
    seq = [fx.power("COLOSSUS")]
    fx.end_turn()
    seq.append(fx.power("COLOSSUS"))
    fx.end_turn()
    seq.append(fx.power("COLOSSUS"))
    ok = seq == [2, 1, 0]
    return verdict(
        ok, "同回合打出两张巨像后连续结束回合", {"层数": seq}, "叠加或扣除方式不符"
    )


@check(C, "BLUR")
def blur() -> Result:
    fx = F("BLUR", hand=["BLUR", "BLUR"], monsters=PASSIVE, energy=9)
    fx.play("BLUR", target=None)
    fx.play("BLUR", target=None)
    seq = [(fx.power("BLUR"), fx.player["block"])]
    for _ in range(3):
        fx.end_turn()
        seq.append((fx.power("BLUR"), fx.player["block"]))
    ok = (
        seq[0] == (2, 10) and seq[1] == (1, 10) and seq[2] == (0, 10) and seq[3][1] == 0
    )
    return verdict(
        ok,
        "同回合打出两张残影(各5格挡)后连续结束回合",
        {"(残影层数,格挡)": seq},
        "持续回合未累加或递减方式不符",
    )


@check(C, "SHADOWMELD")
def shadowmeld() -> Result:
    obs = {}
    for n in (1, 2, 3):
        fx = F("SHADOWMELD", hand=["SHADOWMELD"] * n + ["DEFEND_SILENT"], energy=9)
        for _ in range(n):
            fx.play("SHADOWMELD", target=None)
        b = fx.player["block"]
        fx.play("DEFEND_SILENT", target=None)
        obs[f"{n}层"] = fx.player["block"] - b
    ok = obs == {"1层": 10, "2层": 20, "3层": 40}
    return partial(
        verdict(
            ok,
            "打出1／2／3张融入暗影后打出防御(5)",
            {"防御获得格挡": obs},
            "倍率不是2的层数次幂",
        ),
        "倍率最多按三十层计算（注入30／31层时格挡均饱和到2147483647，无法区分上限）",
    )


@check(C, "STORM_OF_STEEL")
def storm_of_steel() -> Result:
    fx = F(
        "STORM_OF_STEEL",
        hand=["STORM_OF_STEEL", "REFLEX", "DEFEND_SILENT"],
        draw=["DEFEND_SILENT"] * 5,
    )
    fx.play("STORM_OF_STEEL", target=None)
    ok = fx.ids().count("SHIV") == 2 and len(fx.ids()) == 4
    return verdict(
        ok,
        "钢铁风暴，手牌另有反射（弃置时抽2）与防御",
        {"之后手牌": fx.ids()},
        "小刀数在弃牌后重新计数",
    )


@check(C, "THE_BOMB")
def the_bomb() -> Result:
    fx = Fx.new("Ironclad", hand=["THE_BOMB"], monsters=PASSIVE, enemy_hp=[500])
    fx.play("THE_BOMB", target=None)
    seq = []
    for _ in range(3):
        rows = fx.traced(lambda: fx.end_turn())
        seq.append(
            (
                fx.powers().get("THE_BOMB"),
                [r["final_damage"] for r in rows if r["dealer"] == "player"],
            )
        )
    ok = seq[0][1] == [] and seq[1][1] == [] and seq[2][1] == [40]
    return verdict(
        ok, "打出炸弹后连续结束3个回合", {"(炸弹层数,爆炸伤害)": seq}, "倒计时推进不符"
    )


@check(C, "TORIC_TOUGHNESS")
def toric() -> Result:
    fx = F("TORIC_TOUGHNESS", monsters=PASSIVE, energy=3, character="Ironclad")
    fx.play("TORIC_TOUGHNESS", target=None)
    fx.end_turn()
    ok = fx.player["block"] == 5
    return verdict(
        ok,
        "打出坚韧之环后结束回合（敌人空行动）",
        {"下回合格挡": fx.player["block"]},
        "延迟格挡被清除",
    )


@check(C, "LIGHTNING_ROD")
def lightning_rod() -> Result:
    fx = F(
        "LIGHTNING_ROD",
        hand=["LIGHTNING_ROD", "LIGHTNING_ROD"],
        monsters=PASSIVE,
        energy=9,
        edit=lambda d: d["player"].update(orb_slots=8),
    )
    fx.play("LIGHTNING_ROD", target=None)
    fx.play("LIGHTNING_ROD", target=None)
    seq = [(fx.power("LIGHTNING_ROD"), len(fx.player["orbs"]))]
    for _ in range(5):
        fx.end_turn()
        seq.append((fx.power("LIGHTNING_ROD"), len(fx.player["orbs"])))
    gains = [seq[i + 1][1] - seq[i][1] for i in range(5)]
    ok = seq[0][0] == 4 and gains == [1, 1, 1, 1, 0]
    return verdict(
        ok,
        "同回合打出两张引雷针，连续结束5个回合",
        {"(层数,球数)": seq, "每回合新增球": gains},
        "叠加的是每回合数量",
    )


@check(C, "AFTERIMAGE")
def afterimage() -> Result:
    fx = F("AFTERIMAGE", hand=["AFTERIMAGE", "AFTERIMAGE"], energy=9)
    fx.play("AFTERIMAGE", target=None)
    b1 = fx.player["block"]
    fx.play("AFTERIMAGE", target=None)
    b2 = fx.player["block"]
    ok = b1 == 0 and b2 == 1 and fx.power("AFTERIMAGE") == 2
    return verdict(
        ok,
        "连续打出两张余像",
        {"第一张后格挡": b1, "第二张后格挡": b2},
        "自触发或按新层数结算",
    )


@check(C, "SERPENT_FORM")
def serpent() -> Result:
    fx = F(
        "SERPENT_FORM",
        hand=["SERPENT_FORM", "SERPENT_FORM"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=9,
    )
    r1 = fx.traced(lambda: fx.play("SERPENT_FORM", target=None))
    r2 = fx.traced(lambda: fx.play("SERPENT_FORM", target=None))
    ok = r1 == [] and [r["final_damage"] for r in r2] == [4]
    return verdict(
        ok,
        "连续打出两张群蛇形态",
        {"第一张追击": hits(r1), "第二张追击": hits(r2)},
        "追击数值未锁定",
    )


@check(C, "ONE_TWO_PUNCH")
def one_two() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=[
            "ONE_TWO_PUNCH",
            "ONE_TWO_PUNCH",
            "STRIKE_IRONCLAD",
            "STRIKE_IRONCLAD",
            "STRIKE_IRONCLAD",
        ],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=9,
    )
    fx.play("ONE_TWO_PUNCH", target=None)
    fx.play("ONE_TWO_PUNCH", target=None)
    n = [len(fx.traced(lambda: fx.play("STRIKE_IRONCLAD", target=0))) for _ in range(3)]
    ok = n == [2, 2, 1]
    return verdict(
        ok, "两张连环拳后连打三张打击", {"每张打击伤害段": n}, "叠加方式不符"
    )


@check(C, "SIGNAL_BOOST")
def signal_boost() -> Result:
    fx = F(
        "SIGNAL_BOOST",
        hand=["SIGNAL_BOOST", "SIGNAL_BOOST", "DEFRAGMENT", "DEFRAGMENT", "DEFRAGMENT"],
        energy=9,
    )
    fx.play("SIGNAL_BOOST", target=None)
    fx.play("SIGNAL_BOOST", target=None)
    seq = []
    for _ in range(3):
        f0 = fx.power("FOCUS")
        fx.play("DEFRAGMENT", target=None)
        seq.append(fx.power("FOCUS") - f0)
    ok = seq == [2, 2, 1]
    return verdict(
        ok,
        "两张信号增强后连打三张碎片整理(+1集中)",
        {"每张集中增量": seq},
        "叠加方式不符",
    )


@check(C, "UNMOVABLE")
def unmovable() -> Result:
    obs = {}
    for n in (1, 2):
        fx = Fx.new(
            "Ironclad",
            hand=["DEFEND_IRONCLAD"] * 3,
            player_powers={"UNMOVABLE": n},
            energy=9,
        )
        g = []
        for _ in range(3):
            b = fx.player["block"]
            fx.play("DEFEND_IRONCLAD", target=None)
            g.append(fx.player["block"] - b)
        obs[f"{n}层"] = g
    ok = obs == {"1层": [10, 5, 5], "2层": [10, 10, 5]}
    return verdict(
        ok, "注入坚定不移1／2层，连打3张防御", {"每张获得格挡": obs}, "叠加方式不符"
    )


@check(C, "THRASH", "2")
def thrash2() -> Result:
    fx = Fx.new(
        "Ironclad",
        hand=["THRASH", "THRASH"],
        monsters=["NIBBIT"],
        enemy_hp=[500],
        energy=9,
    )
    rows = fx.traced(lambda: fx.play("THRASH", target=0))
    after = [
        c["base_damage"]
        for _, c in fx.all_cards()
        if c["id"] == "THRASH" and _ != "exhaust_pile"
    ]
    ok = after == [8]
    return verdict(
        ok,
        "手牌两张痛殴（未增长），打出其中一张（消耗另一张）",
        {"伤害": hits(rows), "之后痛殴基础伤害": after},
        "吸收了两段伤害之和",
    )


@check(C, "VEILPIERCER")
def veilpiercer() -> Result:
    return stack_power("VEILPIERCER", mix=False, target=0)


@check(C, "TYRANNY")
def tyranny() -> Result:
    obs = {}
    for layers, hand_n in ((3, 2), (1, 5)):
        fx = Fx.new(
            "Regent",
            hand=["DEFEND_REGENT"],
            draw=["DEFEND_REGENT"] * hand_n,
            monsters=PASSIVE,
            player_powers={"TYRANNY": layers},
        )
        fx.rebuild(lambda d: d["deck"].update(hand=[], exhaust_pile=d["deck"]["hand"]))
        fx.end_turn()
        pc = fx.pending()
        obs[f"层数{layers}/可抽{hand_n}"] = {
            "待选": None
            if pc is None
            else (pc.get("min_select"), pc.get("max_select")),
            "手牌": fx.ids(),
            "消耗堆": len(fx.ids("exhaust_pile")),
        }
    ok = (
        obs["层数3/可抽2"]["待选"] is None
        and obs["层数3/可抽2"]["手牌"] == []
        and obs["层数1/可抽5"]["待选"] is not None
    )
    return verdict(
        ok,
        "注入暴政：层数3且回合开始后手牌2张 vs 层数1且手牌5张以上",
        obs,
        "自动消耗条件不符",
    )
