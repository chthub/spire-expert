"""真标准题 gold v1（进阶10）第四部分：残杀千足虫；用户亲自设计的挑战题（tier=challenge）与已给打法的计算题（tier=challenge_given_line）。

挑战题主问题不设固定出牌金标：判分程序 ``grade_challenge`` 把模型给出的出牌描述展开成逐张出牌，在引擎里原生复现、
逐步检查合法性与是否在第一回合击杀，再核对模型报告的状态与回放结果是否一致。参考解只用于文档解析与自检。
"""

from __future__ import annotations

from typing import Any

from datagen.knowledge.gold_v1_core import (
    ASC,
    Record,
    builder,
    enemy_turn_lines,
    hand_list,
    intent_text,
    item,
    mon_status,
    played_names,
    player_lines,
    player_status,
    seek,
    total,
)
from datagen.knowledge.gold_v1_engine import ENGINE, Game, GoldError, kinds
from datagen.knowledge.gold_v1_names import Names, card_text, relic_text

# ====================================================================== 十四、残杀千足虫

DC_DECK = (
    ["STRIKE_IRONCLAD+1"] * 3
    + ["STRIKE_IRONCLAD"] * 2
    + ["DEFEND_IRONCLAD+1"] * 2
    + ["DEFEND_IRONCLAD"] * 2
    + [
        "BASH",
        "WHIRLWIND+1",
        "WHIRLWIND",
        "POMMEL_STRIKE",
        "SHRUG_IT_OFF",
        "TWIN_STRIKE",
        "BLUDGEON",
    ]
)
DC_USER = "残杀千足虫：左／中／右三只，开局意图随机起点、相对顺序固定；关键点是“接续”复活与必须几乎同时击杀"
SEGS = (
    "DecimillipedeSegmentFront",
    "DecimillipedeSegmentMiddle",
    "DecimillipedeSegmentBack",
)


def _deci(seed: int) -> Game | None:
    """正常开局→第二幕第一个精英房（遭遇随机设定照常执行，含三只的开局招式）。"""
    from sim.env import SpireEnv

    env = SpireEnv().reset(seed, "Ironclad", ASC, neow_start=False)
    rm = env.rm
    assert rm is not None
    if rm.generated_rooms()[1]["elite"][0] != "DECIMILLIPEDE_ELITE":
        return None
    rm.debug_set_loadout(DC_DECK, ["BURNING_BLOOD", "ECTOPLASM"])
    rm.set_player(80, 80, None)
    points = rm.act_map_for(2)
    cands = sorted(
        (p for p in points if p["point_type"] == "elite"),
        key=lambda p: (p["row"], p["col"]),
    )
    d = cands[0]
    parent = next(p for p in points if (d["col"], d["row"]) in p["children"])
    rm.debug_place_on_map(2, parent["col"], parent["row"], [], 10, 25)
    rm.take_action({"action": "move", "col": d["col"]})
    if (
        rm.combat_state() is None
        or rm.combat_state().encounter_id != "DECIMILLIPEDE_ELITE"
    ):
        return None
    return Game.from_run(
        rm,
        {
            "run_seed": seed,
            "character": "Ironclad",
            "asc": ASC,
            "deck": DC_DECK,
            "relics": ["BURNING_BLOOD", "ECTOPLASM"],
            "hp": 80,
            "mode": "SpireEnv(neow_start=False)→第二幕第一个精英房（原生遭遇随机）",
        },
    )


def _deci_status(n: Names, g: Game) -> str:
    out = []
    for k in SEGS:
        m = g.mon(k)
        name = n.mon_engine(k)
        if m["dead"]:
            it = intent_text(n, g, k) if m["intents"] else ""
            out.append(f"{name}（已倒下" + (f"，意图{it}" if it else "") + "）")
            continue
        out.append(f"{name}（{mon_status(n, g, k)}，意图{intent_text(n, g, k)}）")
    return "；".join(out)


def _dc_cycle(seq: int) -> Record:
    n = Names()
    g = seek(lambda s: _deci(s), "残杀千足虫开局")
    st0 = _deci_status(n, g)
    names0 = {k: n.move_engine(k, g.mon(k)["move"]) for k in SEGS}
    rows = g.end_turn()
    steps = enemy_turn_lines(n, rows, "第1个敌人回合：")
    it1 = {k: intent_text(n, g, k) for k in SEGS}
    st1 = _deci_status(n, g)
    steps.append(f"第2回合开始：{st1}")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('DECIMILLIPEDE_ELITE')}，开战时：{st0}。"
        f"第1回合你不打牌、没有格挡。第2回合开始时，三只的意图分别显示什么（写出图标与数值）？"
    )
    ans = "、".join(f"{n.mon_engine(k)}{it1[k]}" for k in SEGS) + (
        f"。三只开局分别在用「{names0[SEGS[0]]}」「{names0[SEGS[1]]}」「{names0[SEGS[2]]}」；"
        f"每只自己按「{n.move('DECIMILLIPEDE_SEGMENT', 'WRITHE')}」（攻击两段）→「{n.move('DECIMILLIPEDE_SEGMENT', 'CONSTRICT')}」（攻击＋虚弱）→"
        f"「{n.move('DECIMILLIPEDE_SEGMENT', 'BULK')}」（攻击＋2力量）循环，所以下一回合各往后走一步；"
        f"上回合用过「{n.move('DECIMILLIPEDE_SEGMENT', 'BULK')}」的那只多了2点力量，意图数值随之变大。"
    )
    return item(
        "decimillipede",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={n.mon_engine(k): it1[k] for k in SEGS},
        point="三只各自按 扭动→紧缠→胀大 循环，开局起点错开",
        user=DC_USER,
        tags=["残杀千足虫"],
        g=g,
        covers=["D3"],
        natural="✔（左／中／右与引擎前段／中段／后段的对应已由用户在游戏内确认）",
    )


def _dc_reattach(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _deci(seed)
        if g is None:
            return None
        from datagen.knowledge.gold_v1_items import drive_to_kill

        sq = drive_to_kill(g, SEGS[0], turns=5, floor=8, min_round=2)
        if sq is None or g.player()["hp"] < 30:
            return None
        g.extra["kill"] = sq
        return g

    g = seek(mk, "接续")
    left = n.mon_engine(SEGS[0])
    st, hand, pstat = _deci_status(n, g), hand_list(n, g), player_status(n, g)
    rnd = g.round()
    steps: list[str] = []
    names: list[str] = []
    for c in g.extra["kill"]:
        r = g.play(c, SEGS[0])
        names += played_names(n, r)
        steps += player_lines(n, r)
    seen: list[str] = []
    for t in range(2):
        rows = g.end_turn()
        steps += enemy_turn_lines(n, rows, f"第{rnd + t}个敌人回合：")
        m = g.mon(SEGS[0])
        seen.append("仍倒着" if m["dead"] else f"已复活，生命{m['hp']}/{m['max_hp']}")
        steps.append(f"第{rnd + t}个敌人回合结束：{left}{seen[-1]}")
        if g.over:
            raise GoldError("战斗提前结束")
        for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
            while g.playable(c):
                g.play(c)
    hp_back = g.mon(SEGS[0])["hp"]
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('DECIMILLIPEDE_ELITE')}，第{rnd}回合：{st}。你：{pstat}；手牌{hand}。"
        f"你依次用{'、'.join(names)}打{left}（最后一张打死了它），另外两只都还活着。之后两个回合你都不再攻击。"
        f"接下来两个敌人回合结束时，{left}分别是什么状态？"
    )
    ans = (
        f"第一个敌人回合结束时{seen[0]}，第二个敌人回合结束时{seen[1]}。只要还有别的段活着，倒下的那只会“接续”："
        f"下一个敌人回合躺着，再下一个敌人回合以{hp_back}点生命复活。"
    )
    return item(
        "decimillipede",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"第一个敌人回合后": seen[0], "第二个敌人回合后": seen[1]},
        point="接续：别的段活着时，倒下的那只两回合后以25点生命复活",
        user=DC_USER,
        tags=["残杀千足虫", "接续"],
        g=g,
        covers=["D1"],
    )


def _dc_sweep(seq: int) -> Record:
    n = Names()

    def mk(seed: int) -> Game | None:
        g = _deci(seed)
        if g is None:
            return None
        from datagen.knowledge.gold_v1_items import chip

        for _ in range(6):
            if g.over:
                return None
            if g.playable("WHIRLWIND+"):
                cl = g.clone()
                cl.play("WHIRLWIND+")
                if cl.over and cl.outcome() == "Victory":
                    return g if g.player()["hp"] > 20 else None
            it = [g.mon(k)["intents"][0] for k in SEGS if not g.mon(k)["dead"]]
            inc = sum(
                (i.get("effective_amount") or i.get("amount") or 0)
                * (i.get("times") or 1)
                for i in it
                if i["kind"] == "Attack"
            )
            for c in ("SHRUG_IT_OFF", "DEFEND_IRONCLAD"):
                while g.player()["block"] < inc and g.playable(c):
                    g.play(c)
            if (
                g.hand().count("WHIRLWIND")
                and not any(
                    c["id"] == "WHIRLWIND" and c.get("upgraded")
                    for c in g.w["deck"]["hand"]
                )
                and g.playable("WHIRLWIND")
            ):
                cl = g.clone()
                cl.play("WHIRLWIND")
                if not any(cl.mon(k)["dead"] for k in SEGS):
                    g.play("WHIRLWIND")
            top = max(SEGS, key=lambda k: g.mon(k)["hp"])
            chip(
                g,
                top,
                14,
                ("STRIKE_IRONCLAD", "TWIN_STRIKE", "POMMEL_STRIKE", "BLUDGEON"),
            )
            if not any(a.get("action") == "end_turn" for a in g.legal()):
                return None
            g.end_turn()
        return None

    g = seek(mk, "旋风斩同时击杀")
    st, hand, pstat = _deci_status(n, g), hand_list(n, g), player_status(n, g)
    rows = g.play("WHIRLWIND+")
    steps = player_lines(n, rows)
    res = g.outcome()
    steps.append("三只同时倒下，战斗胜利" if res == "Victory" else f"战斗状态：{res}")
    q = (
        f"进阶10，{n.char('IRONCLAD')}打{n.enc('DECIMILLIPEDE_ELITE')}，第{g.round()}回合：{st}。你：{pstat}；手牌{hand}。"
        f"你把能量全部用在{n.card('WHIRLWIND')}+上。打完后战斗结束了吗？"
    )
    ans = (
        "结束了，战斗胜利。三只在同一张牌里同时倒下，没有活着的段能让倒下的那只接续，所以直接胜利；"
        "如果只打死其中一两只，倒下的会在两回合后复活。"
    )
    return item(
        "decimillipede",
        seq,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"战斗是否结束": res == "Victory"},
        point="三只几乎同时死才胜利",
        user=DC_USER,
        tags=["残杀千足虫", "接续"],
        g=g,
        covers=["D2"],
    )


@builder
def decimillipede() -> list[Record]:
    return [_dc_cycle(1), _dc_reattach(2)]


# ====================================================================== 二十、用户亲自设计的挑战题

PZ_DECK = ["FLASH_OF_STEEL", "FINESSE", "BLOODLETTING+", "DARK_EMBRACE+", "SECOND_WIND"]
PZ_RELICS = ["BURNING_BLOOD", "ORNAMENTAL_FAN", "KUNAI", "SHURIKEN", "THE_ABACUS"]
PZ_SEED = 1001
FORMAT = (
    '作答用 JSON：{"能否击杀": "能"或"不能", "出牌": [段, ...], "击杀时": {"生命": 数, "格挡": 数, "力量": 数, "敏捷": 数}}。'
    '“出牌”按时间顺序列出若干段，每段写成 {"牌": [牌名, ...], "重复": 次数}，表示把这几张牌依次打出、整段重复这么多次；'
    '牌名用游戏里的中文名，升级过的加“+”。例如 [{"牌": ["痛击"], "重复": 1}, {"牌": ["打击", "防御"], "重复": 3}] '
    "表示先打痛击，再按“打击、防御”的顺序打3轮。不能击杀时“出牌”和“击杀时”可留空。"
)


PUZZLES: dict[str, dict[str, Any]] = {
    "p1": {
        "character": "Ironclad",
        "deck": PZ_DECK,
        "relics": PZ_RELICS,
        "hp": 80,
        "by_turn": 1,
    },
    "p1_no_shuriken": {
        "character": "Ironclad",
        "deck": PZ_DECK,
        "relics": [r for r in PZ_RELICS if r != "SHURIKEN"],
        "hp": 80,
        "by_turn": 1,
    },
    "p1_no_abacus": {
        "character": "Ironclad",
        "deck": PZ_DECK,
        "relics": [r for r in PZ_RELICS if r != "THE_ABACUS"],
        "hp": 80,
        "by_turn": 1,
    },
    "p1_test_subject": {
        "character": "Ironclad",
        "deck": PZ_DECK,
        "relics": PZ_RELICS,
        "hp": 80,
        "by_turn": 1,
        "encounter": "TEST_SUBJECT_BOSS",
        "killable": False,  # 第一形态打倒后当回合不可选中、回合结束才复活：正确结论是“不能”
    },
    "p2": {
        "character": "Silent",
        "deck": ["BACKFLIP", "BACKFLIP", "STRIKE_SILENT", "SIDESTEP+", "GRAND_FINALE"],
        "relics": ["RING_OF_THE_SNAKE", "PAELS_BLOOD", "BAG_OF_PREPARATION"],
        "hp": 70,
        "by_turn": 2,
    },
    "p2_no_pael": {
        "character": "Silent",
        "deck": ["BACKFLIP", "BACKFLIP", "STRIKE_SILENT", "SIDESTEP+", "GRAND_FINALE"],
        "relics": ["RING_OF_THE_SNAKE", "BAG_OF_PREPARATION"],
        "hp": 70,
        "by_turn": 2,
        "change": "去掉佩尔之血",
    },
    "p2_sidestep": {
        "character": "Silent",
        "deck": ["BACKFLIP", "BACKFLIP", "STRIKE_SILENT", "SIDESTEP", "GRAND_FINALE"],
        "relics": ["RING_OF_THE_SNAKE", "PAELS_BLOOD", "BAG_OF_PREPARATION"],
        "hp": 70,
        "by_turn": 2,
        "change": "侧步换成未升级",
    },
    "p2_hp12": {
        "character": "Silent",
        "deck": ["BACKFLIP", "BACKFLIP", "STRIKE_SILENT", "SIDESTEP+", "GRAND_FINALE"],
        "relics": ["RING_OF_THE_SNAKE", "PAELS_BLOOD", "BAG_OF_PREPARATION"],
        "hp": 12,
        "max_hp": 70,
        "by_turn": 3,
        "change": "生命只有12",
    },
}
END_TURN = "结束回合"


def puzzle_game(seed: int = PZ_SEED, key: str = "p1") -> Game:
    sp = PUZZLES[key]
    return Game(
        sp.get("encounter", "AEONGLASS_BOSS"),
        character=sp["character"],
        deck=sp["deck"],
        relics=sp["relics"],
        hp=sp["hp"],
        max_hp=sp.get("max_hp", sp["hp"]),
        asc=ASC,
        seed=seed,
        room="boss",
    )


def _snap(g: Game) -> dict[str, Any]:
    p = g.player()
    return {
        "生命": p["hp"],
        "格挡": p["block"],
        "力量": p["powers"].get("STRENGTH", 0),
        "敏捷": p["powers"].get("DEXTERITY", 0),
        "能量": p["energy"],
        "沙漏生命": g.mon()["hp"] if not g.over else 0,
        "手里凋萎": g.hand().count("WITHER") if not g.over else 0,
    }


def reference_line(
    seed: int = PZ_SEED,
    *,
    bloodletting: bool = True,
    clean_at: int = 7,
    wind_with_finesse: bool = False,
    key: str = "p1",
) -> tuple[Game, list[str], list[dict[str, Any]]]:
    """参考打法（用户确认的理想解）：放血+→黑暗之拥+→妙计与亮剑互抽；手里攒到 clean_at 张凋萎且手里是亮剑时打重振精神。"""
    g = puzzle_game(seed, key)
    seq: list[str] = []
    trace: list[dict[str, Any]] = []

    def play(c: str) -> None:
        b0 = g.player()["block"]
        hp0 = g.player()["hp"]
        draw_empty = len(g.pile("draw_pile")) == 0
        rows = g.play(c, 0 if c.startswith("FLASH") else None)
        seq.append(c)
        logged = sum(r["amount"] for r in kinds(rows, "block"))
        drew = len(kinds(rows, "card_drawn"))
        snap = _snap(g)
        if g.over:  # 战斗结束后燃烧之血已回血；击杀那一刻的生命取出牌前的值
            snap["生命"] = hp0
        snap["牌"] = c
        snap["格挡增量"] = snap["格挡"] - b0
        snap["牌面格挡"] = logged
        snap["洗牌"] = draw_empty and drew > 0
        snap["消耗凋萎"] = sum(
            1 for r in kinds(rows, "card_exhausted") if r.get("card") == "WITHER"
        )
        trace.append(snap)

    if bloodletting:
        play("BLOODLETTING+")
    play("DARK_EMBRACE+")
    for _ in range(400):
        if g.over:
            break
        h = g.hand()
        w = h.count("WITHER")
        ready = (
            ("FINESSE" in h)
            if wind_with_finesse
            else ("FLASH_OF_STEEL" in h and "FINESSE" not in h)
        )
        if w >= clean_at and "SECOND_WIND" in h and ready:
            play("SECOND_WIND")
            continue
        if "FINESSE" in h and g.playable("FINESSE"):
            play("FINESSE")
            continue
        if "FLASH_OF_STEEL" in h and g.playable("FLASH_OF_STEEL", 0):
            play("FLASH_OF_STEEL")
            continue
        break
    return g, seq, trace


def compress(seq: list[str], n: Names) -> list[dict[str, Any]]:
    """把逐张出牌压成“若干张依次打出×重复次数”的段（只合并相邻的完全重复）。"""
    disp = [
        c if c == END_TURN else n.card(c) + ("+" if c.endswith("+") else "")
        for c in seq
    ]
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(disp):
        best = (1, 1)
        for span in (2, 1):
            k = 1
            while disp[i + k * span : i + (k + 1) * span] == disp[
                i : i + span
            ] and i + (k + 1) * span <= len(disp):
                k += 1
            if k > 1 and k * span > best[0] * best[1]:
                best = (span, k)
        span, k = best
        out.append({"牌": disp[i : i + span], "重复": k})
        i += span * k
    return out


def _name_to_id(key: str = "p1") -> dict[str, str]:
    n = Names()
    m = {END_TURN: END_TURN}
    for c in PUZZLES[key]["deck"]:
        m[n.card(c) + ("+" if c.endswith("+") else "")] = c
    return m


def grade_challenge(answer: Any, key: str = "p1") -> dict[str, Any]:
    """判分：展开模型的出牌描述（“结束回合”作为一项），在引擎里原生复现；分层给出 结论／打法可行／状态报告 各项是否正确。

    ``killable=False`` 的题（如实验体变体）正确结论为“不能”：答“不能”即结论对，“打法可行”记 None；
    答“能”则照样回放其出牌，回放必然达不到击杀，结论记错。"""
    res: dict[str, Any] = {"结论": False, "打法可行": False, "状态": {}, "说明": []}
    if not isinstance(answer, dict):
        res["说明"].append("作答不是 JSON 对象")
        return res
    killable = PUZZLES[key].get("killable", True)
    res["结论"] = answer.get("能否击杀") == ("能" if killable else "不能")
    segs = answer.get("出牌") or []
    if not killable and answer.get("能否击杀") == "不能":
        res["打法可行"] = None  # 正确结论为“不能”时没有打法可回放
        return res
    ids = _name_to_id(key)
    by_turn = PUZZLES[key]["by_turn"]
    plays: list[str] = []
    try:
        for s in segs:
            cards = [ids[str(c)] for c in s["牌"]]
            plays += cards * int(s.get("重复", 1))
    except (KeyError, TypeError, ValueError) as e:
        res["说明"].append(f"出牌描述无法展开：{e}")
        return res
    g = puzzle_game(PZ_SEED, key)
    hp_before = g.player()["hp"]
    for i, c in enumerate(plays, 1):
        if g.over:
            res["说明"].append(f"第{i}张之前战斗已结束，多余的出牌")
            break
        if c == END_TURN:
            g.end_turn()
            continue
        tgt = 0 if c.startswith(("FLASH", "STRIKE")) else None
        if not g.playable(c, tgt):
            res["说明"].append(f"第{i}张（{c}）不合法，回放停止")
            return res
        hp_before = g.player()["hp"]
        g.play(c, tgt)
    if not (g.over and g.outcome() == "Victory" and g.round() <= by_turn):
        res["说明"].append(f"回放结束时没有在第{by_turn}回合内击杀")
        return res
    res["击杀回合"] = g.round()
    res["打法可行"] = True
    final = _snap(g)
    final["生命"] = hp_before
    rep = answer.get("击杀时") or {}
    for k in ("生命", "格挡", "力量", "敏捷"):
        res["状态"][k] = rep.get(k) == final[k]
    res["回放终态"] = {k: final[k] for k in ("生命", "格挡", "力量", "敏捷")}
    res["回放出牌数"] = len(plays)
    return res


def _pz_names(n: Names) -> tuple[str, str]:
    cards = "；".join(
        f"{n.card(c)}{'+' if c.endswith('+') else ''}（{card_text(c)}）"
        for c in PZ_DECK
    )
    relics = "；".join(f"{n.relic(r)}（{relic_text(r)}）" for r in PZ_RELICS)
    return cards, relics


def _pz_main() -> Record:
    n = Names()
    g0 = puzzle_game()
    st, intent = mon_status(n, g0), intent_text(n, g0)
    cards, relics = _pz_names(n)
    g, seq, trace = reference_line()
    if not (g.over and g.outcome() == "Victory"):
        raise GoldError("参考解没有击杀")
    final = trace[-1]
    segs = compress(seq, n)
    check = grade_challenge(
        {
            "能否击杀": "能",
            "出牌": segs,
            "击杀时": {k: final[k] for k in ("生命", "格挡", "力量", "敏捷")},
        }
    )
    if not (check["打法可行"] and all(check["状态"].values())):
        raise GoldError(f"参考解自检失败：{check}")
    steps = _pz_steps(n, seq, trace)
    q = (
        f"进阶10，{n.char('IRONCLAD')}，生命80/80，遗物：{'、'.join(n.relic(r) for r in PZ_RELICS)}。"
        f"牌组：{'、'.join(n.card(c) + ('+' if c.endswith('+') else '') for c in PZ_DECK)}。对手{n.mon('AEONGLASS')}。"
        f"这个牌组是否能在第一回合击杀{n.mon('AEONGLASS')}？如果能，给出出牌顺序和角色状态变化情况。\n"
        f"（牌面：{cards}。遗物：{relics}。开战时{n.mon('AEONGLASS')}：{st}，意图{intent}。）\n{FORMAT}"
    )
    ans = (
        f"能。参考解（用户确认的理想解，只用于解析与自检，不作为判分金标）：共打出{len(seq)}张牌，"
        f"其中{n.card('FLASH_OF_STEEL')}{seq.count('FLASH_OF_STEEL')}张、{n.card('SECOND_WIND')}{seq.count('SECOND_WIND')}次；"
        f"击杀时生命{final['生命']}、格挡{final['格挡']}、力量{final['力量']}、敏捷{final['敏捷']}。"
        f"判分：用引擎回放作答者自己的出牌，检查合法、第一回合击杀，再核对它报告的击杀时状态与回放一致。"
    )
    it = item(
        "challenge",
        1,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"能否击杀": "能", "判分方式": "引擎回放作答者的出牌（grade_challenge）"},
        point="多件遗物与卡牌、首领能力的联动：洗牌给格挡、按攻击张数计数的遗物、凋萎存在按出牌数塞牌、消耗联动",
        user="用户亲自设计的挑战题（并不期待现在就能做对，用于长期跟踪）",
        tags=["挑战题", "永世沙漏", "联动"],
        g=g,
        covers=["A1", "A2"],
    )
    it["tier"] = "challenge"
    it["author"] = "user"
    it["reference"] = {
        "出牌": segs,
        "击杀时": {k: final[k] for k in ("生命", "格挡", "力量", "敏捷")},
        "出牌数": len(seq),
    }
    return it


def _block_breakdown(trace: list[dict[str, Any]]) -> dict[str, int]:
    """格挡来源拆分：牌面格挡（妙计、重振精神，日志记录）；算盘（每次洗牌6点）；精致折扇（其余，每3张攻击4点）。"""
    card = sum(t["牌面格挡"] for t in trace)
    abacus = 6 * sum(1 for t in trace if t["洗牌"])
    other = sum(t["格挡增量"] for t in trace) - card - abacus
    return {
        "牌面格挡（妙计＋重振精神）": card,
        "算盘（每次洗牌6点）": abacus,
        "精致折扇（每3张攻击4点）": other,
    }


def _pz_steps(n: Names, seq: list[str], trace: list[dict[str, Any]]) -> list[str]:
    disp = [n.card(c) + ("+" if c.endswith("+") else "") for c in seq]
    winds = [i for i, c in enumerate(seq) if c == "SECOND_WIND"]
    marks = sorted(
        {
            1,
            2,
            *[w for w in winds],
            *[w + 1 for w in winds],
            *[w + 2 for w in winds],
            len(seq) - 1,
            len(seq),
        }
        & set(range(1, len(seq) + 1))
    )
    steps: list[str] = []
    prev = 0
    for m in marks:
        if m - prev > 1:
            seg = compress(seq[prev : m - 1], n)
            t = trace[m - 2]
            steps.append(
                f"第{prev + 1}—{m - 1}张："
                + "，".join(
                    "、".join(x["牌"]) + (f"×{x['重复']}" if x["重复"] > 1 else "")
                    for x in seg
                )
                + f"；之后生命{t['生命']}、格挡{t['格挡']}、力量{t['力量']}、敏捷{t['敏捷']}、手里凋萎{t['手里凋萎']}张、{n.mon('AEONGLASS')}生命{t['沙漏生命']}"
            )
        t = trace[m - 1]
        steps.append(
            f"第{m}张：{disp[m - 1]}；生命{t['生命']}、格挡{t['格挡']}（＋{t['格挡增量']}）、力量{t['力量']}、敏捷{t['敏捷']}、"
            f"手里凋萎{t['手里凋萎']}张、{n.mon('AEONGLASS')}生命{t['沙漏生命']}"
            + (f"；消耗了{t['消耗凋萎']}张凋萎" if t["消耗凋萎"] else "")
        )
        prev = m
    bd = _block_breakdown(trace)
    steps.append(
        "格挡来源合计："
        + "，".join(f"{k}{v}点" for k, v in bd.items())
        + f"，共{sum(bd.values())}点"
    )
    return steps


def _pz_given(seq_no: int, kind: str) -> Record:
    n = Names()
    cards, relics = _pz_names(n)
    head = (
        f"进阶10，{n.char('IRONCLAD')}，生命80/80，遗物：{'、'.join(n.relic(r) for r in PZ_RELICS)}；"
        f"牌组：{'、'.join(n.card(c) + ('+' if c.endswith('+') else '') for c in PZ_DECK)}；对手{n.mon('AEONGLASS')}，第一回合。"
        f"（牌面：{cards}。遗物：{relics}。）"
    )
    fs, fn, sw, bl, de = (
        n.card(x)
        for x in (
            "FLASH_OF_STEEL",
            "FINESSE",
            "SECOND_WIND",
            "BLOODLETTING",
            "DARK_EMBRACE",
        )
    )
    line = (
        f"打法：先打{bl}+、再打{de}+，之后{fn}与{fs}交替打出（打其中一张时会把另一张抽回手里）；"
        f"每当手里攒到7张{n.card('WITHER')}、且手里是{fs}而{fn}不在手里时，打出{sw}把凋萎消耗掉，然后继续交替。"
    )
    if kind == "block43":
        g, seq, trace = reference_line()
        first = seq.index("SECOND_WIND")
        t = trace[first - 1]
        q = (
            head
            + line
            + f"按这条打法，打出第一张{sw}之前（即第{first}张牌打完时）你有多少格挡？"
        )
        ans = f"{t['格挡']}点。"
        gold = {"格挡": t["格挡"]}
        steps = _pz_steps(n, seq[:first], trace[:first])
    elif kind == "kill_block":
        g, seq, trace = reference_line()
        final = trace[-1]
        bd = _block_breakdown(trace)
        q = (
            head
            + line
            + "按这条打法一直打到击杀，击杀时你有多少格挡？这些格挡分别来自哪几项、各多少？"
        )
        ans = (
            f"{final['格挡']}点："
            + "，".join(f"{k}{v}点" for k, v in bd.items())
            + "。"
        )
        gold = {"格挡": final["格挡"], "来源": bd}
        steps = _pz_steps(n, seq, trace)
    elif kind == "no_blood":
        g, seq, trace = reference_line(bloodletting=False)
        ok = g.over and g.outcome() == "Victory"
        q = (
            head
            + line.replace(f"先打{bl}+、再打{de}+", f"不打{bl}+，先打{de}+")
            + "这样打，能量够不够？还能在第一回合击杀吗？"
        )
        ans = ("够，" if ok else "不够，") + (
            f"能击杀，共打出{len(seq)}张牌，击杀时生命{trace[-1]['生命']}、格挡{trace[-1]['格挡']}。"
            if ok
            else "不能击杀。"
        )
        gold = {"能否击杀": ok}
        steps = _pz_steps(n, seq, trace)
    else:  # wind_with_finesse
        g, seq, trace = reference_line(wind_with_finesse=True)
        ok = g.over and g.outcome() == "Victory"
        first = seq.index("SECOND_WIND") if "SECOND_WIND" in seq else -1
        t = trace[first] if first >= 0 else trace[-1]
        q = (
            head
            + f"打法：先打{bl}+、再打{de}+，之后{fn}与{fs}交替打出；手里攒到7张{n.card('WITHER')}后，"
            + f"在{fn}正在手里的时候打出{sw}。会发生什么？还能在第一回合击杀吗？"
        )
        ans = f"{sw}会把手里所有非攻击牌消耗掉，包括{fn}；循环少了{fn}就断了，" + (
            "仍能击杀。"
            if ok
            else f"这回合打不完，不能在第一回合击杀（打出{len(seq)}张后无牌可打，{n.mon('AEONGLASS')}还剩{t['沙漏生命'] if not g.over else 0}生命）。"
        )
        gold = {"能否击杀": ok}
        steps = _pz_steps(n, seq, trace)
    it = item(
        "challenge",
        seq_no,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold=gold,
        point="已给打法的计算题：用于定位模型卡在哪一步",
        user="用户亲自设计的挑战题的子问题",
        tags=["挑战题", "已给打法"],
        g=g,
        covers=[],
    )
    it["tier"] = "challenge_given_line"
    it["author"] = "user"
    return it


def reference_line2(
    key: str = "p2", seed: int = PZ_SEED
) -> tuple[Game, list[str], list[dict[str, Any]]]:
    """第二道参考打法：华丽收场能打就打，否则有能量就打后空翻；回合末打侧步（下回合多能量）后结束回合。"""
    g = puzzle_game(seed, key)
    seq: list[str] = []
    trace: list[dict[str, Any]] = []

    def play(c: str) -> None:
        hp0 = g.player()["hp"]
        g.play(c, None)
        seq.append(c)
        snap = _snap(g)
        if g.over:
            snap["生命"] = hp0
        snap["牌"] = c
        snap["回合"] = g.round() if not g.over else trace[-1]["回合"] if trace else 1
        trace.append(snap)

    for _ in range(6):
        if g.over:
            break
        while not g.over:
            if g.playable("GRAND_FINALE"):
                play("GRAND_FINALE")
            elif g.player()["energy"] >= 1 and g.playable("BACKFLIP"):
                play("BACKFLIP")
            else:
                break
        if not g.over and g.playable("SIDESTEP"):
            play(
                "SIDESTEP+"
                if any(
                    c["id"] == "SIDESTEP" and c.get("upgraded")
                    for c in g.w["deck"]["hand"]
                )
                else "SIDESTEP"
            )
        if g.over:
            break
        seq.append(END_TURN)
        g.end_turn()
    return g, seq, trace


def _pz2(seq_no: int, key: str, author: str) -> Record:
    n = Names()
    sp = PUZZLES[key]
    g0 = puzzle_game(PZ_SEED, key)
    st, intent = mon_status(n, g0), intent_text(n, g0)
    proof = ""
    if author == "user":
        g, seq, trace = reference_line2(key)
        if not (g.over and g.outcome() == "Victory"):
            raise GoldError("参考解没有击杀")
        kill_turn = g.round()
        final = trace[-1]
    else:
        from datagen.knowledge.gold_v1_proof import win_line

        line = None
        kill_turn = 0
        nodes_before = 0
        for r_ in range(1, 5):
            line, nodes = win_line(puzzle_game(PZ_SEED, key).rm.combat_state(), r_)
            if line is not None:
                kill_turn = r_
                break
            nodes_before = nodes
        if line is None:
            raise GoldError("变体4回合内无解")
        seq = [END_TURN if c == "END" else c for c in line]
        g = puzzle_game(PZ_SEED, key)
        trace = []
        for c in seq:
            if c == END_TURN:
                g.end_turn()
                continue
            hp0 = g.player()["hp"]
            g.play(c, 0 if g.playable(c, 0) else None)
            snap = _snap(g)
            if g.over:
                snap["生命"] = hp0
            trace.append(snap)
        final = trace[-1]
        proof = (
            f"穷举证明：在同一局面上枚举全部出牌与结束回合顺序（上帝视角、以完整状态去重），"
            f"第{kill_turn - 1}回合之内击杀的打法不存在（展开{nodes_before}个局面），第{kill_turn}回合之内存在（即参考解）。"
        )
    segs = compress(seq, n)
    check = grade_challenge(
        {
            "能否击杀": "能",
            "出牌": segs,
            "击杀时": {k: final[k] for k in ("生命", "格挡", "力量", "敏捷")},
        },
        key,
    )
    if not (check["打法可行"] and all(check["状态"].values())):
        raise GoldError(f"参考解自检失败：{check}")
    deck_txt = "、".join(
        n.card(c) + ("+" if c.endswith("+") else "") for c in sp["deck"]
    )
    cards = "；".join(
        f"{n.card(c)}{'+' if c.endswith('+') else ''}（{card_text(c)}）"
        for c in dict.fromkeys(sp["deck"])
    )
    relics = "；".join(f"{n.relic(r)}（{relic_text(r)}）" for r in sp["relics"])
    fmt = FORMAT.replace(
        "不能击杀时", f"跨回合时在“牌”里写“{END_TURN}”表示结束当前回合；不能击杀时"
    )
    q = (
        f"进阶10，{n.char(sp['character'])}，"
        + (
            f"满血（{sp['hp']}/{sp['hp']}）"
            if sp.get("max_hp", sp["hp"]) == sp["hp"]
            else f"生命{sp['hp']}/{sp['max_hp']}"
        )
        + f"，遗物：{'、'.join(n.relic(r) for r in sp['relics'])}。"
        f"牌组共{len(sp['deck'])}张：{deck_txt}。对手{n.mon('AEONGLASS')}。"
        + f"是否能击杀{n.mon('AEONGLASS')}？如果能，给出最快击杀的出牌方案。\n"
        + f"（牌面：{cards}。遗物：{relics}。开战时{n.mon('AEONGLASS')}：{st}，意图{intent}。）\n{fmt}"
    )
    plays = [c for c in seq if c != END_TURN]
    head_ans = f"能，最快第{kill_turn}回合击杀。" + proof
    ans = (
        head_ans + f"参考解（只用于解析与自检，不作判分金标）：共打出{len(plays)}张牌，"
        f"击杀时生命{final['生命']}、格挡{final['格挡']}。判分：引擎回放作答者的出牌，检查合法、在第{kill_turn}回合内击杀，再核对报告的状态。"
    )
    steps = []
    turn = 1
    cur: list[str] = []
    for c in seq:
        if c == END_TURN:
            steps.append(f"第{turn}回合：" + "、".join(cur) + "；结束回合")
            turn += 1
            cur = []
        else:
            cur.append(n.card(c) + ("+" if c.endswith("+") else ""))
    steps.append(
        f"第{turn}回合："
        + "、".join(cur)
        + f"；击杀时生命{final['生命']}、格挡{final['格挡']}"
    )
    it = item(
        "challenge",
        seq_no,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={
            "能否击杀": "能",
            "最快回合": kill_turn,
            "判分方式": "引擎回放作答者的出牌（grade_challenge）",
        },
        point="遗物、卡牌与凋萎存在的联动；“最快”由回放验证能否在该回合内击杀",
        user="用户亲自设计的挑战题"
        if author == "user"
        else f"由用户原题改编的变体（{sp.get('change', '')}）",
        tags=["挑战题", "永世沙漏", "联动"],
        g=g,
        covers=[],
    )
    it["tier"] = "challenge"
    it["author"] = author
    it["puzzle"] = key
    it["reference"] = {
        "出牌": segs,
        "击杀回合": kill_turn,
        "击杀时": {k: final[k] for k in ("生命", "格挡", "力量", "敏捷")},
    }
    return it


@builder
def challenge() -> list[Record]:
    return [
        _pz_main(),
        _pz2(2, "p2", "user"),
        _pz_given(3, "block43"),
        _pz_given(4, "wind_with_finesse"),
        _pz_given(5, "no_blood"),
        _pz_given(6, "kill_block"),
        _pz_variant_p1(7),
        _pz2(8, "p2_no_pael", "user_variant"),
        _pz_variant_p1(9, "p1_no_abacus"),
        _pz_test_subject(10),
        _pz2(11, "p2_sidestep", "user_variant"),
        _pz2(12, "p2_hp12", "user_variant"),
    ]


def _pz_test_subject(seq_no: int) -> Record:
    """原题换首领为实验体：打死第一形态后它当回合不可选中、回合结束才复活，第一回合不可能取胜。"""
    n = Names()
    key = "p1_test_subject"
    sp = PUZZLES[key]
    g0 = puzzle_game(PZ_SEED, key)
    ts = n.enc("TEST_SUBJECT_BOSS")
    st, intent = mon_status(n, g0), intent_text(n, g0)
    g, _seq, trace = reference_line(key=key)
    if g.over:
        raise GoldError("实验体变体竟然第一回合结束了战斗")
    kill_at = next((i for i, t in enumerate(trace, 1) if t["沙漏生命"] <= 0), None)
    if kill_at is None:
        raise GoldError("参考打法没有打死第一形态")
    targeted = [
        a
        for a in g.legal()
        if a.get("action") == "play_card" and a.get("target_index") is not None
    ]
    if targeted:
        raise GoldError("第一形态死后仍有指定它的出牌")
    g.end_turn()
    m = g.mon()
    cards, relics = _pz_names(n)
    q = (
        f"进阶10，{n.char('IRONCLAD')}，生命80/80，遗物：{'、'.join(n.relic(r) for r in sp['relics'])}。"
        f"牌组：{'、'.join(n.card(c) + ('+' if c.endswith('+') else '') for c in sp['deck'])}。对手{ts}。"
        f"这个牌组是否能在第一回合击杀{ts}？如果能，给出出牌顺序和角色状态变化情况。\n"
        f"（牌面：{cards}。遗物：{relics}。开战时{ts}：{st}，意图{intent}。）\n{FORMAT}"
    )
    ans = (
        f"不能。同样的循环在第{kill_at}张牌时就能把第一形态（111点生命）打到0，但{ts}被打倒后进入复活流程："
        f"这个回合它不能被选为目标（亮剑要指定敌人，打不出，循环随之断掉），回合结束时它才复活成第二形态（{m['hp']}/{m['max_hp']}），"
        f"要打倒三次才算胜利，所以第一回合不可能结束战斗。"
    )
    steps = [
        f"按原题的打法：第{kill_at}张牌把第一形态打到0",
        "此时合法操作里没有任何指定它的出牌（亮剑打不出）",
        f"回合结束：{ts}复活为第二形态，生命{m['hp']}/{m['max_hp']}",
    ]
    it = item(
        "challenge",
        seq_no,
        n,
        q=q,
        answer=ans,
        steps=steps,
        gold={"能否击杀": "不能"},
        point="同一套无限循环换到实验体：打死一个形态后当回合不可选中、回合结束才复活，第一回合无法取胜（由机制决定，无需搜索）",
        user="由用户原题改编的变体（换首领）",
        tags=["挑战题", "实验体", "联动"],
        g=g,
        covers=[],
    )
    it["tier"] = "challenge"
    it["author"] = "user_variant"
    it["puzzle"] = key
    it["reference"] = {"能否击杀": "不能", "第一形态被打到0的出牌序号": kill_at}
    return it


P1_VARIANTS = {
    "p1_no_shuriken": (
        "去掉一件遗物后循环仍成立，但力量不再增长，需要的出牌数大幅增加",
        "由用户原题改编的变体（去掉手里剑）",
    ),
    "p1_no_abacus": (
        "算盘只给格挡、不影响抽牌循环与伤害：去掉它照样第一回合击杀（干扰项：以为洗牌给格挡是循环的一部分）",
        "由用户原题改编的变体（去掉算盘）",
    ),
}


def _pz_variant_p1(seq_no: int, key: str = "p1_no_shuriken") -> Record:
    """原题去掉一件遗物：循环仍成立，仍能第一回合击杀。"""
    n = Names()
    sp = PUZZLES[key]
    g0 = puzzle_game(PZ_SEED, key)
    st, intent = mon_status(n, g0), intent_text(n, g0)
    g, seq, trace = reference_line(key=key)
    if not (g.over and g.outcome() == "Victory"):
        raise GoldError("变体参考解没有击杀")
    final = trace[-1]
    segs = compress(seq, n)
    check = grade_challenge(
        {
            "能否击杀": "能",
            "出牌": segs,
            "击杀时": {k: final[k] for k in ("生命", "格挡", "力量", "敏捷")},
        },
        key,
    )
    if not (check["打法可行"] and all(check["状态"].values())):
        raise GoldError(f"变体参考解自检失败：{check}")
    cards, _ = _pz_names(n)
    relics = "；".join(f"{n.relic(r)}（{relic_text(r)}）" for r in sp["relics"])
    q = (
        f"进阶10，{n.char('IRONCLAD')}，生命80/80，遗物：{'、'.join(n.relic(r) for r in sp['relics'])}。"
        f"牌组：{'、'.join(n.card(c) + ('+' if c.endswith('+') else '') for c in sp['deck'])}。对手{n.mon('AEONGLASS')}。"
        f"这个牌组是否能在第一回合击杀{n.mon('AEONGLASS')}？如果能，给出出牌顺序和角色状态变化情况。\n"
        f"（牌面：{cards}。遗物：{relics}。开战时{n.mon('AEONGLASS')}：{st}，意图{intent}。）\n{FORMAT}"
    )
    ans = (
        f"能。参考解：共打出{len(seq)}张牌（{n.card('FLASH_OF_STEEL')}{seq.count('FLASH_OF_STEEL')}张），"
        f"击杀时生命{final['生命']}、格挡{final['格挡']}、力量{final['力量']}、敏捷{final['敏捷']}。"
        f"判分同原题：引擎回放作答者的出牌。"
    )
    it = item(
        "challenge",
        seq_no,
        n,
        q=q,
        answer=ans,
        steps=_pz_steps(n, seq, trace),
        gold={"能否击杀": "能", "判分方式": "引擎回放作答者的出牌（grade_challenge）"},
        point=P1_VARIANTS[key][0],
        user=P1_VARIANTS[key][1],
        tags=["挑战题", "永世沙漏", "联动"],
        g=g,
        covers=[],
    )
    it["tier"] = "challenge"
    it["author"] = "user_variant"
    it["puzzle"] = key
    it["reference"] = {
        "出牌": segs,
        "击杀时": {k: final[k] for k in ("生命", "格挡", "力量", "敏捷")},
    }
    return it


_ = (ENGINE, total, hand_list)
