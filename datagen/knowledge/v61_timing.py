"""结算时机补测（merged_v6_1）：merged_v6 判定不了或没测的五项，用“前后状态差”实测。

- 骇人头盔：带异蛇之眼（混乱把耗能随机化），全身撞击当前耗能≥2时打出；伤害＝结算时的格挡，
  头盔若在“打出时”给格挡，伤害比“打出后”多4点。对照：全身撞击耗能为1时不触发。
- 封印王座：储君带天赋君权（开局3颗辉星）正常打出王座；之后每打出一张牌给1颗辉星（日志里王座的触发行在牌自身效果之前）。
  需要N颗辉星的牌在只有N−1颗时打不出（费用在打出前判定，王座帮不上）；刚好N颗时打出，结算后辉星＝N−N＋1。
- 音乐盒：手牌已满（符文金字塔攒到10张）时打出本回合第一张攻击牌剑柄打击：复制品若在打出时加入，会先占满手牌、
  抽牌落空；实测是剑柄打击先抽到牌、复制品再加入（手牌已满进弃牌堆），即打出后生效。
- 钢笔尖：计数到第10张攻击牌时，这张牌本身就造成双倍伤害——在这张牌结算伤害之前生效。
- 刺破帷幕：效果是“你打出的下一张虚无牌耗能变为0”，属于牌自身效果改费用，不是“打出时／打出后”的触发，不适用这个问题，不出题。
"""

from __future__ import annotations

from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.gold_v1_engine import GoldError
from datagen.knowledge.v61_engine import (
    Battle,
    Battle_cid,
    Narr,
    card_text,
    cur_cost,
    face,
    relic_face,
)

Record = dict[str, Any]
CTRL = "OWL_MAGISTRATE_NORMAL"


def _lines(n: Narr, rows: list[Record]) -> list[str]:
    return [x for x in (n.line(r) for r in rows) if x]


def _play_cost(b: Battle, card: str, cost: int, target: int | None = None) -> list[Record]:
    hand = b.w["deck"]["hand"]
    idx = [i for i, x in enumerate(hand) if Battle_cid(x["id"]) == card and cur_cost(x) == cost]
    acts = [a for a in b.legal() if a.get("action") == "play_card" and a.get("hand_idx") in idx and (target is None or a.get("target_index") == target)]
    if not acts:
        raise GoldError(f"没有耗能{cost}的{card}")
    return b.take(acts[0], card)


# ---------------------------------------------------------------- 骇人头盔 × 全身撞击（异蛇之眼）


def helmet_case(bs_cost: int, defends: int, helmet: bool = True, base: int = 6101) -> Record:
    for s in range(base, base + 2000):
        b = Battle(CTRL, asc=10, character="Ironclad", deck=["BODY_SLAM"] + ["DEFEND_IRONCLAD"] * 6, seed=s, relics=["SNECKO_EYE"] + (["INTIMIDATING_HELMET"] if helmet else []))
        hand = b.w["deck"]["hand"]
        bs = [cur_cost(x) for x in hand if Battle_cid(x["id"]) == "BODY_SLAM"]
        zero = [x for x in hand if Battle_cid(x["id"]) == "DEFEND_IRONCLAD" and cur_cost(x) == 0]
        if bs and bs[0] == bs_cost and len(zero) >= defends:
            break
    else:
        raise GoldError("找不到局面")
    n = Narr()
    from datagen.knowledge.v61_engine import hand_text

    hand_desc = hand_text(n, b)
    steps: list[str] = []
    for _ in range(defends):
        steps += _lines(n, _play_cost(b, "DEFEND_IRONCLAD", 0))
        steps.append(f"（此时你的格挡{b.player()['block']}）")
    blk = b.player()["block"]
    h0 = b.mons()[0]["hp"]
    rows = _play_cost(b, "BODY_SLAM", bs_cost, 0)
    steps += _lines(n, rows)
    steps.append(f"（此时你的格挡{b.player()['block']}）")
    return {"seed": s, "hand": hand_desc, "block_before": blk, "damage": h0 - b.mons()[0]["hp"], "block_after": b.player()["block"], "steps": steps, "helmet": helmet, "bs_cost": bs_cost, "defends": defends}


# ---------------------------------------------------------------- 封印王座 × 花费辉星的牌


def throne_case(card: str, strikes: int) -> Record:
    deck = ["THE_SEALED_THRONE", card, "STRIKE_REGENT", "STRIKE_REGENT", "DEFEND_REGENT"]
    for s in range(6101, 6600):
        b = Battle(CTRL, asc=10, character="Regent", deck=deck, seed=s, relics=["DIVINE_RIGHT", "SOZU", "ECTOPLASM"])
        if sorted(b.hand()) == sorted(deck):
            break
    else:
        raise GoldError("找不到局面")
    n = Narr()
    stars0 = int(b.w["player"].get("stars") or 0)
    b.play("THE_SEALED_THRONE")
    for _ in range(strikes):
        b.play("STRIKE_REGENT", 0)
    stars = int(b.w["player"].get("stars") or 0)
    playable = b.playable(card, 0) or b.playable(card)
    steps: list[str] = []
    after = None
    if playable:
        rows = b.play(card, 0) if b.playable(card, 0) else b.play(card)
        steps = _lines(n, rows)
        after = int(b.w["player"].get("stars") or 0)
        steps.append(f"（此时你有{after}颗辉星）")
    return {"card": card, "stars_start": stars0, "stars": stars, "playable": playable, "after": after, "steps": steps, "seed": s, "strikes": strikes}


# ---------------------------------------------------------------- 音乐盒（满手）


def music_case(box: bool) -> Record:
    rel = ["RUNIC_PYRAMID"] + (["MUSIC_BOX"] if box else [])
    for s in range(6101, 6800):
        b = Battle(CTRL, asc=10, character="Ironclad", deck=["POMMEL_STRIKE"] + ["DEFEND_IRONCLAD"] * 14, seed=s, relics=rel, hp=200)
        b.end_turn()
        if "POMMEL_STRIKE" in b.hand() and len(b.hand()) == 10 and len(b.pile("draw_pile")) > 0:
            break
    else:
        raise GoldError("找不到局面")
    n = Narr()
    h0 = len(b.hand())
    rows = b.play("POMMEL_STRIKE", 0)
    steps = _lines(n, rows)
    copies_hand = b.hand().count("POMMEL_STRIKE")
    copies_disc = b.pile("discard_pile").count("POMMEL_STRIKE")
    return {"box": box, "hand_before": h0, "hand_after": len(b.hand()), "drew": sum(1 for r in rows if r["kind"] == "card_drawn"), "copy_in_hand": copies_hand, "in_discard": copies_disc, "steps": steps, "seed": s}


# ---------------------------------------------------------------- 钢笔尖


def pen_case(card: str) -> Record:
    b = Battle(CTRL, asc=10, character="Ironclad", deck=["STRIKE_IRONCLAD"] * 4 + [card], seed=6101, relics=["PEN_NIB", "SOZU", "ECTOPLASM"], hp=200)
    k = 0
    for _ in range(4):
        for _j in range(5):
            if k >= 9:
                break
            if b.playable("STRIKE_IRONCLAD", 0):
                b.play("STRIKE_IRONCLAD", 0)
                k += 1
        if k >= 9:
            break
        b.end_turn()
    if card not in b.hand():
        for _ in range(3):
            b.end_turn()
            if card in b.hand():
                break
    counter = next((r.get("counter") for r in b.w["player"]["relics"] if r.get("id") == "PEN_NIB"), None)
    n = Narr()
    h0 = b.mons()[0]["hp"]
    rows = b.play(card, 0)
    return {"card": card, "counter_before": counter, "damage": h0 - b.mons()[0]["hp"], "steps": _lines(n, rows)}


def measure_all() -> Record:
    out: Record = {"helmet": [], "throne": [], "music": [], "pen": []}
    for cost, d, split in ((2, 1, "train"), (3, 2, "exam"), (1, 1, "train")):
        for h in (True, False):
            r = helmet_case(cost, d, h)
            r["split"] = split
            out["helmet"].append(r)
    for card, strikes, split in (("FALLING_STAR", 1, "train"), ("FALLING_STAR", 2, "exam"), ("CLOAK_OF_STARS", 0, "exam"), ("CLOAK_OF_STARS", 1, "train")):
        r = throne_case(card, strikes)
        r["split"] = split
        out["throne"].append(r)
    for box in (True, False):
        out["music"].append(music_case(box))
    for card, split in (("STRIKE_IRONCLAD", "train"), ("TWIN_STRIKE", "exam")):
        r = pen_case(card)
        r["split"] = split
        out["pen"].append(r)
    return out


# ---------------------------------------------------------------- 出题

FLOW = "打出一张牌依次是：1. 牌先离手（费用在这之前就要付得起）；2. “打出时”的效果触发；3. 这张牌自身的效果结算；4. “打出后”的效果触发；5. 这张牌进入结果牌堆。"
BEFORE_TXT = "打出时就生效（牌已离手、自身效果还没结算）"
AFTER_TXT = "这张牌全部结算完之后才生效"
TIMING_CHOICES = (BEFORE_TXT, AFTER_TXT, "回合结束时才生效", "下个回合开始时才生效")


def _st(xs: list[str]) -> str:
    return "；".join(f"{i}. {x}" for i, x in enumerate(xs, 1))


def timing_rows(m: Record) -> tuple[list[Record], list[Record], Record]:
    from datagen.knowledge.merged_v5 import (
        choices_for,
        exam_record,
        natural_row,
        protocol_row,
    )

    n = Narr()
    rows: list[Record] = []
    items: list[Record] = []
    base = {"source_class": "mechanism", "category": "rules", "question_type": "play_timing", "source": "engine_execution", "origin": "merged_v6_1/play_timing"}
    rep: Record = {"verified": {}, "not_applicable": {"VEILPIERCER": "刺破帷幕的效果是让下一张虚无牌耗能变为0，属于牌自身效果改费用，不是打出时／打出后的触发，不适用"}}

    # 实测结论
    hel = {(r["bs_cost"], r["helmet"]): r for r in m["helmet"]}
    h2, h2n = hel[(2, True)], hel[(2, False)]
    helmet_before = h2["damage"] == h2n["damage"] + 4
    th = {(r["card"], r["strikes"]): r for r in m["throne"]}
    throne_ok = (not th[("FALLING_STAR", 1)]["playable"]) and (not th[("CLOAK_OF_STARS", 0)]["playable"]) and th[("CLOAK_OF_STARS", 1)]["after"] == 1
    mb, mbn = m["music"]
    music_after = mb["drew"] == mbn["drew"] and mb["copy_in_hand"] == 0 and mb["in_discard"] == mbn["in_discard"] + 1
    pen = {r["card"]: r for r in m["pen"]}
    pen_before = pen["STRIKE_IRONCLAD"]["damage"] == 12
    facts = {
        "INTIMIDATING_HELMET": ("relic", "before" if helmet_before else None, f"带异蛇之眼让全身撞击耗能变成2后打出：有骇人头盔时造成{h2['damage']}点、没有时{h2n['damage']}点，正好多出头盔的4点格挡，说明格挡在全身撞击结算伤害之前就到手了"),
        "THE_SEALED_THRONE": ("power", "before" if throne_ok else None, "打出打击时，日志里「封印王座」的触发行在打击造成伤害之前；花费辉星的牌先付费、再拿回1颗"),
        "MUSIC_BOX": ("relic", "after" if music_after else None, f"手牌已满时打出本回合第一张攻击牌剑柄打击：先照常抽到{mb['drew']}张牌，复制品随后加入、手牌已满进了弃牌堆——复制品是在这张牌结算完之后才加入的"),
        "PEN_NIB": ("relic", "before" if pen_before else None, f"计数到第10张攻击牌时，这张打击本身就造成{pen['STRIKE_IRONCLAD']['damage']}点（双倍）"),
    }
    for key, (kind, timing, why) in facts.items():
        if timing is None:
            rep.setdefault("unverified", {})[key] = why
            continue
        rep["verified"][key] = timing
        name = str(T.official_name(key, "relic")) if kind == "relic" else T.power_name(key)
        what = "遗物" if kind == "relic" else "能力"
        gold = BEFORE_TXT if timing == "before" else AFTER_TXT
        fact = f"play_timing/{key}"
        mm = base | {"entity_id": key, "fact_key": fact, "timing": timing}
        rows.append(natural_row(f"merged_v6_1/play_timing/{key}/natural", f"{what}「{name}」的效果，是在你打出牌时就生效，还是在那张牌结算完之后才生效？", f"规则：{FLOW}\n应用：引擎实测：{why}。\n结论：「{name}」{gold}。", mm | {"answer_value": timing}))
        ch, letter = choices_for(gold, [x for x in TIMING_CHOICES if x != gold], fact)
        rows.append(protocol_row(f"merged_v6_1/play_timing/{key}/choice", f"「{name}」（{what}）的效果在什么时候生效？", letter, "choice", mm, choices=ch))
        rows.append(protocol_row(f"merged_v6_1/play_timing/{key}/yes_no", f"判断：打出一张触发「{name}」的牌时，「{name}」的效果在这张牌自身效果结算之前就生效。成立吗？", timing == "before", "yes_no", mm))
        ech, eletter = choices_for(gold, [x for x in TIMING_CHOICES if x != gold], "x" + fact)
        em = {k: v for k, v in mm.items() if k not in ("category", "entity_id", "question_type")} | {"exam_skill": "play_timing", "situation_in_train_by_design": True}
        items.append(exam_record(f"merged_v6_1/exam/play_timing/{key}", f"你有{what}「{name}」，打出一张会触发它的牌。「{name}」的效果在什么时候生效？", eletter, "choice", em, choices=ech, category="rules", entity=key, qtype="play_timing"))

    # 骇人头盔 × 全身撞击（题面写每张牌当前显示的耗能）
    helm = relic_face(n, "INTIMIDATING_HELMET")
    eye = relic_face(n, "SNECKO_EYE")
    bsf = face(n, "BODY_SLAM")
    for (cost, has), r in hel.items():
        if not has:
            continue
        other = hel[(cost, False)]
        key = f"helmet/{cost}/{r['defends']}"
        q = (
            f"进阶10，你是{n.char('IRONCLAD')}，带着{eye}和{helm}，身上有「{n.power('CONFUSED')}」。第1回合，你有3点能量，手牌：{r['hand']}。"
            f"你先打出{r['defends']}张当前耗能0的{n.card('DEFEND_IRONCLAD')}（获得5点格挡），再打出当前耗能{cost}的{bsf}。这张{n.card('BODY_SLAM')}造成多少伤害？"
        )
        trig = cost >= 2
        concl = (
            f"全身撞击当前耗能{cost}≥2，骇人头盔在打出时先给4点格挡，再按{r['block_before']}＋4＝{r['damage']}点格挡造成伤害"
            if trig
            else f"全身撞击当前耗能{cost}，不到2，骇人头盔不触发，按{r['block_before']}点格挡造成伤害"
        )
        mm = base | {"origin": "merged_v6_1/play_timing_pair", "entity_id": "INTIMIDATING_HELMET", "card_ids": ["INTIMIDATING_HELMET", "SNECKO_EYE", "BODY_SLAM", "DEFEND_IRONCLAD"], "fact_key": f"play_timing_pair/{key}", "timing": "before", "seed": r["seed"]}
        ans = f"规则：{FLOW}\n应用：{_st(r['steps'])}。\n结论：{concl}；没有头盔时是{other['damage']}点。"
        if r["split"] == "train":
            rows.append(natural_row(f"merged_v6_1/play_timing_pair/{key}/natural", q, ans, mm | {"answer_value": r["damage"]}))
            rows.append(protocol_row(f"merged_v6_1/play_timing_pair/{key}/number", q, r["damage"], "number", mm))
        else:
            em = {k: v for k, v in mm.items() if k not in ("category", "entity_id", "question_type")} | {"exam_skill": "play_timing", "steps_reference": r["steps"]}
            items.append(exam_record(f"merged_v6_1/exam/play_timing_pair/{key}", q, r["damage"], "calc", em, category="rules", entity="INTIMIDATING_HELMET", qtype="play_timing", character="ironclad"))

    # 封印王座 × 花费辉星的牌：N−1 颗打不出；刚好 N 颗时结算后的辉星
    dr = relic_face(n, "DIVINE_RIGHT")
    thr = face(n, "THE_SEALED_THRONE")
    for (card, strikes), r in th.items():
        need = 2 if card == "FALLING_STAR" else 1
        key = f"throne/{card}/{strikes}"
        cf = f"{n.card(card)}（需要{need}颗辉星；{card_text(card)}）"
        pre = (
            f"进阶10，你是{n.char('REGENT')}，带着{dr}。第1回合你先打出{thr}"
            + (f"，再打出{strikes}张{n.card('STRIKE_REGENT')}" if strikes else "")
            + f"，现在你有{r['stars']}颗辉星，还有足够的能量，手里有{cf}。"
        )
        mm = base | {"origin": "merged_v6_1/play_timing_pair", "entity_id": "THE_SEALED_THRONE", "card_ids": ["THE_SEALED_THRONE", "DIVINE_RIGHT", card], "fact_key": f"play_timing_pair/{key}", "timing": "before", "seed": r["seed"]}
        if r["playable"]:
            q = pre + f"打出{n.card(card)}后，你还有几颗辉星？"
            gold: Any = r["after"]
            ans = f"规则：{FLOW}费用（辉星）在打出前支付，封印王座的1颗辉星在打出时才给。\n应用：{_st(r['steps'])}。\n结论：先花掉{need}颗（{r['stars']}→{r['stars'] - need}），王座再给1颗，最后{r['after']}颗。"
            form = "number"
        else:
            q = pre + f"现在能打出{n.card(card)}吗？"
            gold = False
            ans = f"规则：{FLOW}能不能打出在打出之前就判定：辉星要先够付费。\n应用：现在只有{r['stars']}颗辉星，{n.card(card)}要{need}颗；封印王座的那1颗要等牌打出时才给，赶不上费用判定。引擎里这张牌不在可打出的动作里。\n结论：不能打出。"
            form = "yes_no"
        if r["split"] == "train":
            rows.append(natural_row(f"merged_v6_1/play_timing_pair/{key}/natural", q, ans, mm | {"answer_value": gold}))
            rows.append(protocol_row(f"merged_v6_1/play_timing_pair/{key}/{form}", q, gold, form, mm))
        else:
            em = {k: v for k, v in mm.items() if k not in ("category", "entity_id", "question_type")} | {"exam_skill": "play_timing", **({"steps_reference": r["steps"]} if r["steps"] else {})}
            items.append(exam_record(f"merged_v6_1/exam/play_timing_pair/{key}", q, gold, form, em, category="rules", entity="THE_SEALED_THRONE", qtype="play_timing", character="regent"))

    # 音乐盒：满手（训练）；钢笔尖：第10张攻击（训练打击、题库双重打击）
    mb_q = (
        f"进阶10，你是{n.char('IRONCLAD')}，带着{relic_face(n, 'RUNIC_PYRAMID')}和{relic_face(n, 'MUSIC_BOX')}。现在是第2回合，你还没打出过牌，手里正好10张牌（手牌上限10张），抽牌堆还有牌。"
        f"你打出{face(n, 'POMMEL_STRIKE')}。结算完后，音乐盒给的那张复制品在哪里？手里有几张牌？"
    )
    gold_mb = {"复制品位置": "弃牌堆" if mb["in_discard"] > mbn["in_discard"] else "手牌", "最后手牌张数": mb["hand_after"]}
    mm = base | {"origin": "merged_v6_1/play_timing_pair", "entity_id": "MUSIC_BOX", "card_ids": ["MUSIC_BOX", "RUNIC_PYRAMID", "POMMEL_STRIKE"], "fact_key": "play_timing_pair/music_box", "timing": "after", "seed": mb["seed"]}
    rows.append(natural_row("merged_v6_1/play_timing_pair/music_box/natural", mb_q, f"规则：{FLOW}\n应用：{_st(mb['steps'])}。\n结论：剑柄打击先抽到牌把手牌补回10张，音乐盒的虚无复制品在这张牌结算完之后才加入，手牌已满，进了弃牌堆；最后手里{mb['hand_after']}张。", mm | {"answer_value": gold_mb}))
    rows.append(protocol_row("merged_v6_1/play_timing_pair/music_box/json", mb_q, gold_mb, "json_object", mm))
    for card, r in pen.items():
        q = (
            f"进阶10，你是{n.char('IRONCLAD')}，带着{relic_face(n, 'PEN_NIB')}，钢笔尖的计数显示{r['counter_before']}（本场已打出{r['counter_before']}张攻击牌）。"
            f"你对一个没有格挡的敌人打出{face(n, card)}，没有其他加成。敌人失去多少生命？"
        )
        mm = base | {"origin": "merged_v6_1/play_timing_pair", "entity_id": "PEN_NIB", "card_ids": ["PEN_NIB", card], "fact_key": f"play_timing_pair/pen/{card}", "timing": "before"}
        ans = f"规则：{FLOW}钢笔尖在第10张攻击牌打出时就起效，翻倍的是这张牌自己的伤害。\n应用：{_st(r['steps'])}。\n结论：{r['damage']}点。"
        if r["split"] == "train":
            rows.append(natural_row(f"merged_v6_1/play_timing_pair/pen/{card}/natural", q, ans, mm | {"answer_value": r["damage"]}))
            rows.append(protocol_row(f"merged_v6_1/play_timing_pair/pen/{card}/number", q, r["damage"], "number", mm))
        else:
            em = {k: v for k, v in mm.items() if k not in ("category", "entity_id", "question_type")} | {"exam_skill": "play_timing", "steps_reference": r["steps"]}
            items.append(exam_record(f"merged_v6_1/exam/play_timing_pair/pen/{card}", q, r["damage"], "calc", em, category="rules", entity="PEN_NIB", qtype="play_timing", character="ironclad"))
    rep["train_rows"] = len(rows)
    rep["exam_items"] = len(items)
    rep["evidence"] = {
        "helmet": {f"{k[0]}/{k[1]}": v["damage"] for k, v in hel.items()},
        "throne": {f"{k[0]}/{k[1]}": {"stars": v["stars"], "playable": v["playable"], "after": v["after"]} for k, v in th.items()},
        "music_box": {"with": {k: mb[k] for k in ("drew", "hand_after", "in_discard")}, "without": {k: mbn[k] for k in ("drew", "hand_after", "in_discard")}},
        "pen_nib": {k: {"counter": v["counter_before"], "damage": v["damage"]} for k, v in pen.items()},
    }
    return rows, items, rep
