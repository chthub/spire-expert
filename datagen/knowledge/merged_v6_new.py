"""merged_v6 新增条目：意图别名、通用同义说法、残杀千足虫／实验体的称呼、无标题招式的命名规则、
遭遇生成时的随机设定、实验体生命、敌人“完整效果”拆成小题、结算时机。

名称一律按 id 从术语表取（terminology）；数值取自修正后的数据库或引擎实测。
"""

from __future__ import annotations

from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.merged_v5 import (
    choices_for,
    exam_record,
    natural_row,
    protocol_row,
)

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]


def _meta(origin: str, qtype: str, category: str, entity: str, fact: str, **kw: Any) -> Record:
    return {
        "source_class": kw.pop("source_class", "mechanism"),
        "origin": f"merged_v6/{origin}",
        "category": category,
        "entity_id": entity,
        "question_type": qtype,
        "fact_key": fact,
        **kw,
    }


def _emeta(m: Record, skill: str) -> Record:
    out = {k: v for k, v in m.items() if k not in ("category", "entity_id", "question_type")}
    out["exam_skill"] = skill
    return out


# ---------------------------------------------------------------- 意图别名（规则 3）

STRATEGIC = ("DEBUFF", "DEBUFF_STRONG", "STATUS")


def intent_rows() -> tuple[list[Record], list[Record]]:
    rows: list[Record] = []
    items: list[Record] = []
    kinds = list(T.SIM_INTENT_TO_GAME)
    for i, k in enumerate(kinds):
        g = T.SIM_INTENT_TO_GAME[k]
        game, label, desc = T.intent_title(g), T.project_intent_label(k), T.intent_description(g)
        eng = T.intent_title(g, "eng")
        fact = f"intent_alias/{k}"
        m = _meta("intent_alias", "intent_alias", "rules", f"INTENT_{g}", fact)
        same = game == label
        rule = f"游戏里悬停敌人意图显示标题「{game}」（英文 {eng}），说明是“{desc}”"
        app = (
            f"我们的战斗观察里这类意图写作“{label}”" + ("，和游戏标题相同" if same else f"，就是游戏里的「{game}」")
        )
        rows.append(
            natural_row(
                f"merged_v6/intent_alias/{k}/natural",
                f"游戏里敌人头上的意图标题「{game}」，在战斗观察里写作什么？",
                f"规则：{rule}。\n应用：{app}。\n结论：写作“{label}”。",
                m | {"answer_value": label},
            )
        )
        rows.append(
            natural_row(
                f"merged_v6/intent_alias/{k}/reverse",
                f"战斗观察里敌人意图写着“{label}”，在游戏里悬停会看到什么标题？",
                f"规则：{rule}。\n应用：观察里的“{label}”对应游戏意图「{game}」。\n结论：标题是「{game}」。",
                m | {"answer_value": game},
            )
        )
        if i % 2 == 0 and g not in STRATEGIC:
            wrong = [T.intent_title(T.SIM_INTENT_TO_GAME[x]) for x in kinds if T.intent_title(T.SIM_INTENT_TO_GAME[x]) != game]
            ch, letter = choices_for(game, sorted(set(wrong))[:3], fact)
            rows.append(
                protocol_row(
                    f"merged_v6/intent_alias/{k}/choice",
                    f"战斗观察写“{label}”的敌人意图，游戏里的意图标题是哪一个？",
                    letter,
                    "choice",
                    m,
                    choices=ch,
                )
            )
    # 三种“策略”
    parts = []
    for k in ("Debuff", "DebuffStrong", "StatusCard"):
        g = T.SIM_INTENT_TO_GAME[k]
        parts.append(f"“{T.project_intent_label(k)}”——说明“{T.intent_description(g)}”")
    strat = T.intent_title("DEBUFF")
    m = _meta("intent_alias", "intent_alias", "rules", "INTENT_STRATEGIC", "intent_alias/strategic")
    ans = (
        f"规则：游戏把三种不同的意图都叫「{strat}」，靠悬停说明区分。\n"
        f"应用：{'；'.join(parts)}。\n"
        f"结论：看说明——施加负面效果、施加强大的负面效果、塞状态牌，分别对应观察里的“{T.project_intent_label('Debuff')}”“{T.project_intent_label('DebuffStrong')}”“{T.project_intent_label('StatusCard')}”。"
    )
    for j, q in enumerate(
        (
            f"游戏里好几种敌人意图都显示「{strat}」，怎么分辨它们？",
            f"悬停意图看到「{strat}」，它可能对应战斗观察里的哪几种意图？",
        )
    ):
        rows.append(natural_row(f"merged_v6/intent_alias/strategic/{j}", q, ans, m | {"answer_value": None}))
    # 题库：每种意图一题（问法不同于训练）
    for k in kinds:
        g = T.SIM_INTENT_TO_GAME[k]
        game, label = T.intent_title(g), T.project_intent_label(k)
        if g in STRATEGIC:
            continue
        fact = f"intent_alias/{k}"
        em = _emeta(_meta("intent_alias", "intent_alias", "rules", f"INTENT_{g}", fact), "recall")
        em["situation_in_train_by_design"] = True
        items.append(
            exam_record(
                f"merged_v6/exam/intent_alias/{k}",
                f"玩家在游戏里把鼠标放到敌人意图上，标题写着「{game}」。这对应我们战斗观察里的哪个意图标签？答案只写标签。",
                label,
                "text",
                em,
                category="rules",
                entity=f"INTENT_{g}",
                qtype="intent_alias",
            )
        )
    sm = _emeta(_meta("intent_alias", "intent_alias", "rules", "INTENT_STRATEGIC", "intent_alias/strategic"), "recall")
    sm["situation_in_train_by_design"] = True
    wrong = [T.project_intent_label(x) for x in ("Attack", "Defend", "Buff", "Summon")]
    ch, letter = choices_for(T.project_intent_label("StatusCard"), wrong, "strategic")
    items.append(
        exam_record(
            "merged_v6/exam/intent_alias/strategic_status",
            f"游戏里敌人意图标题是「{strat}」，悬停说明写着“{T.intent_description('STATUS').replace('X张', '2张')}”。它对应战斗观察里的哪个意图？",
            letter,
            "choice",
            sm,
            choices=ch,
            category="rules",
            entity="INTENT_STRATEGIC",
            qtype="intent_alias",
        )
    )
    return rows, items


# ---------------------------------------------------------------- 同义说法与称呼（规则 4）


def synonym_rows() -> tuple[list[Record], list[Record]]:
    rows: list[Record] = []
    seg = {p: T.segment_label(p) for p in ("FRONT", "MIDDLE", "BACK")}
    base_seg = T.monster_name("DECIMILLIPEDE_SEGMENT")
    ts = T.monster_name("TEST_SUBJECT")
    facts = [
        (
            "act",
            ["“第二幕”“第二阶段”“第二层”说的是同一个东西吗？", "游戏界面上的“阶段”，玩家平时还会怎么叫？"],
            "规则：游戏界面把 Act 写作“阶段”；“幕”是常见同义说法，社区也常说“层”。\n应用：“层”也可能指地图上的某一层楼层，要结合上下文判断；说“第二层Boss”通常指第二阶段。\n结论：阶段、幕、层（指 Act 时）是同一个意思。",
        ),
        (
            "boss",
            ["“首领”和“Boss”有区别吗？"],
            "规则：中文版界面保留英文“Boss”（如地图上的 Boss 房间）。\n应用：中文玩家也常说“首领”。\n结论：两者是同一个意思。",
        ),
        (
            "stars",
            ["储君的“辉星”和玩家说的“星星”是一回事吗？"],
            "规则：界面上这种资源叫“辉星”，牌面用★图标表示。\n应用：玩家常直接叫“星星”。\n结论：是同一种资源。",
        ),
        (
            "test_subject",
            ["游戏里看到“实验体 #C575”这样的名字，编号是什么意思？", f"为什么别人游戏里的{ts}编号和我的不一样？"],
            f"规则：这个敌人在游戏里显示为“{ts} #C<编号>”，编号＝本机存档累计击倒{ts}的次数＋8。\n应用：新存档第一次见到时是 #C8；同一局里编号不变，因人而异。\n结论：编号不影响能力，平时简称“{ts}”。",
        ),
        (
            "decimillipede",
            [f"{base_seg}三段在游戏里叫什么？怎么区分？", f"说“{seg['FRONT']}”指的是哪一段？"],
            f"规则：{base_seg}由三段组成，游戏里三段都叫“{base_seg}”。\n应用：按屏幕位置区分，写作“{seg['FRONT']}”“{seg['MIDDLE']}”“{seg['BACK']}”。\n结论：三段同名，按左、中、右称呼。",
        ),
    ]
    for key, qs, ans in facts:
        m = _meta("synonyms", "synonym", "rules", key.upper(), f"synonym/{key}")
        for j, q in enumerate(qs):
            rows.append(natural_row(f"merged_v6/synonyms/{key}/{j}", q, ans, m | {"answer_value": None}))
    # 英文侧（与中文同一事实）
    m = _meta("synonyms", "synonym", "rules", "TEST_SUBJECT", "synonym/test_subject_en", source_class="english")
    rows.append(
        natural_row(
            "merged_v6/synonyms/test_subject/en",
            "What does the number in an enemy name like “Test Subject #C575” mean?",
            "In game the enemy is shown as “Test Subject #C<number>”, where the number is how many times this save has defeated a Test Subject plus 8. It is the same enemy for everyone; it is usually just called “Test Subject”.",
            m | {"answer_value": None},
        )
    )
    items: list[Record] = []
    em = _emeta(_meta("synonyms", "synonym", "rules", "TEST_SUBJECT", "synonym/test_subject"), "recall")
    em["situation_in_train_by_design"] = True
    items.append(
        exam_record(
            "merged_v6/exam/synonyms/test_subject_new_save",
            f"一个全新存档第一次遇到{ts}时，它的名字后面显示的编号是多少？只写数字。",
            8,
            "number",
            em,
            category="rules",
            entity="TEST_SUBJECT",
            qtype="synonym",
        )
    )
    return rows, items


# ---------------------------------------------------------------- 招式命名规则（规则 2）


def move_naming_rows() -> tuple[list[Record], list[Record], Record]:
    """无标题招式与“有标题但图鉴不显示”的招式：教模型游戏里怎么称呼、怎么描述。"""
    rows: list[Record] = []
    items: list[Record] = []
    stats: Counter[str] = Counter()
    for e in T.terms().get("move_map", []):
        mon = e["monster"]
        if mon.startswith("DECIMILLIPEDE_SEGMENT_"):
            continue
        try:
            mname = T.monster_name(mon)
        except KeyError:
            continue
        for mv in e["moves"]:
            info = T.move_info(mon, mv["engine_move"])
            eff0 = T.move_effect(mon, mv["engine_move"], 0)
            eff9 = T.move_effect(mon, mv["engine_move"], 10)
            if info["kind"] == "图鉴可见" or not eff0:
                continue
            key = f"{mon}.{mv['engine_move']}"
            fact = f"move_naming/{key}"
            m = _meta("move_naming", "move_naming", "monsters", mon, fact, source_class="batch2")
            asc_note = "" if eff0 == eff9 else f"（进阶9起：{eff9}）"
            if info["kind"] == "无标题":
                stats["无标题"] += 1
                ans = (
                    f"规则：游戏里没有标题的招式不起名字，图鉴里也看不到，按意图与效果来说。\n"
                    f"应用：{mname}的这个行动是{eff0}{asc_note}。\n结论：它没有名字，说成“{mname}{eff0}的那个行动”即可。"
                )
                q = f"{mname}有一个行动是{eff0}，它在游戏里叫什么名字？"
            else:
                stats["有标题但图鉴不显示"] += 1
                ans = (
                    f"规则：这个招式有本地化标题「{info['title']}」，但怪物图鉴不显示它，战斗中悬停意图也只显示意图类别和数值。\n"
                    f"应用：{mname}的「{info['title']}」是{eff0}{asc_note}。\n结论：可以叫「{info['title']}」，但玩家在游戏里一般看不到这个名字。"
                )
                q = f"{mname}有一个行动是{eff0}，它有名字吗？玩家在游戏里能看到吗？"
            rows.append(natural_row(f"merged_v6/move_naming/{key}", q, ans, m | {"answer_value": info["title"]}))
    # 战斗中看不到招式名（规则 2）
    m = _meta("move_naming", "move_naming", "rules", "MOVE_NAMES", "move_naming/visibility")
    for j, q in enumerate(("战斗中把鼠标放到敌人意图上，能看到它这一招的名字吗？", "敌人招式名在游戏里哪里能看到？")):
        rows.append(
            natural_row(
                f"merged_v6/move_naming/visibility/{j}",
                q,
                "规则：招式名只出现在怪物图鉴的“查看行动”按钮上；战斗中悬停意图只显示意图标题（如攻势、守势、策略）和数值。\n"
                "应用：所以战斗局面里只能看到意图，看不到招式名（个别台词气泡例外）。\n结论：战斗中看不到招式名，要到图鉴里看。",
                m | {"answer_value": None},
            )
        )
    em = _emeta(m, "recall")
    em["situation_in_train_by_design"] = True
    items.append(
        exam_record(
            "merged_v6/exam/move_naming/in_combat",
            "判断：在战斗中把鼠标悬停在敌人的意图图标上，会显示它这一招的招式名。成立吗？",
            False,
            "yes_no",
            em,
            category="rules",
            entity="MOVE_NAMES",
            qtype="move_naming",
        )
    )
    return rows, items, dict(stats)


# ---------------------------------------------------------------- 遭遇生成时的随机设定


@cache
def _starter_order(encounter: str) -> list[tuple[str, str]]:
    """夹具建局（跳过遭遇随机设定，起点固定为0）时各槽位的开局招式，即下标 0／1／2 对应的招式。"""
    from datagen.knowledge.gold_v1_engine import ENGINE as E

    cs = E.build_scenario_state(
        seed=4001, character="Ironclad", deck=["STRIKE_IRONCLAD"] * 5, hp=80, max_hp=80,
        relics=[], encounter=encounter, ascension=0, potions=[], game_version="v0.111.0",
    )  # fmt: skip
    w = E.state_to_dict(cs)
    return [(m["kind"], m.get("move_state")) for m in w["encounter"]]


def _snake(kind: str) -> str:
    import re

    return re.sub(r"(?<!^)(?=[A-Z])", "_", kind).upper()


# 起始招式轮换的遭遇：遭遇开始时抽 0—2 作起点，各只依次＋1（模3）；fixed 为不参与轮换、固定下标的槽位。
ROTATIONS: tuple[tuple[str, str, str, tuple[int, ...]], ...] = (
    ("DECIMILLIPEDE_ELITE", "DECIMILLIPEDE_SEGMENT", "左、中、右三段", ()),
    ("SCROLLS_OF_BITING_NORMAL", "SCROLL_OF_BITING", "前三只", (3,)),
    ("SCROLLS_OF_BITING_WEAK", "SCROLL_OF_BITING", "三只", ()),
    ("TWO_TAILED_RATS_NORMAL", "TWO_TAILED_RAT", "三只", ()),
    ("CORPSE_SLUGS_NORMAL", "CORPSE_SLUG", "三只", ()),
    ("CORPSE_SLUGS_WEAK", "CORPSE_SLUG", "两只", ()),
)


def rotation_facts() -> list[Record]:
    out = []
    for enc, mon, who, fixed in ROTATIONS:
        mons = _starter_order(enc)
        rot = [i for i in range(len(mons)) if i not in fixed]
        # 下标 0／1／2 对应的招式：取该敌人有三只以上轮换的遭遇（夹具起点固定为0，槽位顺序即下标顺序）
        ref = next(e for e, m, _w, fx in ROTATIONS if m == mon and len(_starter_order(e)) - len(fx) >= 3)
        rmons = _starter_order(ref)
        base = [rmons[i][1] for i in range(3)]
        order = [T.move_label(_snake(rmons[i][0]), rmons[i][1]) for i in range(3)]
        combos = []
        for r in range(3):
            combos.append([order[(r + k) % 3] for k in range(len(rot))])
        out.append(
            {
                "encounter": enc,
                "monster": mon,
                "who": who,
                "index_moves": order[:3],
                "engine_moves": base[:3],
                "combos": combos,
                "fixed": [T.move_label(_snake(mons[i][0]), mons[i][1]) for i in fixed],
                "enc_name": T.official_name(enc, "encounter") or T.monster_name(mon),
                "mon_name": T.monster_name(mon),
            }
        )
    return out


def rotation_text(f: Record) -> str:
    if f["monster"] == "DECIMILLIPEDE_SEGMENT":
        names = "、".join(T.segment_label(p) for p in ("FRONT", "MIDDLE", "BACK"))
        who = names
    else:
        who = f"{f['who']}{f['mon_name']}（按登场顺序）"
    combos = "、".join("（" + "、".join(c) + "）" for c in f["combos"])
    tail = f"；第四只固定从{f['fixed'][0]}开始" if f["fixed"] else ""
    return (
        f"遭遇开始时随机抽一个起点，{who}的开局招式依次错开一位：可能是{combos}之一，各1/3{tail}"
    )


def randomness_rows() -> tuple[list[Record], list[Record], list[Record]]:
    """训练、题库、文档表。"""
    rows: list[Record] = []
    items: list[Record] = []
    table: list[Record] = []
    for f in rotation_facts():
        txt = rotation_text(f)
        fact = f"encounter_random/{f['encounter']}"
        m = _meta("encounter_random", "encounter_random", "monsters", f["monster"], fact, source_class="batch2")
        mn = f["mon_name"]
        ans = (
            f"规则：遭遇「{f['enc_name']}」里，{mn}的开局招式不是固定的——{txt}。\n"
            f"应用：每只的循环顺序本身固定，只是起点随机；所以同一场里它们开局招式互不相同。\n"
            f"结论：开局招式要看这一场的实际意图，不能按位置背成固定的。"
        )
        for j, q in enumerate(
            (
                f"遭遇「{f['enc_name']}」里，{'三段' if f['monster'] == 'DECIMILLIPEDE_SEGMENT' else '几只' + mn}的开局招式是固定的吗？",
                f"打遭遇「{f['enc_name']}」时，{mn}{'三段' if f['monster'] == 'DECIMILLIPEDE_SEGMENT' else '各只'}第一回合会用什么？",
            )
        ):
            rows.append(natural_row(f"merged_v6/encounter_random/{f['encounter']}/{j}", q, ans, m | {"answer_value": None}))
        em = _emeta(m, "recall")
        em["situation_in_train_by_design"] = True
        wrong = ["固定从同一个招式开始", "按站位固定，每场都一样", "完全随机，可能两只开局相同"]
        ch, letter = choices_for("起点随机，各只依次错开，开局招式互不相同", wrong, fact)
        if f["encounter"] in ("DECIMILLIPEDE_ELITE", "TWO_TAILED_RATS_NORMAL", "SCROLLS_OF_BITING_WEAK"):
            items.append(
                exam_record(
                    f"merged_v6/exam/encounter_random/{f['encounter']}",
                    f"关于遭遇「{f['enc_name']}」里{mn}的开局招式，下面哪种说法正确？",
                    letter,
                    "choice",
                    em,
                    choices=ch,
                    category="monsters",
                    entity=f["monster"],
                    qtype="encounter_random",
                )
            )
        table.append({"encounter": f["encounter"], "what": "开局招式", "values": txt})
    return rows, items, table
