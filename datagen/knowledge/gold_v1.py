"""真标准题 gold v1：只用于评测、永不入训（training_eligible=false）。

每道题都在引擎里原生复现（``build_scenario_state`` 建局→装进 RunManager→只走合法动作，见 ``gold_v1_engine``），
结算过程由引擎战斗日志逐行生成，题面与解析里的专有名词一律按 id 从 gamedb/v0.111.0/terms.json 取官方中文名。

用法：
  uv run python -m datagen.knowledge.gold_v1 build    # 重跑引擎，写 data/eval/gold_v1/draft.jsonl 与 log/真标准题_待审.md
  uv run python -m datagen.knowledge.gold_v1 verify   # 重跑引擎，逐题核对金标与过程和已落盘的 draft.jsonl 一致
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import datagen.knowledge.gold_v1_items
import datagen.knowledge.gold_v1_items2
import datagen.knowledge.gold_v1_items3
import datagen.knowledge.gold_v1_items4
import datagen.knowledge.gold_v1_items5  # noqa: F401
from datagen.knowledge.gold_v1_core import (
    BUILDERS,
    FEATURES,
    SECTION_INTRO,
    SECTIONS,
    TITLE,
    UNRESOLVED,
)
from datagen.knowledge.gold_v1_engine import GoldError
from datagen.knowledge.terminology import assert_clean

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data/eval/gold_v1"
DRAFT = OUT_DIR / "draft.jsonl"
DOC = ROOT / "log/真标准题_待审.md"
WORKERS = 12
# 相对上一版（74道）的改动：独立审查后返工，逐题结论见 log/真标准题_审查记录.md。
CHANGES = [
    "独立审查全部74道（逐题结论见 log/真标准题_审查记录.md）：所有题按引擎重跑核对；局面不自然的题改成实战牌组或删除，存疑题逐个裁决。",
    (
        "玩家视角统一按游戏实际显示：意图写出该招式的全部图标（如「横冲直撞」是攻击＋强化、「消逝」后的「尖叫」是攻击＋策略），"
        "三种“策略”另注负面效果／状态牌张数；不显示层数的能力（恶咒、抑制、昏眩、适者生存、寄生物、天罚、接续）只写名字；"
        "「凋萎存在」「懒惰」写图标上的数字（还差几张／本回合已打几张）；手牌写耗能；邪咒（恶咒）在牌上表现为多出「虚无」，"
        "魂缚／昏眩／污染写作卡面下方的侵蚀；被「抑制」降级的牌只写降级后的样子，另给出牌组。"
    ),
    "题面不再用括号解释首领能力（如「激怒」「疼痛戳刺」「天罚」「魂缚锁链」「灵魂汲取」「胆小」「凋萎存在」的效果），也不写图鉴不显示的招式名；伤害乘数的解析统一写“中间保留小数、最后向下取整一次”。",
    (
        "局面改自然：毒流沙虫题换成第二幕常见毒牌组（去掉满升级与双触媒）；瀑布巨兽改为正常进攻节奏、第7—8回合击杀；"
        "永世沙漏与手牌上限题的满手牌改由第三幕／第一幕常见牌组＋符文金字塔自然攒出；仪式兽昏眩题玩家生命改为现实值；"
        "实验体第三形态题两回合都照常补格挡；知识恶魔懒惰题改为能量足够打出全部手牌时只看「懒惰」。"
    ),
    (
        "遗物出现时机按游戏源码核对：海玻璃只在第二幕的先古之民（奥洛巴斯）处出现，故障机器人打出精神过载的两题改为来自开局涅奥给的万花筒"
        "（拾起时给2次其他角色的卡牌奖励）；灵体外质、添水只在第二幕的先古之民（达弗）处出现且一次只能选一件，第三幕局面改为灵体外质＋第三幕先古之民坦克斯给的带刺手甲（能力牌耗能＋1）；"
        "符文金字塔只在第二、三幕出现，原先在第一幕打仪式兽、灵魂异鱼时带金字塔的题改到第二幕（G19-1、G19-2 改打感染棱柱）或换掉（G10-6 改为呼唤×钨合金棍）；"
        "G16-1 改为第二幕打无厌沙虫、带初始遗物缚魂命匣与灵体外质。删去 G09-2（与 G09-1 同一考点且原局面生命2/80）。"
    ),
    (
        "按用户意见：新增女王题 G06-5（5张牌＋符文金字塔，回合中途剑柄打击抽上来的牌被魂缚锁链侵蚀）；G08-1 改为每回合都不出牌，"
        "死时生命不再依赖抽牌；G14-3 题面不再说出“打到0”；G16-3 问法改为“它在哪？为什么？”。"
    ),
    (
        "新增联动题（首领机制×遗物×卡牌，每个首领至少1道）与补齐关键特征的题："
        "仪式兽×中毒、感染棱柱×0费技能、骑士团伙×无惧疼痛、乐加维林族母×手里剑×小刀、异蛙寄生虫×群攻、女王×回合中途抽牌、"
        "实验体×发条靴、瀑布巨兽×奥利哈钢、瀑布巨兽虹吸与压力炮、灵魂异鱼×符文金字塔、永世沙漏×人工制品与减益牌、"
        "花园幽灵鳗×小刀／匕首雨与四只错开、知识恶魔×懒惰×放血与「思考」、残杀千足虫×旋风斩（三只同时倒下才胜利）；"
        "文档末尾附“首领机制×遗物×卡牌联动对照表”（每个首领至少3组，引擎实测）。"
    ),
    (
        "挑战题：两道原题不变；每道补到3个变体，结论都有证明。静默猎手题：去掉佩尔之血、侧步换成未升级、生命只有12，"
        "用穷举证明最快回合（去掉佩尔之血的旧结论“第3回合”是错的，穷举得最快第2回合；生命12时最快第3回合）；"
        "铁甲战士题：去掉手里剑、去掉算盘（仍能第一回合击杀，给出可回放的出牌）、对手换成实验体（不能：打死一个形态后当回合不可选中、回合结束才复活）。"
    ),
]


def _run(name: str) -> tuple[str, list[Record] | str]:
    fn: Callable[[], list[Record]] = BUILDERS[name]
    try:
        return name, fn()
    except GoldError as e:
        return name, f"GoldError: {e}"


def build_all(workers: int = WORKERS) -> tuple[list[Record], list[str]]:
    names = list(BUILDERS)
    with Pool(min(workers, 16)) as pool:
        res = dict(pool.map(_run, names))
    items: list[Record] = []
    errors: list[str] = []
    for n in names:
        r = res[n]
        if isinstance(r, str):
            errors.append(f"{n}: {r}")
        else:
            items.extend(r)
    order = {s: i for i, (s, _) in enumerate(SECTIONS)}
    items.sort(key=lambda it: (order[it["section"]], it["seq"]))
    counters: dict[str, int] = {}
    for it in items:
        k = counters[it["section"]] = counters.get(it["section"], 0) + 1
        it["qid"] = f"G{order[it['section']] + 1:02d}-{k}"
    return items, errors


def _jsonl(items: list[Record]) -> str:
    keep = (
        "qid",
        "section",
        "section_title",
        "question",
        "answer",
        "gold",
        "answer_format",
        "steps",
        "explanation",
        "point",
        "user_point",
        "tags",
        "covers",
        "review",
        "tier",
        "author",
        "puzzle",
        "reference",
        "terms",
        "repro",
        "training_eligible",
    )
    return "".join(
        json.dumps({k: it.get(k) for k in keep}, ensure_ascii=False) + "\n"
        for it in items
    )


def render_doc(
    items: list[Record], link_rows: list[tuple[str, str, str, str]] | None = None
) -> str:
    by: dict[str, list[Record]] = {}
    for it in items:
        by.setdefault(it["section"], []).append(it)
    lines = ["# 真标准题（待审）", "", "## 相对上一版的改动", ""]
    lines += [f"- {c}" for c in CHANGES]
    lines += [""]
    counts = "、".join(f"{title}{len(by.get(s, []))}道" for s, title in SECTIONS)
    tiers: dict[str, int] = {}
    for it in items:
        tiers[it.get("tier") or "gold"] = tiers.get(it.get("tier") or "gold", 0) + 1
    lines += [
        (
            f"共{len(items)}道，只用于评测，永不入训。按档：常规题{tiers.get('gold', 0)}道、挑战题{tiers.get('challenge', 0)}道、"
            f"已给打法的计算题{tiers.get('challenge_given_line', 0)}道（后两档单独统计）。各节题数：{counts}。"
        ),
        "",
        (
            "每道题都在模拟器里按题面局面原生复现（正常建局、只走合法操作），答案和结算过程逐行取自引擎的战斗日志；"
            "题面和解析里的牌名、能力名、敌人名、招式名都按编号从游戏官方中文本地化取得。"
            "每题末尾的“考点”和“对应的用户原话要点”供审阅时对照；用到敌人招式名的题另列一行小字，注明招式名及其数据库出处，"
            "引擎里有但游戏图鉴没有名字的招式一律按“意图与效果”描述，不起名字。"
        ),
        "",
        (
            "说明：实验体在游戏里叫“实验体 #C575”，题里简称“实验体”，它的三个阶段写作“第一／二／三形态”；"
            "残杀千足虫三只写作（左）／（中）／（右）。题面数字都是引擎在该局面下的实值。"
        ),
        "",
    ]
    for s, title in SECTIONS:
        lines += [f"## {title}", ""]
        if s in SECTION_INTRO:
            lines += [SECTION_INTRO[s], ""]
        for it in by.get(s, []):
            tier = it.get("tier") or "gold"
            tag = {
                "challenge": "（挑战题，tier=challenge，author=user）",
                "challenge_given_line": "（已给打法的计算题，tier=challenge_given_line：用于定位模型卡在哪一步，与主问题分开提问）",
            }.get(tier, "")
            lines += [
                f"**{it['qid']}**{tag}",
                "",
                f"**题面**：{it['question']}",
                "",
                f"**答案**：{it['answer']}",
                "",
                "**结算过程**：",
                "",
            ]
            lines += [f"{i}. {st}" for i, st in enumerate(it["steps"], 1)]
            lines += [
                "",
                f"**考点**：{it['point']}",
                "",
                f"**对应的用户原话要点**：{it['user_point']}",
                "",
                "<small>自审："
                + "；".join(f"{k} {v}" for k, v in (it.get("review") or {}).items())
                + "；无透题 ✔</small>",
                "",
            ]
            moves = [t for t in it["terms"] if t["category"] == "monster_move"]
            if moves:
                lines += [
                    "<small>本题用到的招式名："
                    + "；".join(
                        f"{t['zhs']}（{t['source']}"
                        + ("，图鉴不显示" if t.get("bestiary_visible") is False else "")
                        + "）"
                        for t in moves
                    )
                    + "</small>",
                    "",
                ]
    link_items = [it for it in items if "联动" in (it.get("tags") or [])]
    lines += ["## 首领机制×遗物×卡牌联动对照表", ""]
    lines += [
        (
            f"联动题共{len(link_items)}道，占全卷{len(items)}道的{len(link_items) * 100 // len(items)}%。下表每行都在引擎里实测："
            "“题号”一栏是出了题的组合（结果见该题），“实测”一栏是只做了引擎实测、没有单独出题的组合。"
        ),
        "",
        "| 首领 | 机制 | 遗物／卡牌 | 题号或实测结果 |",
        "| --- | --- | --- | --- |",
    ]
    tests = link_rows or []
    for sec, _title in SECTIONS:
        if sec not in FEATURES:
            continue
        boss = TITLE[sec].split("、", 1)[1]
        grouped: dict[tuple[str, str], list[str]] = {}
        for it in link_items:
            if it["section"] == sec or boss in (it.get("tags") or []):
                combo = "、".join(
                    t for t in it["tags"] if t not in ("联动", "挑战题", boss)
                )
                grouped.setdefault((it["point"], combo), []).append(it["qid"])
        for (point, combo), qs in grouped.items():
            lines.append(f"| {TITLE[sec]} | {point} | {combo} | {'、'.join(qs)} |")
        for s2, mech, combo, res in tests:
            if s2 == sec:
                lines.append(f"| {TITLE[sec]} | {mech} | {combo} | 实测：{res} |")
    lines += [""]
    lines += ["## 关键特征→题号对照", ""]
    lines += ["| 遭遇 | 关键特征 | 考到它的题号 |", "| --- | --- | --- |"]
    for sec, feats in FEATURES.items():
        for fid, text in feats:
            qs = [
                it["qid"]
                for it in items
                if fid in (it.get("covers") or []) and it["section"] == sec
            ]
            lines.append(
                f"| {TITLE[sec]} | {fid} {text} | {'、'.join(qs) if qs else '（无题）'} |"
            )
    lines += [""]
    lines += ["## 未能出题／与用户说法不一致", ""]
    if UNRESOLVED:
        lines += [f"- {u}" for u in UNRESOLVED]
    else:
        lines.append("- 无")
    lines += ["", "## 名词核对", ""]
    terms: dict[str, Record] = {}
    for it in items:
        for t in it["terms"]:
            terms[f"{t['category']}:{t['id']}"] = t
    lines.append(
        f"题面与解析中出现的专有名词共{len(terms)}个，全部按编号从游戏官方本地化（gamedb/v0.111.0/terms.json）取得："
    )
    lines.append("")
    lines.append("| 中文名 | 英文名 | 类别 | 来源 |")
    lines.append("| --- | --- | --- | --- |")
    for _, t in sorted(terms.items(), key=lambda kv: (kv[1]["category"], kv[1]["id"])):
        lines.append(f"| {t['zhs']} | {t['eng']} | {t['category']} | {t['source']} |")
    lines.append("")
    return "\n".join(lines)


def comparable(it: Record) -> Record:
    return {k: it[k] for k in ("qid", "question", "answer", "gold", "steps")}


def verify() -> list[str]:
    stored = [json.loads(x) for x in DRAFT.read_text().splitlines() if x.strip()]
    fresh, errors = build_all()
    problems = list(errors)
    a = {x["qid"]: comparable(x) for x in stored}
    b = {x["qid"]: comparable(x) for x in fresh}
    for q in sorted(set(a) | set(b)):
        if a.get(q) != b.get(q):
            problems.append(f"{q} 与落盘不一致")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "verify"))
    args = ap.parse_args(argv)
    if args.cmd == "build":
        items, errors = build_all()
        assert_clean(items)
        for e in errors:
            print("失败", e, file=sys.stderr)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        DRAFT.write_text(_jsonl(items))
        from datagen.knowledge.gold_v1_items5 import link_test_rows

        DOC.write_text(render_doc(items, link_test_rows()))
        print(f"{len(items)}道题，失败{len(errors)}项 → {DRAFT}、{DOC}")
        return 1 if errors else 0
    problems = verify()
    for p in problems:
        print(p)
    print("一致" if not problems else f"{len(problems)}处不一致")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
