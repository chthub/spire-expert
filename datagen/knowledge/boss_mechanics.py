"""首领／精英特殊机制专题（merged_v5 的一部分）：原生对局实验 → 源码＋引擎双重核对 → 机制讲解、应用题与题库。

- 实验：``boss_cases``（每个遭遇按源码条件分支设计原生对局，进阶0与10，行动循环3个种子交叉核对）；
- 文字与核对：``boss_sections_a／b／c``（每个遭遇一节：关键特征、规则、招式、循环、请确认、问答、题库）；
- 产出：``data/knowledge/v0/merged_v5_work/boss/``（qa.jsonl、exam.jsonl、facts.json、checks.json、observations.json、report.json），
  由 ``merged_v5`` 构建时并入；``merged_v5_boss/`` 是第三轮训练用的冻结版本，不再写入。
  ``log/首领机制一览.md``（给玩家审阅）与 ``log/首领机制核对表.md``（逐项核对）。

题库与训练的“遭遇×局面”键不重叠，题面逐字重复为0；所有条目带 ``boss_mechanic=<遭遇id>``。

运行：``uv run python -m datagen.knowledge.boss_mechanics``（CPU，最多32进程）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from datagen.knowledge import (
    boss_round2,
    boss_sections_a,
    boss_sections_b,
    boss_sections_c,
)
from datagen.knowledge.boss_apps import APPS, run_apps
from datagen.knowledge.boss_cases import CASES, run_case
from datagen.knowledge.boss_extra import EXTRA, run_extra
from datagen.knowledge.boss_hand import HAND, run_hand
from datagen.knowledge.boss_round2 import round2
from datagen.knowledge.boss_text import ROOT, VERSION, Sec, cd

Record = dict[str, Any]
FROZEN = ROOT / "data/knowledge/v0/merged_v5_boss"
OUT = ROOT / "data/knowledge/v0/merged_v5_work/boss"
DOC = ROOT / "log/首领机制一览.md"
CHECK_DOC = ROOT / "log/首领机制核对表.md"
HAND_DOC = ROOT / "log/首领手工题精选.md"
TRAIN_SYSTEM = "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答。数值默认指没有其他加成时的牌面值；计算题按题目给出的条件回答。"
EXAM_BASE = "回答《杀戮尖塔2》v0.111.0 的闭卷题。数值默认指没有其他加成的牌面值。"
EXAM_TEXT = (
    EXAM_BASE + '只输出完整 JSON：{"答案":"……"}，答案只写题目所问的内容，不要写解释。'
)
EXAM_CHOICE = EXAM_BASE + '只输出完整 JSON：{"答案":"选项字母"}，不要写解释。'
EXAM_NUMBER = EXAM_BASE + '只输出完整 JSON：{"答案":数字}，数字不加引号，不要写解释。'
WRITERS = boss_sections_a.SECTIONS + boss_sections_b.SECTIONS + boss_sections_c.SECTIONS
ACT_ORDER = {"第一幕": 1, "第二幕": 2, "第三幕": 3}


def observe(workers: int = 32) -> dict[str, Record]:
    jobs = [(e, a) for e in CASES for a in (0, 10)]
    app_jobs = [(e, a) for e in APPS for a in (0, 10)]
    extra_jobs = [(e, a) for e in EXTRA for a in (0, 10)]
    hand_jobs = [(e, a) for e in HAND for a in (0, 10)]
    if workers <= 1:
        res = [run_case(j) for j in jobs]
        app_res = [run_apps(j) for j in app_jobs]
        extra_res = [run_extra(j) for j in extra_jobs]
        hand_res = [run_hand(j) for j in hand_jobs]
    else:
        with Pool(min(workers, 32, len(jobs))) as pool:
            res = pool.map(run_case, jobs, chunksize=1)
            app_res = pool.map(run_apps, app_jobs, chunksize=1)
            extra_res = pool.map(run_extra, extra_jobs, chunksize=1)
            hand_res = pool.map(run_hand, hand_jobs, chunksize=1)
    out: dict[str, Record] = {}
    errs = []
    for enc, asc, o in res:
        if "error" in o:
            errs.append(f"{enc} 进阶{asc}: {o['error']}\n{o.get('tb', '')}")
        o["apps"] = []
        out.setdefault(enc, {})[str(asc)] = o
    for enc, asc, ap in app_res:
        if isinstance(ap, str):
            errs.append(f"{enc} 进阶{asc} 应用题: {ap}")
        else:
            out[enc][str(asc)]["apps"] = ap
    for name, rr in (("extra", extra_res), ("hand", hand_res)):
        for enc, asc, val in rr:
            if isinstance(val, str):
                errs.append(f"{enc} 进阶{asc} {name}: {val}")
            else:
                out[enc][str(asc)][name] = val
    if errs:
        raise RuntimeError("观测失败：\n" + "\n".join(errs))
    # 统一成 JSON 形态（字典键为字符串、元组为列表），与落盘后复用时一致
    return json.loads(json.dumps(out, ensure_ascii=False, default=str))


def sections(obs: dict[str, Record]) -> list[Sec]:
    out = []
    for fn in WRITERS:
        src = fn.__code__.co_consts
        enc = next(
            c
            for c in src
            if isinstance(c, str) and re.fullmatch(r"[A-Z_]+_(BOSS|ELITE)", c)
        )
        sec = fn(obs[enc])
        add_apps(sec, obs[enc])
        if enc in INSERTED:
            add_interactions(sec, obs[enc], *INSERTED[enc])
        round2(sec, obs[enc])
        out.append(sec)
    out.sort(key=lambda s: (s.room != "首领", ACT_ORDER[s.act[:3]], s.act))
    return out


INSERTED = {
    "SOUL_FYSH_BOSS": ("beckon", "BECKON", "失去生命（格挡挡不住）"),
    "THE_INSATIABLE_BOSS": ("frantic", "FRANTIC_ESCAPE", ""),
    "AEONGLASS_BOSS": ("wither", "WITHER", "伤害（可被格挡）"),
    "MECHA_KNIGHT_ELITE": ("burn", "BURN", "伤害（可被格挡）"),
    "PHROG_PARASITE_ELITE": ("infection", "INFECTION", "伤害（可被格挡）"),
    "VANTOM_BOSS": ("wound", "WOUND", ""),
}


def add_interactions(sec: Sec, o: Record, key: str, card: str, nature: str) -> None:
    """塞入牌与玩家常见效果的相互作用：留手、打出、消耗、保留（符文金字塔）、弃牌（生存者），各测各出。"""
    name = cd(card)
    train_q: set[str] = set()
    for asc in ("0", "10"):
        x = o[asc].get(key) or {}

        def emit(kind: str, q: str, a: str, short: str, asc: str = asc) -> None:
            sit = f"inter/{card}/{kind}/{asc}"
            if asc == "10":
                if kind in ("retain", "hold") and q not in train_q:
                    sec.x(sit, f"进阶{asc}，" + q, short, "interaction")
            else:
                train_q.add(q)
                sec.q(sit, [q, f"关于{sec.title}塞给你的{name}：{q}"], a, "interaction")

        h = x.get("hold")
        if h:
            each = h["self_hits"][0] if h["self_hits"] else 0
            if each:
                emit(
                    "hold",
                    f"回合结束时手里有{h['copies']}张{name}，会怎样？",
                    f"每张让你{nature.split('（')[0]}{each}点，共{sum(h['self_hits'])}点（{nature}）；之后照常弃掉。",
                    str(sum(h["self_hits"])),
                )
            else:
                emit(
                    "hold",
                    f"回合结束时手里有{h['copies']}张{name}，会怎样？",
                    "没有任何效果，照常弃掉。",
                    "没有效果",
                )
        pl = x.get("play")
        if pl:
            if pl["playable"]:
                emit(
                    "play",
                    f"{name}能打出吗？打出后去哪？",
                    f"能，花{pl['energy']}点能量，打出后进弃牌堆。",
                    "能",
                )
            else:
                emit("play", f"{name}能打出吗？", "不能打出。", "不能")
        ex = x.get("exhaust")
        if ex and ex.get("exhausted"):
            emit(
                "exhaust",
                f"能用燃烧契约把{name}消耗掉吗？",
                "能：选中后进消耗牌堆，本场不会再抽到这一张。",
                "能",
            )
        rt = x.get("retain")
        if rt:
            if rt["self_hits"]:
                emit(
                    "retain",
                    f"带着符文金字塔（回合结束不弃手牌），手里{rt['copies']}张{name}会怎样？",
                    f"它们留在手里，每个回合结束都照常触发：这回合共{sum(rt['self_hits'])}点，下个回合结束还会再来。",
                    str(sum(rt["self_hits"])),
                )
            else:
                emit(
                    "retain",
                    f"带着符文金字塔（回合结束不弃手牌），{name}留在手里会怎样？",
                    "一直留在手里占位置，没有其他效果。",
                    "没有效果",
                )
        dc = x.get("discard")
        if dc and dc.get("discarded"):
            emit(
                "discard",
                f"用静默猎手的生存者把手里的一张{name}弃掉，会触发什么吗？",
                "不会：它进弃牌堆，弃掉时没有任何效果；不在手里了，回合结束也不再触发这一张。",
                "不会",
            )


FRAMES = (
    "实战局面：{q}",
    "{q}请给出结果并说明原因。",
    "按引擎规则推算一下：{q}",
    "假设如下：{q}",
    "{q}只要结论和关键数值。",
)


def add_apps(sec: Sec, o: Record, cap: int = 9) -> None:
    """应用题：同一题型每个进阶最多取 cap 个局面；局面键按稳定哈希约四分之一进题库，其余进训练。"""
    for asc in ("0", "10"):
        fams: dict[str, list[tuple[int, Record]]] = {}
        for ap in o[asc].get("apps", []):
            h = int(
                hashlib.sha256(f"{sec.enc}|{ap['sit']}".encode()).hexdigest()[:8], 16
            )
            fams.setdefault(ap["sit"].split("/")[0], []).append((h, ap))
        for items in fams.values():
            for h, ap in sorted(items, key=lambda x: x[0])[:cap]:
                sit = "app/" + ap["sit"]
                if h % 4 == 0:
                    sec.x(sit, ap["qs"][0], ap["short"], "application")
                else:
                    qs = [
                        *ap["qs"],
                        FRAMES[(h >> 4) % len(FRAMES)].format(q=ap["qs"][0]),
                    ]
                    sec.q(sit, qs, ap["a"], "application", short=ap["short"])


EXAM_BOOL = EXAM_BASE + '只输出完整 JSON：{"答案":true} 或 {"答案":false}，不要写解释。'
YES_NO = {"会": True, "不会": False, "能": True, "不能": False, "是": True, "否": False}
_HINT = re.compile(r"[（(]回答[^）)]*[）)]")


def _choices(correct: str, wrong: list[str], key: str) -> tuple[dict[str, str], str]:
    ws = [w for w in dict.fromkeys(wrong) if w != correct][:3]
    if len(ws) < 2:
        raise ValueError(f"干扰项不足：{correct} {ws}")
    pos = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % (len(ws) + 1)
    opts = ws[:pos] + [correct] + ws[pos:]
    letters = "ABCD"
    return {letters[i]: t for i, t in enumerate(opts)}, letters[pos]


def exam_form(q: Record, key: str) -> Record:
    """题库作答形式由金标类型决定，题面写明格式：选择、是非、数值、JSON 对象（一键一值）。

    文字金标只留给题面写明“只写名称”的单项；会／不会、能／不能一律转成布尔是非题。
    """
    a, question = q["a"], _HINT.sub("", q["q"]).rstrip()
    out: Record = {"choices": q.get("choices"), "meta": {}}
    if isinstance(a, list) and a and a[0] == "choice":
        out["choices"], a = _choices(a[1], list(a[2]), key)
    if out["choices"]:
        return {
            **out,
            "answer": a,
            "question": question,
            "system": EXAM_CHOICE,
            "form": "choice",
        }
    if isinstance(a, dict):
        keys = "、".join(a)
        return {
            **out,
            "answer": a,
            "question": f"{question}\n只输出 JSON 对象，键为：{keys}。",
            "system": EXAM_BASE
            + f"只输出 JSON 对象，键为：{keys}，值为数字或 true／false，不要写解释。",
            "form": "json_object",
            "meta": {"answer_policy": "json_object"},
        }
    if isinstance(a, bool) or (isinstance(a, str) and a in YES_NO):
        value = a if isinstance(a, bool) else YES_NO[a]
        return {
            **out,
            "answer": value,
            "question": question,
            "system": EXAM_BOOL,
            "form": "yes_no",
            "meta": {"yes_no_equivalent": True},
        }
    if isinstance(a, int) or re.fullmatch(r"-?\d+", str(a)):
        return {
            **out,
            "answer": int(str(a)),
            "question": question,
            "system": EXAM_NUMBER,
            "form": "number",
        }
    raise ValueError(f"题库金标仍是需要猜格式的文字：{q['sit']} {a!r}")


def _norm(q: str) -> str:
    return re.sub(r"[\s，。？！、：；（）()“”「」]", "", q)


def rows(secs: list[Sec]) -> tuple[list[Record], list[Record]]:
    qa: list[Record] = []
    ex: list[Record] = []
    for s in secs:
        train_sits = {q["sit"] for q in s.qa}
        exam_sits = {q["sit"] for q in s.exam}
        both = train_sits & exam_sits
        if both:
            raise AssertionError(f"{s.enc} 训练与题库局面重叠：{both}")
        for i, q in enumerate(s.qa):
            qa.append(
                {
                    "completion": [{"content": q["a"], "role": "assistant"}],
                    "id": f"merged_v5/boss/{s.enc}/{q['sit']}/{q['n']}/{i}",
                    "loss_mode": "completion_only",
                    "metadata": {
                        "answer_format": "natural",
                        "category": "monsters",
                        "entity_id": s.enc,
                        "game_version": VERSION,
                        "question_type": f"boss_{q['qtype']}",
                        "template_split": "train",
                        "source_class": "mechanism",
                        "origin": "merged_v5/boss_mechanics",
                        "boss_mechanic": s.enc,
                        "situation": q["sit"],
                        "handcrafted": q["qtype"] == "handcrafted",
                        **({"intent": q["intent"]} if q.get("intent") else {}),
                        **(
                            {"answer_value": q["short"]}
                            if q.get("short") is not None
                            else {}
                        ),
                        "answer_sources": [
                            {
                                "kind": "engine_execution",
                                "detail": "原生建局＋合法动作（boss_cases），源码核对见 checks.json",
                            }
                        ],
                    },
                    "prompt": [
                        {"content": TRAIN_SYSTEM, "role": "system"},
                        {"content": q["q"], "role": "user"},
                    ],
                    "sample_type": "qa",
                }
            )
        for i, q in enumerate(s.exam):
            form = exam_form(q, f"{s.enc}|{q['sit']}")
            row: Record = {
                "answer": form["answer"],
                "category": "monsters",
                "entity_id": s.enc,
                "id": f"exam/merged_v5_boss/{s.enc}/{q['sit']}/{i}",
                "metadata": {
                    "game_version": VERSION,
                    "template_split": "exam",
                    "source_class": "mechanism",
                    "origin": "merged_v5/boss_mechanics",
                    "exam_skill": "boss_mechanic",
                    "template_seen": "unseen",
                    "boss_mechanic": s.enc,
                    "situation": q["sit"],
                    "kind": q["qtype"],
                    "handcrafted": q["qtype"] == "handcrafted",
                    **({"intent": q["intent"]} if q.get("intent") else {}),
                    **({"steps_reference": q["steps"]} if q.get("steps") else {}),
                    "training_eligible": False,
                    "form": form["form"],
                    **form["meta"],
                    "answer_sources": [
                        {
                            "kind": "engine_execution",
                            "detail": "原生建局＋合法动作（boss_cases）",
                        }
                    ],
                },
                "question": form["question"],
                "question_type": "boss_mechanic",
                "system_prompt": form["system"],
            }
            if form["choices"]:
                row["choices"] = form["choices"]
            ex.append(row)
    tq = {_norm(r["prompt"][1]["content"]) for r in qa}
    dup = [r["question"] for r in ex if _norm(r["question"]) in tq]
    if dup:
        raise AssertionError(f"训练与题库题面重复：{dup[:3]}")
    return qa, ex


def merged_v4_overlap(qa: list[Record], ex: list[Record]) -> Record:
    """与已冻结 merged_v4 题库的题面重复（只读，不改 merged_v4）。"""
    path = ROOT / "data/knowledge/v0/merged_v4/exam.jsonl"
    if not path.exists():
        return {"checked": False}
    v4 = set()
    with path.open() as f:
        for line in f:
            v4.add(_norm(json.loads(line)["question"]))
    return {
        "checked": True,
        "train_in_v4_exam": sum(_norm(r["prompt"][1]["content"]) in v4 for r in qa),
        "exam_in_v4_exam": sum(_norm(r["question"]) in v4 for r in ex),
    }


# ---------------------------------------------------------------- 文档


def _cell(items: list[str]) -> str:
    return "<br>".join(items)


def write_doc(secs: list[Sec], counts: dict[str, tuple[int, int]]) -> str:
    circled = "①②③④⑤⑥⑦⑧⑨⑩"
    lines = [
        "# 首领机制一览",
        "",
        (
            "v0.111.0 全部12个首领遭遇与12个精英遭遇的特殊机制。每一条都先读上游源码（`third_party/spire-mentor/sts2-rs/crates/sts2-content/src/monsters/` 与 `sts2-core`）列出条件分支和能力钩子，"
            "再用原生对局（`build_scenario_state` 建局、只走合法动作，进阶0与10，行动循环3个种子）实测；逐项核对见 [首领机制核对表](首领机制核对表.md)。"
            "数据在 `data/knowledge/v0/merged_v5_work/boss/`，由 `merged_v5` 并入知识数据；单独重建 `uv run python -m datagen.knowledge.boss_mechanics`。"
        ),
        "",
        (
            "进阶10的第三幕有两个首领：地图在第一个首领上方多一个首领节点，打完第一个（不给奖励）接着打第二个（上游 `run_manager.rs` 的 DoubleBoss）；"
            "每场战斗内部的机制与单独遇到时相同，本页第三幕首领的进阶10数值都在战斗内实测（行动循环3个种子）。整局双首领的路线本页未复现。"
        ),
        "",
        "## 关键特征清单",
        "",
        "“用户指出”为用户点到的机制，“源码发现”为对照源码另外找出的、该敌人独有或显著的机制。进阶差异写作“x（进阶10为y）”。",
        "",
        "| 遭遇 | 幕 | 关键特征 | 来源 | 引擎实测 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in secs:
        feats = [f"{circled[i]}{f.text}" for i, f in enumerate(s.features)]
        lines.append(
            f"| {s.title}（{s.room}） | {s.act} | {_cell(feats)} | {_cell([circled[i] + f.origin for i, f in enumerate(s.features)])} | "
            f"{_cell([circled[i] + f.verdict for i, f in enumerate(s.features)])} |"
        )
    lines += [
        "",
        "## 问答与题库数量",
        "",
        "| 遭遇 | 幕 | 特殊机制关键词 | 新增问答 | 题库题数 |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for s in secs:
        kw = "、".join(dict.fromkeys(re.findall(r"「([^」]+)」", s.summary)))[:60]
        lines.append(
            f"| {s.title} | {s.act} | {kw} | {counts[s.enc][0]} | {counts[s.enc][1]} |"
        )
    allc = [(s, c) for s in secs for c in s.confirm]
    lines += ["", "## 请确认（汇总）", ""]
    lines += [f"- {s.title}：{c}" for s, c in allc] or ["- 无"]
    for s in secs:
        act = s.act.replace("（", "·").replace("）", "")
        lines += [
            "",
            f"## {s.title}｜{act}｜{s.room}",
            "",
            f"**{s.summary}**",
            "",
            "特殊机制：",
        ]
        lines += [f"- {r}" for r in s.rules]
        lines += ["", "招式："]
        lines += [f"- {m}" for m in s.moves]
        lines += ["", "循环：" + "；".join(s.cycle), "", "请确认："]
        lines += [f"- {c}" for c in s.confirm] or ["- 无（引擎行为与牌面、源码一致）"]
        lines += ["", "样例问答（手工精选题优先）："]
        picks = [(q, a) for q, a, _ in s.handpicked[:3]]
        picks += s.samples[: max(0, 3 - len(picks))]
        for q, a in picks:
            lines.append(f"- 问：{q}  答：{a}")
    return "\n".join(lines) + "\n"


def write_hand_doc(secs: list[Sec]) -> str:
    n_tr = sum(1 for s in secs for q in s.qa if q["qtype"] == "handcrafted")
    n_ex = sum(1 for s in secs for q in s.exam if q["qtype"] == "handcrafted")
    lines = [
        "# 首领手工题精选",
        "",
        (
            f"每道题是一个具体战斗局面，围绕“这个敌人独有的机制会让哪个数值随玩家操作而变”出题；局面在引擎里原生复现（合法动作推进），答案由引擎执行得到。"
            f"手工题共训练{n_tr}道、题库{n_ex}道（`handcrafted=true`），题库局面不出现在训练里。下面每个遭遇挑3道（不同局面），附出题意图。"
            "生成：`uv run python -m datagen.knowledge.boss_mechanics`，代码在 `datagen/knowledge/boss_hand.py`。"
        ),
    ]
    for s in secs:
        if not s.handpicked:
            continue
        lines += ["", f"## {s.title}"]
        seen: set[str] = set()
        k = 0
        for q, a, intent in s.handpicked:
            if intent in seen:
                continue
            seen.add(intent)
            k += 1
            lines += [
                "",
                f"{k}. **问**：{q}",
                f"   **答**：{a}",
                f"   **出题意图**：{intent}",
            ]
            if k >= 3:
                break
    return "\n".join(lines) + "\n"


def write_check_doc(secs: list[Sec]) -> str:
    n = sum(len(s.checks) for s in secs)
    bad = [(s, c) for s in secs for c in s.checks if not c.ok]
    lines = [
        "# 首领机制核对表",
        "",
        f"共{n}项：源码或数据库给出的预期值与原生对局实测逐项比较；不一致{len(bad)}项。生成：`uv run python -m datagen.knowledge.boss_mechanics`。",
        "",
    ]
    for s in secs:
        lines += [
            f"## {s.title}",
            "",
            "| 核对项 | 依据 | 预期 | 实测 | 结论 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for c in s.checks:
            lines.append(
                f"| {c.item} | {c.source} | {_fmt(c.expected)} | {_fmt(c.observed)} | {'一致' if c.ok else '不一致'} |"
            )
        lines.append("")
    return "\n".join(lines)


def _fmt(x: Any) -> str:
    t = json.dumps(x, ensure_ascii=False, default=str) if not isinstance(x, str) else x
    return t.replace("|", "／")[:160]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument(
        "--obs", type=Path, default=None, help="复用已有 observations.json（调试用）"
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=OUT,
        help="输出目录（默认 merged_v5_work/boss；merged_v5_boss 已冻结，不能写入）",
    )
    ap.add_argument("--no-docs", action="store_true", help="不改写 log/ 下的三份文档")
    args = ap.parse_args(argv)
    out = args.out
    if out.resolve() == FROZEN.resolve():
        raise SystemExit(f"{FROZEN} 已冻结；请用 --out 指定新目录")
    obs = json.loads(args.obs.read_text()) if args.obs else observe(args.workers)
    secs = sections(obs)
    qa, ex = rows(secs)
    counts = {s.enc: (len(s.qa), len(s.exam)) for s in secs}
    out.mkdir(parents=True, exist_ok=True)
    (out / "observations.json").write_text(
        json.dumps(obs, ensure_ascii=False, default=str)
    )
    with (out / "qa.jsonl").open("w") as f:
        for r in qa:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "exam.jsonl").open("w") as f:
        for r in ex:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    facts = [
        {
            "encounter": s.enc,
            "title": s.title,
            "act": s.act,
            "room": s.room,
            "summary": s.summary,
            "features": [vars(f) for f in s.features],
            "rules": s.rules,
            "moves": s.moves,
            "cycle": s.cycle,
            "confirm": s.confirm,
        }
        for s in secs
    ]
    (out / "facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1))
    checks = [
        {"encounter": s.enc, **vars(c), "ok": c.ok} for s in secs for c in s.checks
    ]
    (out / "checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=1, default=str)
    )
    failed = [c for c in checks if not c["ok"]]
    report: Record = {
        "train": len(qa),
        "exam": len(ex),
        "train_by_type": dict(Counter(r["metadata"]["question_type"] for r in qa)),
        "exam_by_type": dict(Counter(r["metadata"]["kind"] for r in ex)),
        "per_encounter": {k: {"train": v[0], "exam": v[1]} for k, v in counts.items()},
        "checks": len(checks),
        "checks_failed": failed,
        "features": dict(
            Counter(f"{f.origin}/{f.verdict}" for s in secs for f in s.features)
        ),
        "confirm": {s.enc: s.confirm for s in secs if s.confirm},
        "train_exam_question_overlap": 0,
        "exam_unnatural_moved_to_train": list(boss_round2.MOVED_FROM_EXAM),
        "merged_v4_overlap": merged_v4_overlap(qa, ex),
    }
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, default=str)
    )
    if not args.no_docs:
        DOC.write_text(write_doc(secs, counts))
        CHECK_DOC.write_text(write_check_doc(secs))
        HAND_DOC.write_text(write_hand_doc(secs))
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("train", "exam", "checks", "features", "merged_v4_overlap")
            },
            ensure_ascii=False,
        )
    )
    print("不一致核对项：", len(failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
