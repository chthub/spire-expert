"""知识数据 merged_v6：名称与文字全部以游戏本体为准，修第四轮暴露的数据与题库问题。

``uv run python -m datagen.knowledge.merged_v6 [--force] [--reuse-work]`` 生成 ``data/knowledge/v0/merged_v6/``。
输入为冻结的 merged_v5（及 merged_v5_work 的引擎中间结果，只读）；首领专题用已改正取名的生成器重跑到
``data/knowledge/v0/merged_v6_work/boss``；结算时机等新增引擎实测也放在 merged_v6_work。

相对 v5 的改动见 ``log/知识数据_merged_v6.md``：
1. 名称：上游文本里旧生成器写的非官方名按 id 改成官方名（terminology），改不了的整条去掉；构建门禁：
   术语阻断级为 0、修正前数据库的占位文字为 0，否则构建失败。
2. 数据库修正的连带更新（能力描述、临时能力名、残杀千足虫／实验体名称、实验体生命）。
3. 相近牌辨析改为先写算式；伤害算式统一分步写法；敌人“完整效果”拆成小题；金标分布再平衡；
   机制与组合题训练答案统一为“规则→应用→结论”。
4. 首领手工题按审计清单返工（重跑生成器）；结算时机（打出时／打出后）引擎实证题。
5. 意图别名、同义说法、招式命名规则、遭遇随机设定的知识；naming 标签。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from typing import Any

from datagen.knowledge import merged_v5 as V5
from datagen.knowledge import merged_v6_fix as F
from datagen.knowledge import merged_v6_new as N
from datagen.knowledge import terminology as T
from datagen.knowledge.merged_v3 import sources
from datagen.knowledge.merged_v3.build import (
    DOC_VARIANTS,
    canonical_qa_sha,
    count_tokens,
    write_jsonl,
)
from datagen.knowledge.merged_v3.exam import normalized

Record = dict[str, Any]
DATA = sources.DATA
ROOT = sources.ROOT
SRC = DATA / "merged_v5"
WORK5 = DATA / "merged_v5_work"
OUT = DATA / "merged_v6"
WORK = DATA / "merged_v6_work"
ROBUST = DATA / "robust_v1" / "exam.jsonl"
GOLD = ROOT / "data/eval/gold_v1/draft.jsonl"
DB_FIX_COMMIT = "b4421bf"  # 以游戏本地化修正数据库的提交；其父提交为修正前数据库

read = V5.read
_h = V5._h  # pyright: ignore[reportPrivateUsage]
_rng = V5._rng  # pyright: ignore[reportPrivateUsage]

# 修正前数据库遗留的占位文字：构建门禁，出现即失败。
PLACEHOLDERS = {
    "[Amount]": r"\[Amount\]",
    "中文里的 this creature": r"[一-鿿]\s*this creature|this creature\s*[一-鿿]",
    "Temporary Strength": r"Temporary Strength",
    "Temporary Dexterity": r"Temporary Dexterity",
    "Temporary Focus": r"Temporary Focus",
    "#C14": r"#C14",
    "TODO": r"\bTODO\b",
}


# ---------------------------------------------------------------- 数据库修正的连带更新


def db_fix_pairs() -> list[tuple[str, str]]:
    """修正前数据库的能力描述 → 修正后（中英），按长度降序；只取 6 个字符以上的整句。"""
    cache = WORK / "db_fix_pairs.json"
    if cache.exists():
        return [tuple(x) for x in json.loads(cache.read_text())]  # type: ignore[misc]
    old = json.loads(
        subprocess.run(
            ["git", "show", f"{DB_FIX_COMMIT}^:gamedb/v0.111.0/powers.json"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout
    )  # fmt: skip
    new = {r["id"]: r for r in json.loads((ROOT / "gamedb/v0.111.0/powers.json").read_text())}
    pairs: dict[str, str] = {}
    for r in old:
        n = new.get(r["id"])
        if not n:
            continue
        for lang in ("zhs", "eng"):
            a, b = (r.get("desc") or {}).get(lang), (n.get("desc") or {}).get(lang)
            if isinstance(a, str) and isinstance(b, str) and a != b and len(a) >= 6:
                pairs[a.rstrip("。.")] = b.rstrip("。.")
    out = sorted(pairs.items(), key=lambda kv: -len(kv[0]))
    WORK.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    return out


def db_fix_text(text: str, pairs: list[tuple[str, str]], stats: Counter[str]) -> str:
    for a, b in pairs:
        if a in text:
            stats["db_desc_replaced"] += text.count(a)
            text = text.replace(a, b)
    return text


# ---------------------------------------------------------------- 逐条修正


def entity_of(rec: Record) -> str | None:
    m = rec.get("metadata", {})
    return rec.get("entity_id") or m.get("entity_id")


def fix_records(rows: list[Record], where: str, pairs: list[tuple[str, str]], stats: Counter[str], drops: Counter[tuple[str, str]], *, style_q: bool = True) -> list[Record]:
    out = []
    for r in rows:
        ent0 = entity_of(r)
        txt = F.rename_text(F.all_text(r), ent0)
        if where == "entity_documents":
            # 实体文档整篇保留：给无标题招式起的名字换成不带数值的意图与效果描述
            F.map_record_text(r, lambda _f, t, e=ent0: F.coined_to_description(t, e))
            txt = F.rename_text(F.all_text(r), ent0)
        bad = F.drop_terms_in(txt)
        _, opt_bad = F.event_option_fix(txt, ent0)
        if opt_bad and where != "entity_documents":
            drops[(where, "事件选项不是游戏里的选项名")] += 1
            continue
        if bad:
            drops[(where, "游戏里没有名字的招式／能力被起了名：" + "、".join(sorted(set(bad))[:3]))] += 1
            continue
        ent = entity_of(r)
        keep_q = _h("styleq", r.get("id")) % 10 == 0  # 一成问法保留同义说法
        # 意图别名题要原样引用战斗观察的标签（如“眩晕”），不做通用用语替换
        no_style = (r.get("question_type") or r.get("metadata", {}).get("question_type")) == "intent_alias"

        def fn(field: str, text: str, ent: str | None = ent, keep_q: bool = keep_q, no_style: bool = no_style) -> str:
            t = F.event_option_fix(F.rename_text(text, ent), ent)[0]
            t = db_fix_text(t, pairs, stats)
            if no_style:
                return t
            if field in ("answer", "completion", "choice", "document") or (style_q and not keep_q):
                t = F.style_text(t)
            if field in ("completion", "answer", "document"):
                t = F.stepwise(t, stats)
            return t

        before = json.dumps(r, ensure_ascii=False, sort_keys=True)
        F.map_record_text(r, fn)
        if json.dumps(r, ensure_ascii=False, sort_keys=True) != before:
            stats[f"{where}_changed"] += 1
        out.append(r)
    return out


# ---------------------------------------------------------------- 相近牌辨析（C1）


def similar_rows(facts: list[Record]) -> tuple[list[Record], list[Record], Record]:
    """训练与题库都要求先写算式再给结果；纯数值作答只留少量对照（answer_without_steps=true）。"""
    from datagen.knowledge.merged_v3 import calc

    rows: list[Record] = []
    items: list[Record] = []
    stats: Counter[str] = Counter()
    for f in facts:
        a, b = f["a"], f["b"]
        na, nb = calc.card_name(a), calc.card_name(b)
        (fa, va), (fb, vb) = f["va"], f["vb"]
        fa, fb = F.stepwise(fa, stats), F.stepwise(fb, stats)
        diff = va - vb
        ck = json.dumps(f["cond"], sort_keys=True)
        key = f"{a}/{b}/{V5.hashlib.sha256(ck.encode()).hexdigest()[:8]}"
        meta = {
            "source_class": "base",
            "origin": "merged_v6/similar",
            "category": "cards",
            "entity_id": a,
            "pair_entity_id": b,
            "card_ids": [a, b],
            "question_type": "similar_pair",
            "condition": f["cond"],
            "fact_key": f"similar/{key}",
            "source": "engine_execution",
        }
        k = F.style_text(f["k"])
        A, B = f"未升级的{na}", f"未升级的{nb}"
        steps = f"{na}：{fa}，打掉{va}点；{nb}：{fb}，打掉{vb}点；差值：{va}－{vb}＝{diff}"
        if f["split"] == "train":
            verdict = "两张一样" if diff == 0 else f"{na if diff > 0 else nb}多{abs(diff)}点"
            rows.append(
                V5.natural_row(
                    f"merged_v6/similar/{key}/natural",
                    f"{k}，对没有格挡的敌人分别打出{A}和{B}，各让它掉多少血？哪张多、多多少？先写算式再给结论。",
                    f"规则：力量先加到每次伤害上，再依次乘虚弱、易伤等倍率，最后向下取整；多段攻击每段单独算。\n应用：{steps}。\n结论：{verdict}。",
                    {**meta, "answer_value": diff},
                )
            )
            rows.append(
                V5.protocol_row(
                    f"merged_v6/similar/{key}/calc",
                    f"{k}；对没有格挡的单个敌人分别打出{A}和{B}，前一张比后一张多打多少（少则写负数）？先写算式，最后一行只写结果数字。",
                    diff,
                    "calc",
                    meta,
                    formula=steps,
                )
            )
            if _h("simctrl", key) % 4 == 0:  # 对照：不写算式直接给数值
                rows.append(
                    V5.protocol_row(
                        f"merged_v6/similar/{key}/number",
                        f"{k}，{A}比{B}多造成多少伤害（少则为负数）？",
                        diff,
                        "number",
                        meta | {"answer_without_steps": True},
                    )
                )
            continue
        emeta = {**meta, "exam_skill": "calc_multi", "steps": 3}
        for drop in ("question_type", "category", "entity_id"):
            emeta.pop(drop)
        common: Record = {"category": "cards", "entity": a, "qtype": "similar_pair"}
        eid = f"merged_v6/exam/similar/{key}"
        stem = f"{k}；分别对没有格挡的单个敌人打出{A}和{B}。"
        if _h("simform6", key) % 7 == 0:
            items.append(
                V5.exam_record(eid, stem + "两者伤害相差多少？写前者减后者的差（可为负数）。", diff, "number", emeta | {"answer_without_steps": True}, **common)
            )
        else:
            ask = ("前者比后者多造成多少伤害（少则为负数）？" if _h("simask", key) % 2 else f"{A}造成多少伤害？")
            gold = diff if "前者" in ask else va
            item = V5.exam_record(eid, stem + ask, gold, "calc", emeta, **common)
            item["question"] = item["question"].replace(V5.CALC_HINT, "先写出两张牌各自的算式，最后一行只写结果数字。")
            items.append(item)
    return rows, items, dict(stats)


# ---------------------------------------------------------------- 敌人“完整效果”拆成小题（C3）

SPAWN = re.compile(r"出生时(?P<p>[^；。]+?)的层数(?P<n>\d+)")


def split_monster_effect(items: list[Record]) -> tuple[list[Record], Record]:
    out: list[Record] = []
    made = dropped = 0
    for i in items:
        if not (i.get("category") == "monsters" and i.get("question_type") == "effect"):
            out.append(i)
            continue
        dropped += 1
        ent = i["entity_id"]
        try:
            name = T.monster_name(ent)
        except KeyError:
            continue
        parts = dict(re.findall(r"A(\d+)：([^A]+?)(?= A\d+：|$)", str(i["answer"])))
        a0 = {m["p"]: int(m["n"]) for m in SPAWN.finditer(parts.get("0", ""))}
        a10 = {m["p"]: int(m["n"]) for m in SPAWN.finditer(parts.get("10", ""))}
        for asc, vals in ((0, a0), (10, a10)):
            for p, n in vals.items():
                if asc == 10 and a0.get(p) == n:
                    continue
                meta = {k: v for k, v in i["metadata"].items() if k not in ("form", "answer_policy")}
                meta.update(origin="merged_v6/monster_spawn_power", fact_key=f"spawn/{ent}/{p}/{asc}")
                out.append(
                    V5.exam_record(
                        f"merged_v6/exam/monster_spawn/{ent}/{asc}/{_h(p) % 10_000}",
                        f"进阶{asc}时，{name}刚出场时身上的{p}有多少层？",
                        n,
                        "number",
                        meta,
                        category="monsters",
                        entity=ent,
                        qtype="spawn_power",
                        character=i.get("character"),
                    )
                )
                made += 1
    return out, {"monster_effect_removed": dropped, "spawn_power_items": made}


# ---------------------------------------------------------------- 金标分布再平衡（C4）


def rebalance(items: list[Record]) -> tuple[list[Record], Record]:
    rep: Counter[str] = Counter()
    out: list[Record] = []
    seen_hp: set[tuple[str, str]] = set()
    for i in items:
        qt = i.get("question_type")
        q = i["question"]
        if qt == "rule" and i.get("category") == "cards" and isinstance(i["answer"], bool):
            m = re.match(r"^判断下述说法是否成立：(.+?)(未升级时|升级后)具有不能主动打出的限制。$", q)
            if m and _h("flip", i["id"]) % 2:
                i["question"] = f"判断下述说法是否成立：{m[1]}{m[2]}可以被主动打出。"
                i["answer"] = not i["answer"]
                i["metadata"]["rebalanced"] = "negated"
                rep["rule_negated"] += 1
            m = re.match(r"^判断下述说法是否成立：(.+?)(未升级时|升级后)采用X费用。$", q)
            if m and _h("flip", i["id"]) % 2:
                i["question"] = f"判断下述说法是否成立：{m[1]}{m[2]}的耗能是固定数值，不是X费。"
                i["answer"] = not i["answer"]
                i["metadata"]["rebalanced"] = "negated"
                rep["xcost_negated"] += 1
        elif qt == "unplayable" and isinstance(i["answer"], bool):
            m = re.match(r"^判断正误：(.+?)(未升级时|升级后)允许玩家主动打出。$", q)
            if m and _h("flipu", i["id"]) % 2:
                i["question"] = f"判断正误：{m[1]}{m[2]}{T.official_name('UNPLAYABLE', 'keyword')}。"
                i["answer"] = not i["answer"]
                i["metadata"]["rebalanced"] = "negated"
                rep["unplayable_negated"] += 1
        elif qt == "hp_values":
            key = (str(i["entity_id"]).removesuffix("_FRONT").removesuffix("_MIDDLE").removesuffix("_BACK"), json.dumps(i["answer"]))
            if key in seen_hp:
                rep["hp_values_dedup_removed"] += 1
                continue
            seen_hp.add(key)
        out.append(i)
    return out, dict(rep)


# ---------------------------------------------------------------- 规则→应用→结论（C5）


def mechanism_causal_rows(qa: list[Record]) -> tuple[list[Record], Record]:
    rows, kinds = V5.mechanism_causal_rows(qa)
    out = []
    for r in rows:
        r["id"] = r["id"].replace("merged_v5/", "merged_v6/", 1)
        r["metadata"]["origin"] = "merged_v6/mechanism_causal"
        a = r["completion"][0]["content"]
        q = V5.train_question(r)
        k = r["metadata"]["causal_kind"]
        if k == "why":
            rule = a.removeprefix("因为").split("。所以")[0]
            concl = a.split("。所以", 1)[1] if "。所以" in a else a
            a2 = f"规则：{rule}。\n应用：题中的情形正属于这条规则所说的情况。\n结论：{concl}"
        elif k == "contrast":
            body, _, rule = a.partition("依据：")
            a2 = f"规则：{rule.strip()}\n应用：{body.strip()}\n结论：两种情形按同一条规则得出不同结果，如上。"
        else:
            if "依据：" in a:
                body, _, rule = a.partition("依据：")
                head, _, why = body.partition("。")
                a2 = f"规则：{rule.strip()}\n应用：{why.strip() or '按这条规则，题中说法与实际不符。'}\n结论：{head}。"
            else:
                head, _, rule = a.partition("。")
                a2 = f"规则：{rule.strip()}\n应用：按这条规则重新得出结果。\n结论：{head}。"
        r["completion"][0]["content"] = a2
        out.append(r)
        del q
    return out, kinds


def restructure_answers(qa: list[Record], stats: Counter[str]) -> None:
    for r in qa:
        m = r["metadata"]
        if m.get("exam_protocol"):
            continue
        a = r["completion"][0]["content"]
        if a.startswith(("{", "规则：")):
            continue
        cls = str(m.get("source_class"))
        new = None
        if cls in ("combo_l1", "combo_l4"):
            if "没有区别" in a and re.search(r"因此(?:多|少)了", a):
                r["metadata"]["_drop"] = "上游答案自相矛盾（说没有区别又说结果多了）"
                continue
            new = F.restructure_combo(a)
        elif cls in ("combo_l2", "combo_l3") and len(a.splitlines()) == 1:
            new = F.restructure_solver(a)
        if new:
            r["completion"][0]["content"] = new
            stats[f"restructured/{cls}"] += 1


# ---------------------------------------------------------------- 第二批敌人：起始招式的随机性（更正）

ROTATION_ENTITIES = {
    "DECIMILLIPEDE_SEGMENT",
    "DECIMILLIPEDE_SEGMENT_FRONT",
    "DECIMILLIPEDE_SEGMENT_MIDDLE",
    "DECIMILLIPEDE_SEGMENT_BACK",
    "SCROLL_OF_BITING",
    "TWO_TAILED_RAT",
    "CORPSE_SLUG",
}


def fix_rotation_claims(qa: list[Record], facts: list[Record], stats: Counter[str]) -> None:
    """第二批“开场编号 0／1／2 分别从……开始”的答案：补上遭遇开始时随机抽起点、各只依次错开的事实。"""
    by = {}
    for f in facts:
        by.setdefault(f["monster"], f)
    for r in qa:
        m = r["metadata"]
        ent = m.get("entity_id")
        if ent not in ROTATION_ENTITIES or m.get("source_class") != "batch2":
            continue
        a = r["completion"][0]["content"]
        if "开场编号" not in a and "开场动作错开" not in a:
            continue
        f = by.get(ent.removesuffix("_FRONT").removesuffix("_MIDDLE").removesuffix("_BACK"))
        if not f:
            continue
        add = f"实战中开场编号不是按位置固定的：{N.rotation_text(f)}。"
        if a.startswith("{"):
            continue
        r["completion"][0]["content"] = a.rstrip() + add
        stats["rotation_claims_fixed"] += 1


# ---------------------------------------------------------------- 标签与重叠


def move_titles() -> list[str]:
    out = set()
    for e in T.terms().get("move_map", []):
        for mv in e["moves"]:
            t = mv.get("title_zhs")
            if t and len(t) >= 2:
                out.add(t)
    # 与卡牌、能力同名的招式名不作判定（题面里多半指卡牌或能力）
    others = {r["zhs"] for r in T.terms()["terms"] if r["category"] in ("card", "power", "relic", "potion", "keyword", "monster")}
    return sorted(out - others, key=len, reverse=True)


def naming_tag(text: str, titles: list[str]) -> bool:
    return any(t in text for t in titles)


def gold_signatures() -> list[tuple[frozenset[str], tuple[int, ...]]]:
    sigs = []
    for line in GOLD.read_text().splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        names = frozenset(t["zhs"] for t in g["terms"] if t["category"] in ("monster", "card", "encounter"))
        nums = tuple(sorted(int(x) for x in re.findall(r"\d+", g["question"])))
        sigs.append((names, nums))
    return sigs


def gold_overlap(text: str, sigs: list[tuple[frozenset[str], tuple[int, ...]]]) -> bool:
    nums = tuple(sorted(int(x) for x in re.findall(r"\d+", text)))
    for names, gnums in sigs:
        if names and all(n in text for n in names) and nums == gnums:
            return True
    return False


# ---------------------------------------------------------------- 主流程


def build(force: bool = False, reuse: bool = False, workers: int = 40) -> Record:
    if OUT.exists() and any(OUT.iterdir()):
        if not force:
            raise SystemExit(f"{OUT} 非空；重建请加 --force")
        assert str(OUT).endswith("data/knowledge/v0/merged_v6"), OUT
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    report: Record = {}
    stats: Counter[str] = Counter()
    drops: Counter[tuple[str, str]] = Counter()
    qa = read(SRC / "qa.jsonl")
    exam = read(SRC / "exam.jsonl")
    mid_ids = [i["id"] for i in read(SRC / "mid_exam.jsonl")]
    exam_en = read(SRC / "exam_en.jsonl")
    entity_docs = read(SRC / "entity_documents.jsonl")
    engine_docs = read(SRC / "engine_documents.jsonl")
    holdout = {c["id"] for c in json.loads((SRC / "holdout_cards.json").read_text())["cards"]}
    report["input"] = {"qa": len(qa), "exam": len(exam), "mid": len(mid_ids), "exam_en": len(exam_en)}

    # 1. 首领专题：用改正后的生成器重跑（旧首领条目整体替换）
    boss_dir = WORK / "boss"
    if not (reuse and (boss_dir / "exam.jsonl").exists()):
        from datagen.knowledge import boss_mechanics

        boss_mechanics.main(["--out", str(boss_dir), "--workers", str(min(workers, 32))])
    boss_qa, boss_exam = V5.boss_data(boss_dir)
    for r in boss_qa + boss_exam:
        r["metadata"]["origin"] = "merged_v6/boss_mechanics"
    old_boss = sum(1 for r in qa if r["metadata"].get("source_class") == "boss")
    qa = [r for r in qa if r["metadata"].get("source_class") != "boss"]
    exam = [i for i in exam if i["metadata"].get("source_class") != "boss"]
    report["boss"] = {"v5_train_removed": old_boss, "train": len(boss_qa), "exam": len(boss_exam)}

    # 2. 相近牌辨析：去掉 v5 的，按新形式重出（引擎事实沿用 v5 工作目录的实测缓存）
    sim_facts = json.loads((WORK5 / "similar.json").read_text())
    sim_new, sim_items, sim_stats = similar_rows(sim_facts)
    qa = [r for r in qa if r["metadata"].get("origin") != "merged_v5/similar" and not str(r["metadata"].get("protocol_from", "")).startswith("merged_v5/similar")]
    exam = [i for i in exam if i.get("question_type") != "similar_pair"] + sim_items
    report["similar_pair"] = {"train_rows": len(sim_new), "exam": len(sim_items), "exam_forms": dict(Counter(i["metadata"]["form"] for i in sim_items)), "without_steps_exam": sum(bool(i["metadata"].get("answer_without_steps")) for i in sim_items), "without_steps_train": sum(bool(r["metadata"].get("answer_without_steps")) for r in sim_new), **sim_stats}

    # 3. 机制因果：重出为“规则→应用→结论”
    mc_new, report["mechanism_causal"] = mechanism_causal_rows(qa)
    qa = [r for r in qa if r["metadata"].get("origin") != "merged_v5/mechanism_causal" and not str(r["metadata"].get("protocol_from", "")).startswith("merged_v5/mechanism_causal")]

    # 4. 名称、数据库连带、通用用语、算式分步（上游冻结文本）
    pairs = db_fix_pairs()
    qa = fix_records(qa, "qa", pairs, stats, drops)
    exam = fix_records(exam, "exam", pairs, stats, drops)
    exam_en = fix_records(exam_en, "exam_en", pairs, stats, drops)
    entity_docs = fix_records(entity_docs, "entity_documents", pairs, stats, drops, style_q=False)
    report["text_fix"] = dict(stats)
    stats.clear()

    # 5. 第二批：起始招式随机性的更正；组合与机制答案结构
    rot_facts = N.rotation_facts()
    fix_rotation_claims(qa, rot_facts, stats)
    restructure_answers(qa, stats)
    for r in qa:
        if r["metadata"].get("_drop"):
            drops[("qa", r["metadata"]["_drop"])] += 1
    qa = [r for r in qa if not r["metadata"].get("_drop")]
    report["answer_structure"] = dict(stats)
    stats.clear()

    # 6. 题库：敌人完整效果拆题、金标再平衡
    exam, report["monster_effect_split"] = split_monster_effect(exam)
    exam, report["rebalance"] = rebalance(exam)

    # 7. 新增
    from datagen.knowledge import v6_timing

    tpath = WORK / "play_timing.json"
    if reuse and tpath.exists():
        tm = json.loads(tpath.read_text())
    else:
        tm = {"measured": v6_timing.measure_all(), "pairs": v6_timing.all_pairs()}
        tpath.write_text(json.dumps(tm, ensure_ascii=False) + "\n")
    pt_rows, pt_items, report["play_timing"] = v6_timing.timing_rows(tm["measured"], tm["pairs"])
    from datagen.knowledge import v6_synergy

    spath = WORK / "synergy.json"
    if reuse and spath.exists():
        sm = json.loads(spath.read_text())
    else:
        sm = v6_synergy.measure_all()
        spath.write_text(json.dumps(sm, ensure_ascii=False) + "\n")
    sy_new, sy_new_items, report["synergy"] = v6_synergy.synergy_rows(sm)
    in_rows, in_items = N.intent_rows()
    sy_rows, sy_items = N.synonym_rows()
    mn_rows, mn_items, report["move_naming"] = N.move_naming_rows()
    rd_rows, rd_items, report["encounter_random_table"] = N.randomness_rows()
    added = {
        "boss": boss_qa,
        "similar_pair": sim_new,
        "mechanism_causal": mc_new,
        "play_timing": pt_rows,
        "intent_alias": in_rows,
        "synonyms": sy_rows,
        "move_naming": mn_rows,
        "encounter_random": rd_rows,
        "synergy": sy_new,
    }
    for rows in added.values():
        for r in rows:
            r["metadata"].setdefault("game_version", V5.VERSION)
    new_exam = boss_exam + pt_items + in_items + sy_items + mn_items + rd_items + sy_new_items
    # 新条目同样过一遍通用用语与算式（名称本来就按 id 取）
    for rows in added.values():
        fixed = fix_records(rows, "new", [], stats, drops)
        rows[:] = fixed
    new_exam = fix_records(new_exam, "new_exam", [], stats, drops)
    exam += new_exam
    qa = qa + [r for rows in added.values() for r in rows]

    # 8. 训练去重、泄漏过滤、与 robust_v1／gold_v1 的重合
    robust = read(ROBUST)
    robust_q = {normalized(x["question"]) for x in robust}
    gold = [json.loads(x) for x in GOLD.read_text().splitlines() if x.strip()]
    gold_q = {normalized(g["question"]) for g in gold}
    sigs = gold_signatures()
    exam_q = {normalized(i["question"]) for i in exam}
    leak: Counter[str] = Counter()
    kept, seen = [], set()
    for r in qa:
        nq = normalized(V5.train_question(r))
        if nq in exam_q:
            leak["exam_verbatim"] += 1
            continue
        if nq in robust_q:
            leak["robust_verbatim"] += 1
            continue
        if nq in gold_q or gold_overlap(V5.train_question(r), sigs):
            leak["gold"] += 1
            continue
        k = (r["prompt"][1]["content"], r["completion"][0]["content"])
        if k in seen:
            leak["duplicate"] += 1
            continue
        seen.add(k)
        kept.append(r)
    qa = kept
    exam2 = []
    for i in exam:
        nq = normalized(i["question"])
        if nq in robust_q:
            leak["exam_robust_verbatim"] += 1
            continue
        if nq in gold_q or gold_overlap(i["question"], sigs):
            leak["exam_gold"] += 1
            continue
        exam2.append(i)
    exam = exam2
    report["filtered"] = dict(leak)
    if len({r["id"] for r in qa}) != len(qa):
        dup = [k for k, v in Counter(r["id"] for r in qa).items() if v > 1][:5]
        raise ValueError(f"训练样本 id 重复：{dup}")
    exam = [i for i in exam if not V5.drop_reason(i)]
    if len({i["id"] for i in exam}) != len(exam):
        dup = [k for k, v in Counter(i["id"] for i in exam).items() if v > 1][:5]
        raise ValueError(f"题库 id 重复：{dup}")

    # 9. 标签
    titles = move_titles()
    for item in exam:
        if item.get("system_prompt") is None:
            item.pop("system_prompt", None)
        item["character"] = item.get("character")
        V5.tag_exam(item, holdout, set())
        item["metadata"]["naming"] = naming_tag(item["question"] + json.dumps(item.get("choices") or {}, ensure_ascii=False), titles)
    for r in qa:
        r["metadata"]["naming"] = naming_tag(V5.train_question(r), titles)
    for i in exam_en:
        i.setdefault("character", None)
        i["metadata"]["language"] = "en"
        V5.tag_exam(i, holdout, set())
        i["metadata"]["language"] = "en"
        i["metadata"]["naming"] = False
    lookup = {i["id"]: i for i in exam}
    mid = [lookup[i] for i in mid_ids if i in lookup]
    v5_ids = {i["id"] for i in read(SRC / "exam.jsonl")}
    new_items = [i for i in exam if i["id"] not in v5_ids]
    mid += sorted(random.Random(20261117).sample(new_items, min(240, len(new_items))), key=lambda i: i["id"])
    mid = list({i["id"]: i for i in mid}.values())

    # 10. 门禁：术语阻断级为 0；修正前数据库的占位文字为 0
    gate: Record = {}
    for name, rows in (("qa", qa), ("exam", exam), ("mid_exam", mid), ("exam_en", exam_en), ("entity_documents", entity_docs)):
        res = T.scan_records(rows)
        blocking = [f for f in res["findings"] if f["kind"] in T.BLOCKING]
        ph = Counter(p for r in rows for p, rx in PLACEHOLDERS.items() if re.search(rx, T.record_text(r)))
        gate[name] = {
            "records": res["records"],
            "blocking_records": res["records_with_errors"],
            "blocking": [(f["term"], f["records"]) for f in blocking],
            "placeholders": dict(ph),
            "style_terms": {f["term"]: f["records"] for f in res["findings"] if f["kind"] == "style_term"},
        }
    report["term_gate"] = gate
    fails = {k: v for k, v in gate.items() if v["blocking_records"] or v["placeholders"]}
    if fails:
        (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        raise SystemExit("术语门禁未通过：" + json.dumps({k: (v["blocking"][:5], v["placeholders"]) for k, v in fails.items()}, ensure_ascii=False))

    # 11. 写出
    all_rows = qa + entity_docs + engine_docs
    tokens = count_tokens(all_rows)
    rows_by_file = {"qa.jsonl": qa, "entity_documents.jsonl": entity_docs, "engine_documents.jsonl": engine_docs}
    for name, rows in rows_by_file.items():
        write_jsonl(OUT / name, rows)
    qa_sha = canonical_qa_sha(qa)
    manifests = {
        variant: {
            "files": list(files),
            "samples": sum(len(rows_by_file[f]) for f in files),
            "tokens": sum(tokens[r["id"]] for f in files for r in rows_by_file[f]),
            "qa_sha256": qa_sha,
            "stage": "merged_v6/all_full",
            "trainer_ready": True,
        }
        for variant, files in DOC_VARIANTS.items()
    }
    (OUT / "config_manifests.json").write_text(json.dumps(manifests, ensure_ascii=False, indent=2) + "\n")
    shutil.copy(SRC / "holdout_cards.json", OUT / "holdout_cards.json")
    (OUT / "mixtures").mkdir()
    mixture_stats: Record = {}

    def save(m: Record) -> None:
        (OUT / "mixtures" / f"{m['name']}.json").write_text(json.dumps(m, ensure_ascii=False) + "\n")
        mixture_stats[m["name"]] = {k: v for k, v in m.items() if k != "ids"}

    filtered = {f: [r for r in rows if not (V5.is_application(r) and V5._involves(r, holdout))] for f, rows in rows_by_file.items()}  # pyright: ignore[reportPrivateUsage]
    for name in V5.MIXTURES:
        for variant in DOC_VARIANTS:
            m = V5.mixture(name, variant, rows_by_file, tokens)
            save(m)
            h = V5.mixture(name, variant, filtered, tokens)
            h["name"] = f"{m['name']}_holdout_cards"
            h["holdout_cards_file"] = "holdout_cards.json"
            h["removed_rows"] = m["stats"]["rows"] - h["stats"]["rows"]
            save(h)
    a_mix = V5.mixture("base_only", "qa_entity_code", rows_by_file, tokens, ("base", "boss"))
    a_mix["name"] = "base_only_en_ab_A"
    b_mix = V5.mixture("base_only", "qa_entity_code", rows_by_file, tokens)
    b_mix["name"] = "base_only_en_ab_B"
    for m in (a_mix, b_mix):
        m["comparison"] = "中英文对照：A＝第一批中文＋首领（不含英文），B＝A＋纯英文问答（与默认 base_only__qa_entity_code 相同）"
        save(m)
    exam_sha = write_jsonl(OUT / "exam.jsonl", exam)
    mid_sha = write_jsonl(OUT / "mid_exam.jsonl", mid)
    (OUT / "mid_exam_manifest.json").write_text(json.dumps({"size": len(mid), "mid_sha256": mid_sha, "exam_sha256": exam_sha, "revision": "merged_v6"}, ensure_ascii=False, indent=2) + "\n")
    write_jsonl(OUT / "exam_en.jsonl", exam_en)

    # 12. 报告与自检
    from eval.exam_report import baselines

    def bl(items: list[Record], key: str) -> Record:
        g: dict[str, list[Record]] = defaultdict(list)
        for i in items:
            g[str(V5_field(i, key))].append(i)
        return {k: {"n": len(v), **baselines(v)} for k, v in sorted(g.items())}

    report["baselines"] = {
        "by_question_type": bl(exam, "question_type"),
        "by_skill_form": bl(exam, "exam_skill,form"),
    }
    report["qa_rows"] = len(qa)
    report["qa_by_class"] = dict(Counter(r["metadata"]["source_class"] for r in qa))
    report["qa_canonical_sha256"] = qa_sha
    final: dict[str, list[Record]] = defaultdict(list)
    origin_of = {r["id"]: k for k, rows in added.items() for r in rows}
    for r in qa:
        k = origin_of.get(r["id"])
        if k:
            final[k].append(r)
    report["added"] = {k: {"rows": len(final[k]), "tokens": sum(tokens[r["id"]] for r in final[k])} for k in added}
    report["train_tokens_total"] = sum(tokens[r["id"]] for r in qa)
    report["max_row_tokens"] = max(tokens[r["id"]] for r in qa)
    report["exam"] = {
        "items": len(exam),
        "sha256": exam_sha,
        "mid": len(mid),
        "mid_sha256": mid_sha,
        "exam_en": len(exam_en),
        "by_skill": dict(Counter(i["metadata"].get("exam_skill") for i in exam)),
        "by_form": dict(Counter(i["metadata"]["form"] for i in exam)),
        "holdout_card": sum(i["metadata"]["holdout_card"] for i in exam),
        "boss": sum(1 for i in exam if i["metadata"]["boss_mechanic"]),
        "handcrafted": sum(i["metadata"]["handcrafted"] for i in exam),
        "naming": sum(i["metadata"]["naming"] for i in exam),
        "main_metric_false": sum(not i["metadata"]["main_metric"] for i in exam),
        "new_vs_v5": len(new_items),
    }
    report["naming_train"] = sum(r["metadata"]["naming"] for r in qa)
    report["drops"] = [{"where": w, "reason": r, "count": n} for (w, r), n in sorted(drops.items())]
    report["manifests"] = manifests
    report["mixtures"] = mixture_stats
    sc = V5.selfcheck(qa, exam)
    sc["robust_fact_overlap"] = robust_fact_overlap(qa, robust, read(SRC / "exam.jsonl"))
    sc["gold_overlap_after_filter"] = {
        "train": sum(1 for r in qa if normalized(V5.train_question(r)) in gold_q or gold_overlap(V5.train_question(r), sigs)),
        "exam": sum(1 for i in exam if normalized(i["question"]) in gold_q or gold_overlap(i["question"], sigs)),
    }
    sc["robust_verbatim_after_filter"] = {
        "train": sum(1 for r in qa if normalized(V5.train_question(r)) in robust_q),
        "exam": sum(1 for i in exam if normalized(i["question"]) in robust_q),
    }
    report["selfcheck"] = sc
    report["gold_self_eval"] = {"exam": V5.gold_self_eval(exam), "mid": V5.gold_self_eval(mid), "exam_en": V5.gold_self_eval(exam_en)}
    report["arithmetic_check"] = arithmetic_report(qa)
    report["forms"] = V5.form_table(qa, exam)
    report["samples"] = {k: V5.samples(v, 20, "v6" + k) for k, v in final.items() if v}
    report["samples"]["text_fixed"] = V5.samples([r for r in qa if r["metadata"].get("source_class") == "combo_l1" and "规则：" in r["completion"][0]["content"]], 20, "c5")
    report["exam_samples"] = {
        k: [(i["question"], i.get("choices"), i["answer"]) for i in random.Random(_h("ex6", k)).sample(v, min(20, len(v)))]
        for k, v in {
            "similar_pair": sim_items,
            "boss": boss_exam,
            "play_timing": pt_items,
            "synergy": sy_new_items,
            "intent_alias": in_items,
            "spawn_power": [i for i in exam if i.get("question_type") == "spawn_power"],
            "rebalanced": [i for i in exam if i["metadata"].get("rebalanced")],
            "encounter_random": rd_items,
        }.items()
        if v
    }
    (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def V5_field(item: Record, key: str) -> str:
    from eval.exam_report import field

    return "/".join(str(field(item, k)) for k in key.split(","))


def robust_fact_overlap(qa: list[Record], robust: list[Record], v5_exam: list[Record]) -> int:
    """robust_v1 的题由 v5 题库事实改写而来：训练的 fact_key 不得落在这些事实上。"""
    fk = {i["id"]: i["metadata"].get("fact_key") for i in v5_exam}
    rfacts = {fk.get(f) for x in robust for f in x["metadata"].get("fact_ids", [])} - {None}
    return sum(1 for r in qa if r["metadata"].get("fact_key") in rfacts)


def arithmetic_report(qa: list[Record]) -> Record:
    bad: Counter[str] = Counter()
    ex: list[str] = []
    for r in qa:
        errs = F.arithmetic_errors(r["completion"][0]["content"])
        if errs:
            bad[V5.category_of(r)] += 1
            if len(ex) < 20:
                ex.append(f"{r['id']}：{errs[0]}")
    return {"rows_with_errors": dict(bad), "examples": ex}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.knowledge.merged_v6")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reuse-work", action="store_true", help="复用 merged_v6_work 里的引擎中间结果")
    parser.add_argument("--workers", type=int, default=40)
    args = parser.parse_args(argv)
    report = build(force=args.force, reuse=args.reuse_work, workers=min(args.workers, 40))
    from datagen.knowledge import merged_v6_docs

    merged_v6_docs.write(report)
    print(json.dumps({k: report[k] for k in ("qa_rows", "qa_by_class", "exam", "selfcheck", "gold_self_eval")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
