"""知识数据 merged_v6_2：在冻结的 merged_v6_1 上做两处小修。

``uv run python -m datagen.knowledge.merged_v6_2 [--force]`` 生成 ``data/knowledge/v0/merged_v6_2/``，同时写
``log/知识数据_merged_v6_2.md``（与目录里的 DATA_CARD.md 同文）。输入 merged_v6_1 只读；不跑引擎。

1. X费是非题正反均衡：merged_v6_1 题库的“X 的耗能是固定数值，不是X费”几乎全是“成立”。题库对另一半牌（题库里问
   “采用X费用”的那一半）各补一道同类问法：“的耗能是X费，不是固定数值”（镜像）或“的耗能是固定的N费，不是X费”
   （N 取错的费用），金标由 ``gamedb`` 的 ``x_cost``／``cost``／``upgraded_cost`` 直接给出；训练集补同类问法的正反两面
   （措辞与题库不同，问过错费用的牌不再出费用变体）。新增题与新增训练行的 metadata 带 ``v62_added``，原有题一字不改。
2. 联动应用题与结算时机数值题的训练答案：末行由“结论：N。”改为只写数字（与 merged_v3/calc 等数值题一致，
   ``eval.knowledge_exam`` 的严格判分 ``calculation_last_line`` 可认），题面末尾补“先写出过程，最后一行只写结果数字。”。
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import shutil
from collections import Counter
from typing import Any

from datagen.knowledge import merged_v5 as V5
from datagen.knowledge import merged_v6 as M6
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
SRC = DATA / "merged_v6_1"
OUT = DATA / "merged_v6_2"
MARK = "v62_added"
read = V5.read
_h = V5._h  # pyright: ignore[reportPrivateUsage]

XCOST_Q = re.compile(r"^判断下述说法是否成立：(?P<name>.+?)(?P<up>未升级时|升级后)(?P<rule>采用X费用|的耗能是固定数值，不是X费)。$")
COST_TEXT = re.compile(r"耗能|费用")
LAST_LINE_HINT = "先写出过程，最后一行只写结果数字。"
LAST_LINE_ORIGINS = ("merged_v6_1/synergy", "merged_v6_1/play_timing_pair")
MID_ADD = 40


def cards() -> dict[str, Record]:
    return {c["id"]: c for c in json.loads((sources.ROOT / "gamedb/v0.111.0/cards.json").read_text())}


def base_cost(c: Record, up: bool) -> int:
    return c["upgraded_cost"] if up and c["upgraded_cost"] is not None else c["cost"]


def fixed_cost_ok(c: Record) -> bool:
    """可以问“耗能是固定的N费”的牌：非X费、可打出、不花辉星、牌面不提自身耗能变化。"""
    text = " ".join(str(c["desc"]["zhs"].get(k) or "") for k in ("base", "upgraded"))
    return not c["x_cost"] and c["cost"] >= 0 and "Unplayable" not in c["keywords"] and c["star_cost"] is None and not COST_TEXT.search(text)


def wrong_cost(n: int, key: str) -> int:
    return n + 1 if n == 0 or _h("v62wc", key) % 2 else n - 1


# ---------------------------------------------------------------- 1. X费是非题


def xcost_pairs(exam: list[Record], db: dict[str, Record]) -> list[Record]:
    """题库里每张牌×升级状态恰有一道X费是非题（问法二选一）；金标与 gamedb 的 x_cost 逐题核对。"""
    out = []
    for i in exam:
        m = XCOST_Q.match(i["question"])
        if not (m and i.get("category") == "cards" and isinstance(i["answer"], bool)):
            continue
        c = db[i["entity_id"]]
        adopt = m["rule"] == "采用X费用"
        if i["answer"] != (c["x_cost"] if adopt else not c["x_cost"]):
            raise ValueError(f"X费金标与 gamedb 不一致：{i['id']}")
        out.append({"item": i, "entity": i["entity_id"], "name": m["name"], "up": m["up"] == "升级后", "upz": m["up"], "adopt": adopt, "card": c})
    keys = Counter((p["entity"], p["up"]) for p in out)
    if any(v > 1 for v in keys.values()):
        raise ValueError("同一张牌同一升级状态有多道X费是非题")
    return out


def _cost_source(ent: str, up: bool) -> Record:
    return {"kind": "gamedb", "path": "gamedb/v0.111.0/cards.json", "entity_id": ent, "field": "upgraded_cost" if up else "cost", "game_version": V5.VERSION}


def xcost_exam(pairs: list[Record]) -> tuple[list[Record], Record]:
    """对题库里问“采用X费用”的那一半牌各补一道同类问法；X费牌补镜像（成立），其余补镜像或错费用（不成立）。"""
    out = []
    rep: Counter[str] = Counter()
    for p in pairs:
        if not p["adopt"]:
            continue
        c, ent, up, name, upz = p["card"], p["entity"], p["up"], p["name"], p["upz"]
        key = f"{ent}/{int(up)}"
        variant = "wrong_cost" if fixed_cost_ok(c) and _h("v62xe", key) % 2 == 0 else "mirror"
        it = copy.deepcopy(p["item"])
        meta = it["metadata"]
        for k in ("rebalanced", "template_similarity", "prompt_revision"):
            meta.pop(k, None)
        if variant == "mirror":
            it["question"] = f"判断下述说法是否成立：{name}{upz}的耗能是X费，不是固定数值。"
            it["answer"] = bool(c["x_cost"])
        else:
            n = wrong_cost(base_cost(c, up), key)
            it["question"] = f"判断下述说法是否成立：{name}{upz}的耗能是固定的{n}费，不是X费。"
            it["answer"] = False
            meta["answer_sources"] = [*meta.get("answer_sources", []), _cost_source(ent, up)]
            meta["stated_cost"] = n
            meta["true_cost"] = base_cost(c, up)
        it["id"] = f"merged_v6_2/exam/xcost/{ent}/{'up' if up else 'base'}/{variant}"
        meta.update(origin="merged_v6_2/xcost_counter", template_id=f"merged_v6_2/exam/xcost_{variant}", template_seen="unseen", **{MARK: "xcost_counter", "xcost_variant": variant})
        rep[f"{variant}_{'成立' if it['answer'] else '不成立'}"] += 1
        out.append(it)
    return out, dict(rep)


def _cost_phrase(c: Record, name: str, upz: str, up: bool) -> str:
    if "Unplayable" in c["keywords"] or c["cost"] < 0:
        return f"{name}{upz}不是X费牌，它带有「{T.official_name('UNPLAYABLE', 'keyword')}」。"
    return f"{name}{upz}不是X费牌，牌面耗能是{base_cost(c, up)}费。"


def _x_phrase(name: str, upz: str) -> str:
    return f"{name}{upz}是X费牌：打出时花掉当前全部能量，X就是花掉的能量数。"


def xcost_train(pairs: list[Record], exam_wrong: set[str]) -> tuple[list[Record], Record]:
    """每张牌×升级状态两条：自然问答一条、题库作答协议一条，各问一个方向（“耗能固定、不是X费”或“是X费”），
    同一对牌两条方向相反；可问费用的牌另有一半补一条“耗能固定为M费”（M 对错各半），题库问过错费用的牌不出。"""
    rows = []
    rep: Counter[str] = Counter()
    for p in pairs:
        c, ent, up, name, upz, it = p["card"], p["entity"], p["up"], p["name"], p["upz"], p["item"]
        x = bool(c["x_cost"])
        key = f"{ent}/{int(up)}"
        base_meta = {
            "category": "cards",
            "character": it.get("character"),
            "entity_id": ent,
            "question_type": "rule",
            "source_class": "base",
            "origin": "merged_v6_2/xcost_train",
            "short_eligible": "boolean",
            "answer_sources": copy.deepcopy(it["metadata"].get("answer_sources", [])),
            MARK: "xcost_train",
        }
        d = _h("v62xt", key) % 2
        # 自然问答：d=0 问“耗能固定、不是X费”，d=1 问“是X费”
        if d == 0:
            q, truth = f"{name}{upz}的耗能是固定的，并不是X费，对吗？", not x
        else:
            q, truth = f"{name}{upz}是X费牌、耗能不固定，这个说法对吗？", x
        a = ("对。" if truth else "不对。") + (_x_phrase(name, upz) if x else _cost_phrase(c, name, upz, up))
        rows.append(V5.natural_row(f"merged_v6_2/qa/xcost/{key}/natural", q, a, {**base_meta, "template_id": f"merged_v6_2/train/xcost_natural_{d}", "answer_value": truth, "xcost_direction": "fixed" if d == 0 else "x"}))
        rep[f"natural_{'成立' if truth else '不成立'}"] += 1
        # 作答协议：方向与自然问答相反
        if d == 1:
            q, truth = f"判断下述说法是否成立：{name}{upz}的耗能固定，并非X费。", not x
        else:
            q, truth = f"判断下述说法是否成立：{name}{upz}是X费牌，耗能并不固定。", x
        rows.append(V5.protocol_row(f"merged_v6_2/qa/xcost/{key}/protocol", q, truth, "yes_no", {**base_meta, "template_id": f"merged_v6_2/train/xcost_protocol_{1 - d}", "xcost_direction": "fixed" if d == 1 else "x"}))
        rep[f"protocol_{'成立' if truth else '不成立'}"] += 1
        if fixed_cost_ok(c) and key not in exam_wrong and _h("v62xc", key) % 2 == 0:
            n = base_cost(c, up)
            right = _h("v62xr", key) % 2 == 0
            m = n if right else wrong_cost(n, "t" + key)
            q = f"判断下述说法是否成立：{name}{upz}的耗能固定为{m}费，而不是X费。"
            meta = {**base_meta, "answer_sources": [*base_meta["answer_sources"], _cost_source(ent, up)], "template_id": "merged_v6_2/train/xcost_cost", "xcost_direction": "cost", "stated_cost": m, "true_cost": n}
            rows.append(V5.protocol_row(f"merged_v6_2/qa/xcost/{key}/cost", q, right, "yes_no", meta))
            rep[f"cost_{'成立' if right else '不成立'}"] += 1
    return rows, dict(rep)


# ---------------------------------------------------------------- 2. 数值题训练答案末行


def fix_last_line(qa: list[Record]) -> Record:
    """联动应用题、结算时机数值题的自然问答：末行“结论：N。”改为只写 N（结论是整句的保留整句、再加一行 N）。"""
    from eval.knowledge_exam import grade_question

    rep: Counter[str] = Counter()
    for r in qa:
        m = r["metadata"]
        v = m.get("answer_value")
        if m.get("origin") not in LAST_LINE_ORIGINS or m.get("answer_format") != "natural" or type(v) is not int:
            continue
        lines = r["completion"][0]["content"].rstrip().split("\n")
        last = lines[-1]
        short = re.fullmatch(r"结论：(-?\d+)点?。", last)
        if short:
            if int(short[1]) != v:
                raise ValueError(f"末行数值与金标不符：{r['id']}")
            lines[-1] = str(v)
            rep["replaced"] += 1
        elif last.startswith("结论："):
            lines.append(str(v))
            rep["appended"] += 1
        else:
            raise ValueError(f"末行不是结论行：{r['id']}")
        a = "\n".join(lines)
        probe = {"answer": v, "answer_type": "number", "metadata": {"answer_policy": "calculation_last_line"}}
        if not grade_question(a, probe)["correct"]:
            raise ValueError(f"改后末行严格判分仍不认：{r['id']}")
        r["completion"][0]["content"] = a
        r["prompt"][1]["content"] = r["prompt"][1]["content"].rstrip() + "\n" + LAST_LINE_HINT
        m["answer_format"] = "calculation_last_line"
        m["v62_fix"] = "last_line_number"
        rep[m["origin"].split("/")[1]] += 1
    return dict(rep)


# ---------------------------------------------------------------- 主流程


def build(force: bool = False) -> Record:
    if OUT.exists() and any(OUT.iterdir()):
        if not force:
            raise SystemExit(f"{OUT} 非空；重建请加 --force")
        assert str(OUT).endswith("data/knowledge/v0/merged_v6_2"), OUT
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    report: Record = {}
    db = cards()
    qa = read(SRC / "qa.jsonl")
    exam = read(SRC / "exam.jsonl")
    mid = read(SRC / "mid_exam.jsonl")
    entity_docs = read(SRC / "entity_documents.jsonl")
    engine_docs = read(SRC / "engine_documents.jsonl")
    report["input"] = {"qa": len(qa), "exam": len(exam), "mid": len(mid)}
    old_exam_sha = {i["id"]: json.dumps(i, ensure_ascii=False, sort_keys=True) for i in exam}

    # 1. X费是非题
    pairs = xcost_pairs(exam, db)
    new_exam, report["xcost_exam"] = xcost_exam(pairs)
    titles = M6.move_titles()
    for i in new_exam:
        i["metadata"]["naming"] = M6.naming_tag(i["question"], titles)
    exam_wrong = {f"{i['entity_id']}/{int(i['id'].split('/')[-2] == 'up')}" for i in new_exam if i["metadata"]["xcost_variant"] == "wrong_cost"}
    new_train, report["xcost_train"] = xcost_train(pairs, exam_wrong)
    fam_old = Counter(i["answer"] for i in exam if (m := XCOST_Q.match(i["question"])) and m["rule"] != "采用X费用")
    fam_new = Counter(i["answer"] for i in new_exam)
    report["xcost_family"] = {
        "pairs": len(pairs),
        "v6_1_不是X费_成立": fam_old[True],
        "v6_1_不是X费_不成立": fam_old[False],
        "v6_2_同类问法_成立": fam_old[True] + fam_new[True],
        "v6_2_同类问法_不成立": fam_old[False] + fam_new[False],
    }

    # 2. 训练答案末行
    report["last_line_fix"] = fix_last_line(qa)

    # 3. 新增训练行的泄漏过滤（题库含新增题、稳健性题库、真标准题）
    exam = exam + new_exam
    exam_q = {normalized(i["question"]) for i in exam}
    robust_q = {normalized(x["question"]) for x in read(M6.ROBUST)}
    gold = [json.loads(x) for x in M6.GOLD.read_text().splitlines() if x.strip()]
    gold_q = {normalized(g["question"]) for g in gold}
    sigs = M6.gold_signatures()
    leak: Counter[str] = Counter()
    kept = []
    for r in new_train:
        nq = normalized(V5.train_question(r))
        reason = "exam" if nq in exam_q else "robust" if nq in robust_q else "gold" if nq in gold_q or M6.gold_overlap(V5.train_question(r), sigs) else None
        if reason:
            leak[reason] += 1
            continue
        r["metadata"]["naming"] = M6.naming_tag(V5.train_question(r), titles)
        r["metadata"]["game_version"] = V5.VERSION
        kept.append(r)
    report["xcost_train_filtered"] = dict(leak)
    qa = qa + kept
    for name, rows_ in (("训练", qa), ("题库", exam)):
        dup = [k for k, v in Counter(x["id"] for x in rows_).items() if v > 1][:5]
        if dup:
            raise ValueError(f"{name}样本 id 重复：{dup}")
    old_q = {normalized(V5.train_question(r)) for r in qa if not r["metadata"].get(MARK)}
    report["xcost_train_vs_old_train_verbatim"] = sum(normalized(V5.train_question(r)) in old_q for r in kept)

    # 4. 中途集：加一小份新增题
    mid += sorted(random.Random(20261119).sample(new_exam, min(MID_ADD, len(new_exam))), key=lambda i: i["id"])

    # 5. 门禁：术语阻断级为 0、占位文字为 0、无重复标点（只查新增与改动的记录，其余沿用 merged_v6_1 的门禁结果）
    from datagen.knowledge.v61_engine import DUP_PUNCT

    changed = [r for r in qa if r["metadata"].get(MARK) or r["metadata"].get("v62_fix")]
    gate: Record = {}
    for name, rows_ in (("qa_new_or_changed", changed), ("exam_new", new_exam)):
        res = T.scan_records(rows_)
        ph = Counter(p for r in rows_ for p, rx in M6.PLACEHOLDERS.items() if re.search(rx, T.record_text(r)))
        gate[name] = {
            "records": res["records"],
            "blocking_records": res["records_with_errors"],
            "blocking": [(f["term"], f["records"]) for f in res["findings"] if f["kind"] in T.BLOCKING],
            "placeholders": dict(ph),
            "dup_punct": sum(bool(DUP_PUNCT.search(T.record_text(r))) for r in rows_),
        }
    report["term_gate"] = gate
    fails = {k: v for k, v in gate.items() if v["blocking_records"] or v["placeholders"] or v["dup_punct"]}
    if fails:
        raise SystemExit("术语／标点门禁未通过：" + json.dumps(fails, ensure_ascii=False))

    # 旧题一字未改
    report["old_exam_unchanged"] = all(json.dumps(i, ensure_ascii=False, sort_keys=True) == old_exam_sha[i["id"]] for i in exam if i["id"] in old_exam_sha)
    report["old_exam_items"] = len(old_exam_sha)
    if not report["old_exam_unchanged"]:
        raise ValueError("旧题被改动")

    # 6. 写出
    rows_by_file = {"qa.jsonl": qa, "entity_documents.jsonl": entity_docs, "engine_documents.jsonl": engine_docs}
    tokens = count_tokens(qa + entity_docs + engine_docs)
    write_jsonl(OUT / "qa.jsonl", qa)
    for f in ("entity_documents.jsonl", "engine_documents.jsonl", "exam_en.jsonl", "holdout_cards.json"):
        shutil.copy(SRC / f, OUT / f)
    qa_sha = canonical_qa_sha(qa)
    manifests = {
        variant: {
            "files": list(files),
            "samples": sum(len(rows_by_file[f]) for f in files),
            "tokens": sum(tokens[r["id"]] for f in files for r in rows_by_file[f]),
            "qa_sha256": qa_sha,
            "stage": "merged_v6_2/all_full",
            "trainer_ready": True,
        }
        for variant, files in DOC_VARIANTS.items()
    }
    (OUT / "config_manifests.json").write_text(json.dumps(manifests, ensure_ascii=False, indent=2) + "\n")
    holdout = {c["id"] for c in json.loads((SRC / "holdout_cards.json").read_text())["cards"]}
    (OUT / "mixtures").mkdir()
    mixture_stats: Record = {}

    def save(m: Record) -> None:
        (OUT / "mixtures" / f"{m['name']}.json").write_text(json.dumps(m, ensure_ascii=False) + "\n")
        mixture_stats[m["name"]] = {k: v for k, v in m.items() if k != "ids"}

    filtered = {f: [r for r in rows_ if not (V5.is_application(r) and V5._involves(r, holdout))] for f, rows_ in rows_by_file.items()}  # pyright: ignore[reportPrivateUsage]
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
    (OUT / "mid_exam_manifest.json").write_text(json.dumps({"size": len(mid), "mid_sha256": mid_sha, "exam_sha256": exam_sha, "revision": "merged_v6_2"}, ensure_ascii=False, indent=2) + "\n")

    # 7. 报告
    report["qa_rows"] = len(qa)
    report["qa_by_class"] = dict(Counter(r["metadata"]["source_class"] for r in qa))
    report["qa_canonical_sha256"] = qa_sha
    report["train_tokens_total"] = sum(tokens[r["id"]] for r in qa)
    report["added_train"] = {"rows": len(kept), "tokens": sum(tokens[r["id"]] for r in kept)}
    report["exam"] = {"items": len(exam), "sha256": exam_sha, "new": len(new_exam), "mid": len(mid), "mid_sha256": mid_sha, "mid_new": min(MID_ADD, len(new_exam))}
    report["manifests"] = manifests
    report["mixtures"] = {k: v["stats"]["rows"] for k, v in mixture_stats.items()}
    report["gold_self_eval"] = {"exam_new": V5.gold_self_eval(new_exam)}
    rng = random.Random(20261119)
    report["samples"] = {
        "exam_mirror": [(i["question"], i["answer"]) for i in rng.sample([i for i in new_exam if i["metadata"]["xcost_variant"] == "mirror"], 4)],
        "exam_wrong_cost": [(i["question"], i["answer"], i["metadata"]["true_cost"]) for i in rng.sample([i for i in new_exam if i["metadata"]["xcost_variant"] == "wrong_cost"], 4)],
        "train_xcost": [(V5.train_question(r), r["completion"][0]["content"]) for r in rng.sample(kept, 6)],
        "last_line": [(V5.train_question(r)[-160:], r["completion"][0]["content"][-160:]) for r in rng.sample([r for r in qa if r["metadata"].get("v62_fix")], 3)],
    }
    (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n")
    return report


# ---------------------------------------------------------------- 文档


def _cell(s: Any) -> str:
    return str(s).replace("|", "／").replace("\n", "⏎")


def render(r: Record) -> str:
    xe, xt, fam, ll = r["xcost_exam"], r["xcost_train"], r["xcost_family"], r["last_line_fix"]
    ex = r["exam"]
    v61_rows = r["input"]["qa"]
    out = [
        "# 知识数据 merged_v6_2",
        "",
        (
            "在冻结的 merged_v6_1 上做两处小修：X费是非题正反均衡、数值题训练答案末行格式。数据在 `data/knowledge/v0/merged_v6_2/`（不入 Git），"
            "重建：`uv run python -m datagen.knowledge.merged_v6_2 --force`（只读 merged_v6_1，不跑引擎）。实体源码、引擎代码文档、英文题库、留出牌沿用 merged_v6_1。"
        ),
        "",
        "## 规模",
        "",
        f"- 训练问答 {r['qa_rows']} 条（merged_v6_1 为 {v61_rows} 条，新增 {r['added_train']['rows']} 条、{r['added_train']['tokens']} token），共 {r['train_tokens_total'] / 1e4:.1f}万 token。",
        f"- 默认清单 `all_full__qa_entity_code` {r['manifests']['qa_entity_code']['samples']} 条、{r['manifests']['qa_entity_code']['tokens'] / 1e4:.1f}万 token；只用问答 `all_full__qa_only` {r['manifests']['qa_only']['samples']} 条、{r['manifests']['qa_only']['tokens'] / 1e4:.1f}万 token。清单种类与 merged_v6_1 相同。",
        f"- 题库 {ex['items']} 题＝merged_v6_1 原题 {r['old_exam_items']} 题（一字未改）＋新增 {ex['new']} 题；中途集 {ex['mid']} 题（加入新增题 {ex['mid_new']} 道）。",
        "- 新增题与新增训练行的 metadata 带 `v62_added`（题库为 `xcost_counter`，训练为 `xcost_train`）；去掉带这个键的题即为 merged_v6_1 原题库，可与第五轮逐题配对。",
        "",
        "## 1. X费是非题正反均衡",
        "",
        (
            f"merged_v6_1 题库每张牌×升级状态恰有一道X费是非题（{fam['pairs']} 对），一半问“采用X费用”，另一半问“的耗能是固定数值，不是X费”；后者 "
            f"{fam['v6_1_不是X费_成立'] + fam['v6_1_不是X费_不成立']} 题里“成立” {fam['v6_1_不是X费_成立']}、“不成立” {fam['v6_1_不是X费_不成立']}（只有X费牌是“不成立”）。"
        ),
        "",
        "- 题库：对问“采用X费用”的那一半各补一道同类问法，金标直接取 `gamedb/v0.111.0/cards.json` 的 `x_cost`、`cost`／`upgraded_cost`（与原题金标逐题核对一致）。",
        "  - 镜像“的耗能是X费，不是固定数值”：X费牌“成立”，其余“不成立”。",
        "  - 错费用“的耗能是固定的N费，不是X费”：N 取真实牌面耗能±1，金标“不成立”；只用于可打出、不花辉星、牌面不提自身耗能变化的牌。",
        f"  - 新增 {sum(xe.values())} 题：{json.dumps(xe, ensure_ascii=False)}。",
        f"  - 这一类问法合计：“成立” {fam['v6_2_同类问法_成立']}、“不成立” {fam['v6_2_同类问法_不成立']}。",
        f"- 训练：每对牌一条自然问答、一条题库作答协议（是非 JSON），两条方向相反（“耗能固定、不是X费”／“是X费、耗能不固定”）；可问费用的牌约一半再加一条“耗能固定为M费，而不是X费”（M 对错各半），题库问过错费用的牌不出这一条。措辞与题库不同，题面与题库、稳健性题库、真标准题逐条去重（过滤 {json.dumps(r['xcost_train_filtered'], ensure_ascii=False) or '{}'}）。",
        f"  - 新增 {r['added_train']['rows']} 条：{json.dumps(xt, ensure_ascii=False)}。",
        "",
        "题库样例：",
        "",
    ]
    out += [f"- {_cell(q)}　金标：{json.dumps(a, ensure_ascii=False)}" for q, a in r["samples"]["exam_mirror"]]
    out += [f"- {_cell(q)}　金标：{json.dumps(a, ensure_ascii=False)}（实际 {c} 费）" for q, a, c in r["samples"]["exam_wrong_cost"]]
    out += ["", "训练样例：", ""]
    out += [f"- 问：{_cell(q)}　答：{_cell(a)}" for q, a in r["samples"]["train_xcost"]]
    out += [
        "",
        "## 2. 数值题训练答案末行",
        "",
        (
            "`eval.knowledge_exam` 对 `answer_policy=calculation_last_line` 的题（联动应用题、结算时机数值题）只看最后一个非空行，要求整行是一个数，可带“答案：”前缀或“点／层／张”等单位，不能带句号或其他文字。"
            "merged_v6_1 的联动应用题、结算时机数值题的自然问答训练答案末行是“结论：N。”，严格判分记格式错。"
        ),
        "",
        (
            f"- 本版把这 {ll.get('replaced', 0) + ll.get('appended', 0)} 条（联动 {ll.get('synergy', 0)}、结算时机 {ll.get('play_timing_pair', 0)}）的末行改为只写数字，与 merged_v3/calc 等数值题训练答案一致："
            f"末行就是“结论：N。”的 {ll.get('replaced', 0)} 条直接替换，结论是整句的 {ll.get('appended', 0)} 条保留整句、再加一行数字；题面末尾补“{LAST_LINE_HINT}”，`answer_format` 记为 `calculation_last_line`、`v62_fix` 记为 `last_line_number`。"
            "每条改后答案都用严格判分器自检通过。"
        ),
        "- 题库题面与判分器未改。",
        "",
        "样例（截取末尾）：",
        "",
    ]
    out += [f"- 问：…{_cell(q)}　答：…{_cell(a)}" for q, a in r["samples"]["last_line"]]
    g = r["term_gate"]
    out += [
        "",
        "## 门禁与自检",
        "",
        f"- 新增与改动记录术语阻断 {g['qa_new_or_changed']['blocking_records']}＋{g['exam_new']['blocking_records']}，占位文字与重复标点均为 0；其余记录沿用 merged_v6_1 的门禁结果。",
        f"- 新增题金标自评：{json.dumps(r['gold_self_eval']['exam_new'], ensure_ascii=False)}。",
        f"- 新增训练行与已有训练题面完全相同的 {r['xcost_train_vs_old_train_verbatim']} 条。",
        "- 评测保留种子、真标准题、稳健性题库、通用回归集都不入训；本版没有用到游戏反编译源码。",
        "",
    ]
    return "\n".join(out)


def write_docs(report: Record) -> None:
    text = render(report)
    (OUT / "DATA_CARD.md").write_text(text)
    (sources.ROOT / "log/知识数据_merged_v6_2.md").write_text(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.knowledge.merged_v6_2")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    report = build(force=args.force)
    write_docs(report)
    print(json.dumps({k: report[k] for k in ("qa_rows", "exam", "xcost_family", "xcost_exam", "xcost_train", "last_line_fix", "xcost_train_filtered")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
