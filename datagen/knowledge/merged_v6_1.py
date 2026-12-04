"""知识数据 merged_v6_1：在冻结的 merged_v6 上补齐三块、修抽读发现的问题。

``uv run python -m datagen.knowledge.merged_v6_1 [--force] [--reuse-work]`` 生成 ``data/knowledge/v0/merged_v6_1/``；
引擎中间结果在 ``data/knowledge/v0/merged_v6_1_work/``（``--reuse-work`` 复用）。输入 merged_v6 只读。

1. 联动题（``v61_synergy``＋``v61_syn_boss``／``v61_syn_char``）：每组引擎实测交互项≠0、换种子无隐藏信息才收；
   规则讲解、应用题、对照题；替换 merged_v6 的 4 组联动。
2. 首领题重跑：原生驱动接上战斗日志，手工题答案带引擎逐步过程（``boss_observe.replay_steps``）；
   按审题标准自查：题库手工题有进阶10同局面时去掉进阶0那道；完全重复的题面去重。
3. 第二批事件知识（``v61_events``）：选项按 id 取游戏本地化标题与说明，结果为引擎实测。
4. 结算时机补测（``v61_timing``）：骇人头盔、封印王座、音乐盒、钢笔尖；刺破帷幕不适用。
5. 相近牌辨析：差值为0的题压到5%以内。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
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
SRC = DATA / "merged_v6"
OUT = DATA / "merged_v6_1"
WORK = DATA / "merged_v6_1_work"
read = V5.read
_h = V5._h  # pyright: ignore[reportPrivateUsage]

# 用户亲自设计的两道挑战题用到的牌与遗物：训练与题库里不得出现这两套组合（含相近的薄牌组循环）
CHALLENGE = {
    "ironclad": {"BURNING_BLOOD", "ORNAMENTAL_FAN", "KUNAI", "SHURIKEN", "THE_ABACUS", "FLASH_OF_STEEL", "FINESSE", "BLOODLETTING", "DARK_EMBRACE", "SECOND_WIND"},
    "silent": {"RING_OF_THE_SNAKE", "PAELS_BLOOD", "BAG_OF_PREPARATION", "BACKFLIP", "SIDESTEP", "GRAND_FINALE"},
}
ZERO_DIFF_CAP = 0.05


STARTER = {"BURNING_BLOOD", "RING_OF_THE_SNAKE"}  # 初始遗物几乎每局都有，不计入组合判定


def challenge_hits(text: str) -> dict[str, int]:
    out = {}
    for k, ids in CHALLENGE.items():
        names = {str(T.official_name(i)) for i in ids - STARTER}
        out[k] = sum(1 for nm in names if nm and nm in text)
    return out


def challenge_violation(text: str) -> bool:
    """挑战组合：带永世沙漏时同套出现2件及以上；薄牌组（牌组不超过15张或没写牌组）同套3件及以上；任何情况下同套5件及以上。"""
    hits = challenge_hits(text)
    aeon = str(T.official_name("AEONGLASS_BOSS", "encounter")) in text
    m = re.search(r"牌组（(\d+)张", text)
    thin = m is None or int(m[1]) <= 15
    return any((aeon and v >= 2) or (thin and v >= 3) or v >= 5 for v in hits.values())


# ---------------------------------------------------------------- 引擎中间结果


def work(name: str, fn: Any, reuse: bool) -> Any:
    path = WORK / name
    if reuse and path.exists():
        return json.loads(path.read_text())
    val = fn()
    path.write_text(json.dumps(val, ensure_ascii=False, default=str) + "\n")
    return val


def boss_rerun(reuse: bool, workers: int) -> tuple[list[Record], list[Record], Record]:
    boss_dir = WORK / "boss"
    if not (reuse and (boss_dir / "exam.jsonl").exists()):
        from datagen.knowledge import boss_mechanics

        boss_mechanics.main(["--out", str(boss_dir), "--workers", str(min(workers, 32)), "--no-docs"])
    qa, ex = V5.boss_data(boss_dir)
    for r in qa + ex:
        r["metadata"]["origin"] = "merged_v6_1/boss_mechanics"
    rep: Counter[str] = Counter()
    # 审题：题库手工题以进阶10为主——同一局面有进阶10版本时去掉进阶0那道
    sits = {i["metadata"]["situation"] for i in ex}
    keep = []
    for i in ex:
        m = i["metadata"]
        parts = m["situation"].split("/")
        if m.get("handcrafted") and len(parts) >= 3 and parts[2] == "0":
            sib = "/".join(parts[:2] + ["10"] + parts[3:])
            if sib in sits:
                rep["exam_asc0_dropped_has_asc10"] += 1
                continue
        keep.append(i)
    ex = keep
    hand_train = [r for r in qa if r["metadata"].get("handcrafted")]
    rep["hand_train"] = len(hand_train)
    rep["hand_train_with_steps"] = sum("过程（引擎逐步记录）" in r["completion"][0]["content"] for r in hand_train)
    hand_exam = [i for i in ex if i["metadata"].get("handcrafted")]
    rep["hand_exam"] = len(hand_exam)
    rep["hand_exam_with_steps"] = sum(bool(i["metadata"].get("steps_reference")) for i in hand_exam)
    rep["hand_exam_asc10"] = sum(1 for i in hand_exam if i["question"].startswith("进阶10"))
    rep["train"] = len(qa)
    rep["exam"] = len(ex)
    return qa, ex, dict(rep)


# ---------------------------------------------------------------- 相近牌辨析：差值为0的题压到5%以内


def cap_zero_diff(qa: list[Record], exam: list[Record]) -> tuple[list[Record], list[Record], Record]:
    rep: Record = {}
    sim = [r for r in qa if r["metadata"].get("question_type") == "similar_pair"]
    facts = sorted({r["metadata"]["fact_key"] for r in sim})
    zero = sorted({r["metadata"]["fact_key"] for r in sim if r["metadata"].get("answer_value") == 0})
    allow = int(ZERO_DIFF_CAP * (len(facts) - len(zero)) / (1 - ZERO_DIFF_CAP))
    keep_zero = set(sorted(zero, key=lambda k: _h("zd", k))[:allow])
    drop = set(zero) - keep_zero
    qa = [r for r in qa if r["metadata"].get("fact_key") not in drop]
    rep["train_facts"] = len(facts) - len(drop)
    rep["train_zero_facts"] = len(keep_zero)
    rep["train_dropped_rows_facts"] = len(drop)

    def is_zero_diff(i: Record) -> bool:
        return i.get("question_type") == "similar_pair" and i["answer"] == 0 and bool(re.search(r"多造成多少|相差多少|差（", i["question"]))

    ex_sim = [i for i in exam if i.get("question_type") == "similar_pair"]
    ez = [i["id"] for i in ex_sim if is_zero_diff(i)]
    allow_e = int(ZERO_DIFF_CAP * (len(ex_sim) - len(ez)) / (1 - ZERO_DIFF_CAP))
    keep_e = set(sorted(ez, key=lambda k: _h("zde", k))[:allow_e])
    exam = [i for i in exam if not (is_zero_diff(i) and i["id"] not in keep_e)]
    rep["exam_items"] = len(ex_sim) - (len(ez) - len(keep_e))
    rep["exam_zero"] = len(keep_e)
    rep["exam_dropped"] = len(ez) - len(keep_e)
    return qa, exam, rep


# ---------------------------------------------------------------- 主流程


def build(force: bool = False, reuse: bool = False, workers: int = 32) -> Record:
    if OUT.exists() and any(OUT.iterdir()):
        if not force:
            raise SystemExit(f"{OUT} 非空；重建请加 --force")
        assert str(OUT).endswith("data/knowledge/v0/merged_v6_1"), OUT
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

    # 1. 去掉 merged_v6 的联动组与首领专题（整体替换）
    old = Counter()
    for r in qa:
        o = str(r["metadata"].get("origin", ""))
        if o == "merged_v6/synergy":
            old["synergy_train"] += 1
        elif r["metadata"].get("source_class") == "boss":
            old["boss_train"] += 1
    qa = [r for r in qa if r["metadata"].get("origin") != "merged_v6/synergy" and r["metadata"].get("source_class") != "boss"]
    for i in exam:
        if i["metadata"].get("origin") == "merged_v6/synergy":
            old["synergy_exam"] += 1
        elif i["metadata"].get("source_class") == "boss" or i.get("question_type") == "boss_mechanic":
            old["boss_exam"] += 1
    exam = [i for i in exam if i["metadata"].get("origin") != "merged_v6/synergy" and not (i["metadata"].get("source_class") == "boss" or i.get("question_type") == "boss_mechanic")]
    report["replaced_from_v6"] = dict(old)

    # 2. 首领专题重跑（带逐步日志）与审题
    boss_qa, boss_exam, report["boss"] = boss_rerun(reuse, workers)

    # 3. 相近牌辨析：差值为0的题压到5%以内
    qa, exam, report["similar_zero_diff"] = cap_zero_diff(qa, exam)

    # 4. 新增：联动、结算时机补测、第二批事件
    from datagen.knowledge import v61_events, v61_syn_run, v61_timing

    sm = work("synergy.json", lambda: v61_syn_run.measure_all(workers), reuse)
    sy_rows, sy_items, report["synergy"] = v61_syn_run.synergy_rows(sm)
    tm = work("play_timing.json", v61_timing.measure_all, reuse)
    pt_rows, pt_items, report["play_timing"] = v61_timing.timing_rows(tm)
    em = work("events.json", lambda: v61_events.measure_all(workers), reuse)
    ev_rows, ev_items, report["events"] = v61_events.event_rows(em)
    added = {"boss": boss_qa, "synergy": sy_rows, "play_timing": pt_rows, "events": ev_rows}
    for kind, rows in added.items():
        for r in rows:
            r["metadata"].setdefault("game_version", V5.VERSION)
            # 事件选项文字本来就按选项 id 取自游戏本地化：不再走旧的“引号里的选项名”核对（术语表不含深层页面的选项）
            ent = r["metadata"].pop("entity_id", None) if kind == "events" else None
            fixed = M6.fix_records([r], "new", [], stats, drops)
            if ent is not None:
                r["metadata"]["entity_id"] = ent
            if not fixed:
                r["metadata"]["_drop"] = True
        rows[:] = [r for r in rows if not r["metadata"].get("_drop")]
    ev_ent = {i["id"]: i.pop("entity_id", None) for i in ev_items}
    new_exam = M6.fix_records(boss_exam + sy_items + pt_items + ev_items, "new_exam", [], stats, drops)
    for i in new_exam:
        if i["id"] in ev_ent:
            i["entity_id"] = ev_ent[i["id"]]
    exam += new_exam
    qa = qa + [r for rows in added.values() for r in rows]
    report["text_fix_new"] = dict(stats)

    # 5. 挑战题组合排除
    ch_train = [r["id"] for r in qa if challenge_violation(V5.train_question(r) + r["completion"][0]["content"])]
    ch_exam = [i["id"] for i in exam if challenge_violation(i["question"] + json.dumps(i.get("choices") or {}, ensure_ascii=False))]
    qa = [r for r in qa if r["id"] not in set(ch_train)]
    exam = [i for i in exam if i["id"] not in set(ch_exam)]
    report["challenge_combo_removed"] = {"train": len(ch_train), "exam": len(ch_exam), "examples": (ch_train + ch_exam)[:10]}

    # 6. 训练去重、泄漏过滤、与 robust_v1／gold_v1 的重合
    robust = read(M6.ROBUST)
    robust_q = {normalized(x["question"]) for x in robust}
    gold = [json.loads(x) for x in M6.GOLD.read_text().splitlines() if x.strip()]
    gold_q = {normalized(g["question"]) for g in gold}
    sigs = M6.gold_signatures()
    exam2, seen_e = [], set()
    leak: Counter[str] = Counter()
    for i in exam:
        nq = normalized(i["question"])
        if nq in robust_q:
            leak["exam_robust_verbatim"] += 1
            continue
        if nq in gold_q or M6.gold_overlap(i["question"], sigs):
            leak["exam_gold"] += 1
            continue
        k = (nq, json.dumps(i.get("choices") or {}, ensure_ascii=False, sort_keys=True))
        if k in seen_e:
            leak["exam_duplicate"] += 1
            continue
        seen_e.add(k)
        exam2.append(i)
    exam = [i for i in exam2 if not V5.drop_reason(i)]
    exam_q = {normalized(i["question"]) for i in exam}
    exam_facts = {i["metadata"].get("fact_key") for i in exam if i["metadata"].get("fact_key") and not i["metadata"].get("situation_in_train_by_design")}
    exam_boss = {f"{i['metadata']['boss_mechanic']}/{i['metadata']['situation']}" for i in exam if i["metadata"].get("source_class") == "boss" or i["metadata"].get("boss_mechanic")}
    kept, seen = [], set()
    for r in qa:
        nq = normalized(V5.train_question(r))
        m = r["metadata"]
        if nq in exam_q:
            leak["exam_verbatim"] += 1
            continue
        if nq in robust_q:
            leak["robust_verbatim"] += 1
            continue
        if nq in gold_q or M6.gold_overlap(V5.train_question(r), sigs):
            leak["gold"] += 1
            continue
        if str(m.get("origin", "")).startswith("merged_v6_1/") and m.get("fact_key") in exam_facts:
            leak["fact_situation_in_exam"] += 1
            continue
        if m.get("source_class") == "boss" and f"{m.get('boss_mechanic')}/{m.get('situation')}" in exam_boss:
            leak["boss_situation_in_exam"] += 1
            continue
        k = (r["prompt"][1]["content"], r["completion"][0]["content"])
        if k in seen:
            leak["duplicate"] += 1
            continue
        seen.add(k)
        kept.append(r)
    qa = kept
    report["filtered"] = dict(leak)
    for name, rows_ in (("训练", qa), ("题库", exam)):
        ids = Counter(x["id"] for x in rows_)
        dup = [k for k, v in ids.items() if v > 1][:5]
        if dup:
            raise ValueError(f"{name}样本 id 重复：{dup}")

    # 7. 标签
    titles = M6.move_titles()
    for item in exam:
        if item.get("system_prompt") is None:
            item.pop("system_prompt", None)
        item["character"] = item.get("character")
        V5.tag_exam(item, holdout, set())
        item["metadata"]["naming"] = M6.naming_tag(item["question"] + json.dumps(item.get("choices") or {}, ensure_ascii=False), titles)
    for r in qa:
        r["metadata"]["naming"] = M6.naming_tag(V5.train_question(r), titles)
    for i in exam_en:
        i["metadata"]["naming"] = False
    lookup = {i["id"]: i for i in exam}
    mid = [lookup[i] for i in mid_ids if i in lookup]
    v6_ids = {i["id"] for i in read(SRC / "exam.jsonl")}
    new_items = [i for i in exam if i["id"] not in v6_ids]
    mid += sorted(random.Random(20261118).sample(new_items, min(240, len(new_items))), key=lambda i: i["id"])
    mid = list({i["id"]: i for i in mid}.values())

    # 8. 门禁：术语阻断级为 0；占位文字为 0
    gate: Record = {}
    for name, rows_ in (("qa", qa), ("exam", exam), ("mid_exam", mid), ("exam_en", exam_en), ("entity_documents", entity_docs)):
        res = T.scan_records(rows_)
        blocking = [f for f in res["findings"] if f["kind"] in T.BLOCKING]
        ph = Counter(p for r in rows_ for p, rx in M6.PLACEHOLDERS.items() if re.search(rx, T.record_text(r)))
        gate[name] = {
            "records": res["records"],
            "blocking_records": res["records_with_errors"],
            "blocking": [(f["term"], f["records"]) for f in blocking],
            "placeholders": dict(ph),
            "style_terms": {f["term"]: f["records"] for f in res["findings"] if f["kind"] == "style_term"},
        }
    from datagen.knowledge.v61_engine import DUP_PUNCT

    for name, rows_ in (("qa", qa), ("exam", exam), ("mid_exam", mid), ("exam_en", exam_en), ("entity_documents", entity_docs), ("engine_documents", engine_docs)):
        hits = [r["id"] for r in rows_ if DUP_PUNCT.search(T.record_text(r))]
        gate.setdefault(name, {"records": len(rows_), "blocking_records": 0, "blocking": [], "placeholders": {}, "style_terms": {}})
        gate[name]["dup_punct"] = len(hits)
        gate[name]["dup_punct_examples"] = hits[:5]
    report["term_gate"] = gate
    fails = {k: v for k, v in gate.items() if v["blocking_records"] or v["placeholders"] or v.get("dup_punct")}
    if fails:
        (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        raise SystemExit("术语／标点门禁未通过：" + json.dumps({k: (v["blocking"][:5], v["placeholders"], v.get("dup_punct_examples")) for k, v in fails.items()}, ensure_ascii=False))

    # 9. 写出
    all_rows = qa + entity_docs + engine_docs
    tokens = count_tokens(all_rows)
    rows_by_file = {"qa.jsonl": qa, "entity_documents.jsonl": entity_docs, "engine_documents.jsonl": engine_docs}
    for name, rows_ in rows_by_file.items():
        write_jsonl(OUT / name, rows_)
    qa_sha = canonical_qa_sha(qa)
    manifests = {
        variant: {
            "files": list(files),
            "samples": sum(len(rows_by_file[f]) for f in files),
            "tokens": sum(tokens[r["id"]] for f in files for r in rows_by_file[f]),
            "qa_sha256": qa_sha,
            "stage": "merged_v6_1/all_full",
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
    (OUT / "mid_exam_manifest.json").write_text(json.dumps({"size": len(mid), "mid_sha256": mid_sha, "exam_sha256": exam_sha, "revision": "merged_v6_1"}, ensure_ascii=False, indent=2) + "\n")
    write_jsonl(OUT / "exam_en.jsonl", exam_en)

    # 10. 报告与自检
    from eval.exam_report import baselines

    def bl(items: list[Record], key: str) -> Record:
        g: dict[str, list[Record]] = defaultdict(list)
        for i in items:
            g[str(M6.V5_field(i, key))].append(i)
        return {k: {"n": len(v), **baselines(v)} for k, v in sorted(g.items())}

    report["baselines"] = {"by_question_type": bl(exam, "question_type"), "by_skill_form": bl(exam, "exam_skill,form")}
    report["qa_rows"] = len(qa)
    report["qa_by_class"] = dict(Counter(r["metadata"]["source_class"] for r in qa))
    report["qa_canonical_sha256"] = qa_sha
    final: dict[str, list[Record]] = defaultdict(list)
    origin_of = {r["id"]: k for k, rows_ in added.items() for r in rows_}
    for r in qa:
        k = origin_of.get(r["id"])
        if k:
            final[k].append(r)
    report["added"] = {k: {"rows": len(final[k]), "tokens": sum(tokens[r["id"]] for r in final[k])} for k in added}
    report["train_tokens_total"] = sum(tokens[r["id"]] for r in qa)
    report["max_row_tokens"] = max(tokens[r["id"]] for r in qa)
    new_by = Counter()
    for i in exam:
        o = str(i["metadata"].get("origin", ""))
        if o.startswith("merged_v6_1/"):
            new_by[o.split("/")[1]] += 1
    report["exam"] = {
        "items": len(exam),
        "sha256": exam_sha,
        "mid": len(mid),
        "mid_sha256": mid_sha,
        "exam_en": len(exam_en),
        "by_skill": dict(Counter(i["metadata"].get("exam_skill") for i in exam)),
        "by_form": dict(Counter(i["metadata"]["form"] for i in exam)),
        "new_by_origin": dict(new_by),
        "naming": sum(i["metadata"]["naming"] for i in exam),
        "new_vs_v6": len(new_items),
        "synergy_asc10": sum(1 for i in exam if i["metadata"].get("exam_skill") == "synergy" and "进阶10" in i["question"]),
        "synergy": sum(1 for i in exam if i["metadata"].get("exam_skill") == "synergy"),
    }
    report["naming_train"] = sum(r["metadata"]["naming"] for r in qa)
    report["drops"] = [{"where": w, "reason": r, "count": n} for (w, r), n in sorted(drops.items())]
    report["manifests"] = manifests
    report["mixtures"] = mixture_stats
    sc = V5.selfcheck(qa, exam)
    sc["robust_fact_overlap"] = M6.robust_fact_overlap(qa, robust, read(DATA / "merged_v5" / "exam.jsonl"))
    sc["gold_overlap_after_filter"] = {
        "train": sum(1 for r in qa if normalized(V5.train_question(r)) in gold_q or M6.gold_overlap(V5.train_question(r), sigs)),
        "exam": sum(1 for i in exam if normalized(i["question"]) in gold_q or M6.gold_overlap(i["question"], sigs)),
    }
    sc["robust_verbatim_after_filter"] = {
        "train": sum(1 for r in qa if normalized(V5.train_question(r)) in robust_q),
        "exam": sum(1 for i in exam if normalized(i["question"]) in robust_q),
    }
    sc["challenge_combo_after_filter"] = {
        "train": sum(1 for r in qa if challenge_violation(V5.train_question(r) + r["completion"][0]["content"])),
        "exam": sum(1 for i in exam if challenge_violation(i["question"])),
    }
    sim_tr = [r for r in qa if r["metadata"].get("question_type") == "similar_pair"]
    sim_facts = {r["metadata"]["fact_key"] for r in sim_tr}
    sim_zero = {r["metadata"]["fact_key"] for r in sim_tr if r["metadata"].get("answer_value") == 0}
    ex_sim = [i for i in exam if i.get("question_type") == "similar_pair"]
    ex_zero = [i for i in ex_sim if i["answer"] == 0 and re.search(r"多造成多少|相差多少|差（", i["question"])]
    sc["similar_zero_diff_share"] = {"train": round(len(sim_zero) / max(1, len(sim_facts)), 4), "exam": round(len(ex_zero) / max(1, len(ex_sim)), 4)}
    report["selfcheck"] = sc
    report["gold_self_eval"] = {"exam": V5.gold_self_eval(exam), "mid": V5.gold_self_eval(mid), "exam_en": V5.gold_self_eval(exam_en)}
    report["arithmetic_check"] = M6.arithmetic_report(qa)
    report["forms"] = V5.form_table(qa, exam)

    def ex_samples(items: list[Record], key: str, k: int = 30) -> list[Any]:
        pick = random.Random(_h("ex61", key)).sample(items, min(k, len(items)))
        return [(i["question"], i.get("choices"), i["answer"]) for i in pick]

    def tr_samples(rows_: list[Record], key: str, k: int = 30) -> list[Any]:
        pick = random.Random(_h("tr61", key)).sample(rows_, min(k, len(rows_)))
        return [(V5.train_question(r), r["completion"][0]["content"]) for r in pick]

    hand_tr = [r for r in final["boss"] if r["metadata"].get("handcrafted")]
    report["samples"] = {
        "synergy": tr_samples([r for r in final["synergy"] if r["metadata"]["answer_format"] == "natural"], "sy"),
        "boss_handcrafted": tr_samples(hand_tr, "bh"),
        "events": tr_samples(final["events"], "ev"),
        "play_timing": tr_samples(final["play_timing"], "pt"),
    }
    report["exam_samples"] = {
        "synergy": ex_samples([i for i in exam if i["metadata"].get("exam_skill") == "synergy"], "sy"),
        "boss_handcrafted": ex_samples([i for i in exam if i["metadata"].get("handcrafted") and str(i["metadata"].get("origin", "")) == "merged_v6_1/boss_mechanics"], "bh"),
        "events": ex_samples([i for i in exam if str(i["metadata"].get("origin", "")) == "merged_v6_1/events"], "ev"),
        "play_timing": ex_samples([i for i in exam if str(i["metadata"].get("origin", "")).startswith("merged_v6_1/play_timing")], "pt"),
    }
    (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m datagen.knowledge.merged_v6_1")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reuse-work", action="store_true", help="复用 merged_v6_1_work 里的引擎中间结果")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(argv)
    report = build(force=args.force, reuse=args.reuse_work, workers=min(args.workers, 32))
    from datagen.knowledge import merged_v6_1_docs

    merged_v6_1_docs.write(report)
    print(json.dumps({k: report[k] for k in ("qa_rows", "qa_by_class", "exam", "selfcheck", "gold_self_eval")}, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
