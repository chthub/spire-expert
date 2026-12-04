"""merged_v3 全量自检：重复、泄漏、内部标识残留、交互目标措辞、排除实体、实体覆盖与引擎抽查。

``uv run python -m datagen.knowledge.merged_v3 selfcheck`` 读取 ``merged_v3/`` 并写
``selfcheck.json``。引擎抽查按可核对类型分层随机抽 300 条训练问答重新执行：
新计算题（同夹具重测）、第一批卡牌数值（引擎卡牌实例字段）、第一批成组应用题
（原夹具重放）、机制断言（engine_verify 同一检查）、组合题四层（原 replay_record）。
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter, defaultdict
from functools import cache
from multiprocessing import Pool
from typing import Any

from datagen.knowledge.merged_v3 import calc
from datagen.knowledge.merged_v3.exam import normalized
from datagen.knowledge.merged_v3.sources import DATA, ROOT, read_jsonl

Record = dict[str, Any]
OUT = DATA / "merged_v3"
SAMPLE_SEED = 20261118
SAMPLE_PLAN = {
    "calc_v3": 90,
    "base_card_number": 60,
    "base_application": 30,
    "mechanism": 60,
    "combo": 60,
}

# ---------------------------------------------------------------- 文本扫描

UPPER_SNAKE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+(?![A-Za-z0-9_])"
)
SNAKE = re.compile(r"(?<![A-Za-z0-9_])[a-z]+(?:_[a-z0-9]+)+(?![A-Za-z0-9_])")
CAMEL = re.compile(r"(?<![A-Za-z0-9_])[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+(?![A-Za-z0-9_])")
FIELD_WORDS = re.compile(
    r"move_state|answer_value|entity_id|calculated_value|cost_override|stable_idx|base_damage|base_block"
)


def qa_text(row: Record) -> str:
    return row["prompt"][1]["content"] + "\n" + row["completion"][0]["content"]


def identifier_hits(text: str) -> list[str]:
    hits = (
        UPPER_SNAKE.findall(text)
        + SNAKE.findall(text)
        + CAMEL.findall(text)
        + FIELD_WORDS.findall(text)
    )
    return hits


@cache
def _entity_index() -> tuple[
    dict[str, tuple[str, ...]], dict[str, list[tuple[str, str]]]
]:
    """中文名 → [(类别, id)]；首字索引用于最长匹配扫描。"""
    db = ROOT / "gamedb/v0.111.0"
    owners: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for kind in ("cards", "relics", "potions", "monsters", "powers"):
        for row in json.loads((db / f"{kind}.json").read_text()):
            owners[row["name"]["zhs"]].append((kind, row["id"]))
    for row in json.loads((db / "events.json").read_text()):
        owners[row["zhs"]["name"]].append(("events", row["id"]))
    index: dict[str, list[str]] = defaultdict(list)
    for name in owners:
        if len(name) >= 2:
            index[name[0]].append(name)
    return {k: tuple(sorted(v, key=len, reverse=True)) for k, v in index.items()}, dict(
        owners
    )


def mentions(text: str) -> set[tuple[str, str]]:
    index, owners = _entity_index()
    found: set[tuple[str, str]] = set()
    i = 0
    while i < len(text):
        for name in index.get(text[i], ()):
            if text.startswith(name, i):
                found.update(owners[name])
                i += len(name)
                break
        else:
            i += 1
    return found


def _scan(
    texts: list[tuple[str, str, str]],
) -> list[tuple[str, str, list[tuple[str, str]], list[str]]]:
    out = []
    for kind, ident, text in texts:
        out.append(
            (
                kind,
                ident,
                sorted(mentions(text)),
                identifier_hits(text) if kind == "qa" else [],
            )
        )
    return out


# ---------------------------------------------------------------- 引擎抽查


def _check_calc(row: Record) -> Record:
    meta = row["metadata"]
    got = calc.replay(meta)
    return {
        "ok": got == meta["answer_value"],
        "observed": got,
        "expected": meta["answer_value"],
    }


@cache
def _facts() -> dict[str, Record]:
    return {r["id"]: r for r in read_jsonl(DATA / "full_v2/facts.jsonl")}


def _check_card_number(row: Record) -> Record:
    from datagen.knowledge.engine_verify.harness import Fx

    meta = row["metadata"]
    fact = _facts().get(f"cards/{meta['entity_id']}", None)
    if fact is None:
        fact = next(
            r
            for r in _facts().values()
            if r.get("category") == "cards"
            and r.get("id", "").endswith(meta["entity_id"])
        )
    entry = fact["facts"][meta["fact_indices"][0]]
    upgraded = entry.get("variant") == "upgraded"
    fields = {
        "base_cost": "cost_override",
        "base_damage": "base_damage",
        "base_block": "base_block",
    }
    if entry["key"] not in fields:
        return {"ok": None, "reason": f"字段{entry['key']}不在引擎卡牌实例上"}
    field = fields[entry["key"]]
    character = calc.CHARACTERS.get(
        calc.gamedb("cards")[meta["entity_id"]]["character"], "Ironclad"
    )
    f = Fx.new(
        character,
        hand=[meta["entity_id"] + ("+" if upgraded else "")],
        monsters=["NIBBIT"],
    )
    observed = f.w["deck"]["hand"][0].get(field)
    return {
        "ok": observed == meta["answer_value"],
        "observed": observed,
        "expected": meta["answer_value"],
        "field": entry["key"],
        "upgraded": upgraded,
    }


@cache
def _applications() -> list[Record]:
    return list(read_jsonl(DATA / "full_v2/applications.jsonl")) + list(
        read_jsonl(DATA / "full_v2/common_rules.jsonl")
    )


def _check_application(row: Record) -> Record:
    from datagen.knowledge.diverse_applications import replay_fixture

    user = row["prompt"][1]["content"]
    matches = [a for a in _applications() if a["question"] in user]
    if not matches:
        return {"ok": False, "reason": "未找到原夹具"}
    app = max(matches, key=lambda a: len(a["question"]))
    got = replay_fixture(app["source"]["fixture"])
    expected = app.get("answer", app.get("answer_value"))
    return {
        "ok": got == expected == row["metadata"].get("answer_value", expected),
        "observed": got,
        "expected": expected,
    }


def _check_mechanism(row: Record) -> Record:
    from datagen.knowledge.engine_verify.registry import aid
    from datagen.knowledge.engine_verify.run import run_one

    meta = row["metadata"]
    result = run_one(aid(meta["category"], meta["entity_id"], meta["claim_id"]))
    return {"ok": result["verdict"] == "pass", "verdict": result["verdict"]}


@cache
def _combo_rows() -> dict[str, Record]:
    out = {}
    for name in ("pairs", "turns", "real", "identify"):
        for row in read_jsonl(DATA / f"full_combo/train_selected/{name}_train.jsonl"):
            out[row["id"]] = row
    return out


def _check_combo(row: Record) -> Record:
    from datagen.knowledge.combo.full_report import _replay_task

    result = _replay_task(_combo_rows()[row["id"]])
    return {
        "ok": bool(result.get("ok")),
        **{k: v for k, v in result.items() if k in ("reason", "observed", "expected")},
    }


def _check_render(row: Record) -> Record:
    """自然语言重写后的组合题：原记录引擎重算一致，且重写答案与原数值一致。"""
    original = _combo_rows()[row["id"]]
    replay = _check_combo(row)
    answer = original["answer"]
    text = row["completion"][0]["content"]
    if text.lstrip().startswith("{"):
        consistent = json.loads(text) == answer
    else:
        need = [str(answer["结果"])]
        if "选项" in answer:
            need.append(f"选{answer['选项']}")
        if "交互量" in answer:
            need.append(str(answer["交互量"]))
        elif answer.get("变化"):
            need.append(f"{abs(answer['变化'])}")
        consistent = all(n in text for n in need)
    return {
        "ok": bool(replay["ok"]) and consistent,
        "replay_ok": bool(replay["ok"]),
        "text_consistent": consistent,
    }


def _run_render(row: Record) -> Record:
    try:
        return {"id": row["id"], **_check_render(row)}
    except Exception as exc:  # noqa: BLE001 - 单条失败记录原因
        return {"id": row["id"], "ok": False, "reason": f"{type(exc).__name__}: {exc}"}


def render_sample(qa: list[Record], workers: int, total: int) -> Record:
    pool_rows = sorted(
        (r for r in qa if r["metadata"]["source_class"] in ("combo_l1", "combo_l4")),
        key=lambda r: r["id"],
    )
    picked = random.Random(SAMPLE_SEED + 1).sample(
        pool_rows, min(total, len(pool_rows))
    )
    with Pool(workers) as pool:
        results = pool.map(_run_render, picked, chunksize=1)
    return {
        "checked": len(results),
        "agree": sum(1 for r in results if r["ok"]),
        "replay_agree": sum(1 for r in results if r.get("replay_ok")),
        "text_agree": sum(1 for r in results if r.get("text_consistent")),
        "disagreements": [r for r in results if not r["ok"]],
    }


CHECKERS = {
    "calc_v3": _check_calc,
    "base_card_number": _check_card_number,
    "base_application": _check_application,
    "mechanism": _check_mechanism,
    "combo": _check_combo,
}


def _run_check(task: tuple[str, Record]) -> Record:
    kind, row = task
    try:
        result = CHECKERS[kind](row)
    except Exception as exc:  # noqa: BLE001 - 单条失败记录原因，不中断抽查
        result = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
    return {
        "type": kind,
        "id": row["id"],
        **{
            k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in result.items()
        },
    }


def checkable_type(row: Record) -> str | None:
    meta = row["metadata"]
    cls, origin = meta["source_class"], meta.get("origin", "")
    if origin == "merged_v3/calc":
        return "calc_v3"
    if cls.startswith("combo_"):
        return "combo"
    if cls == "mechanism":
        return "mechanism"
    if cls == "base" and meta.get("question_type") in ("application", "common_rule"):
        return "base_application"
    if (
        cls == "base"
        and meta.get("category") == "cards"
        and meta.get("question_type") == "number"
        and meta.get("fact_indices")
        and type(meta.get("answer_value")) is int
        and any(
            s.get("field") in ("cost", "damage", "block")
            for s in meta.get("answer_sources", [])
        )
    ):
        return "base_card_number"
    return None


def engine_sample(qa: list[Record], workers: int, total: int) -> Record:
    from datagen.knowledge.engine_verify import run as _run  # noqa: F401  # 登记全部检查
    from datagen.knowledge.engine_verify.registry import CHECKS, aid

    rng = random.Random(SAMPLE_SEED)
    pools: dict[str, list[Record]] = defaultdict(list)
    skipped = Counter()
    for row in qa:
        kind = checkable_type(row)
        if kind == "mechanism":
            meta = row["metadata"]
            if aid(meta["category"], meta["entity_id"], meta["claim_id"]) not in CHECKS:
                skipped["mechanism_without_registered_check"] += 1
                continue
        if kind:
            pools[kind].append(row)
    scale = total / sum(SAMPLE_PLAN.values())
    tasks = []
    for kind, n in SAMPLE_PLAN.items():
        pool = sorted(pools[kind], key=lambda r: r["id"])
        tasks += [(kind, r) for r in rng.sample(pool, min(len(pool), round(n * scale)))]
    with Pool(workers) as pool:
        raw = pool.map(_run_check, tasks, chunksize=1)
    results = [r for r in raw if r.get("ok") is not None]
    not_applicable = [r for r in raw if r.get("ok") is None]
    by_type = {
        kind: {
            "checked": sum(1 for r in results if r["type"] == kind),
            "agree": sum(1 for r in results if r["type"] == kind and r["ok"]),
        }
        for kind in SAMPLE_PLAN
    }
    return {
        "seed": SAMPLE_SEED,
        "checked": len(results),
        "agree": sum(1 for r in results if r["ok"]),
        "by_type": by_type,
        "pool_sizes": {k: len(v) for k, v in pools.items()},
        "excluded_from_pools": dict(skipped),
        "not_applicable": not_applicable,
        "disagreements": [r for r in results if not r["ok"]],
    }


# ---------------------------------------------------------------- 主流程


def _random_descriptions() -> set[str]:
    """游戏描述本身写明“随机”处理牌组的遗物与事件（允许说成随机）。"""
    out = set()
    for row in json.loads((ROOT / "gamedb/v0.111.0/relics.json").read_text()):
        if "随机" in (row["desc"]["zhs"] or ""):
            out.add(row["id"])
    for row in json.loads((ROOT / "gamedb/v0.111.0/events.json").read_text()):
        if "随机" in json.dumps(
            row["zhs"].get("options") or [], ensure_ascii=False
        ) + json.dumps(row["zhs"].get("pages") or [], ensure_ascii=False):
            out.add(row["id"])
    return out


def _excluded_names() -> dict[str, str]:
    from sim.env import EXCLUDED_EVENT_IDS

    events = {
        r["id"]: r["zhs"]["name"]
        for r in json.loads((ROOT / "gamedb/v0.111.0/events.json").read_text())
    }
    names = {f"event:{eid}": events[eid] for eid in EXCLUDED_EVENT_IDS}
    names["power:GRAVITY"] = calc.gamedb("powers")["GRAVITY"]["name"]["zhs"]
    return names


def _distribution(values: list[int]) -> Record:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p5": ordered[int(len(ordered) * 0.05)],
        "median": statistics.median(ordered),
        "max": ordered[-1],
    }


def main(workers: int = 32, sample: int = 300) -> None:
    qa = list(read_jsonl(OUT / "qa.jsonl"))
    entity_docs = list(read_jsonl(OUT / "entity_documents.jsonl"))
    engine_docs = list(read_jsonl(OUT / "engine_documents.jsonl"))
    exam = list(read_jsonl(OUT / "exam.jsonl"))
    report: Record = {}

    # 1. 重复
    raw_pair = Counter(
        (r["prompt"][1]["content"], r["completion"][0]["content"]) for r in qa
    )
    pair = Counter(
        (normalized(r["prompt"][1]["content"]), r["completion"][0]["content"])
        for r in qa
    )
    by_question: dict[str, set[str]] = defaultdict(set)
    for r in qa:
        by_question[
            normalized(r["prompt"][1]["content"])
            + "|"
            + r["prompt"][1]["content"][-40:]
        ].add(r["completion"][0]["content"])
    docs = Counter(r["text"] for r in entity_docs + engine_docs)
    report["duplicates"] = {
        "identical_qa_pairs": sum(v - 1 for v in raw_pair.values() if v > 1),
        "same_answer_after_removing_format_instruction": sum(
            v - 1 for v in pair.values() if v > 1
        ),
        "identical_documents": sum(v - 1 for v in docs.values() if v > 1),
        "same_prompt_multiple_answers": sum(
            1 for v in by_question.values() if len(v) > 1
        ),
        "examples": [k[0][:80] for k, v in pair.items() if v > 1][:10],
    }

    # 2. 泄漏：题面、组合题种子与手牌、保留种子
    train_q = {normalized(r["prompt"][1]["content"]) for r in qa}
    leaks = [i["id"] for i in exam if normalized(i["question"]) in train_q]
    combo_train = [r for r in qa if r["metadata"]["source_class"].startswith("combo_")]
    combo_exam = [i for i in exam if i["metadata"]["source_class"].startswith("combo_")]

    def hand_key(meta: Record) -> tuple[str, ...]:
        return tuple(
            sorted(str(c).split("+")[0] for c in meta.get("hand_card_ids") or [])
        )

    seed_overlap = {}
    hand_overlap = {}
    for layer in (1, 2, 3, 4):
        tr = [r["metadata"] for r in combo_train if r["metadata"]["layer"] == layer]
        ex = [i["metadata"] for i in combo_exam if i["metadata"]["layer"] == layer]
        if layer == 3:
            seed_overlap[layer] = len(
                {m.get("seed") for m in tr} & {m.get("seed") for m in ex} - {None}
            )
        hand_overlap[layer] = len(
            {hand_key(m) for m in tr} & {hand_key(m) for m in ex} - {()}
        )
    reserved = Counter()

    def scan_seeds(obj: Any, cls: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("seed", "split_seed") and type(v) is int and 0 <= v <= 19:
                    reserved[cls] += 1
                elif k == "seeds" and isinstance(v, list):
                    reserved[cls] += sum(
                        1 for s in v if type(s) is int and 0 <= s <= 19
                    )
                else:
                    scan_seeds(v, cls)
        elif isinstance(obj, list):
            for v in obj:
                scan_seeds(v, cls)

    for r in qa + entity_docs:
        scan_seeds(r["metadata"], r["metadata"]["source_class"])
    report["leakage"] = {
        "exam_questions_in_train": len(leaks),
        "combo_layer3_seed_overlap": seed_overlap.get(3, 0),
        "combo_hand_overlap_by_layer": hand_overlap,
        "reserved_seeds_0_19_in_train_metadata": {
            k: v for k, v in reserved.items() if v
        },
    }

    # 3/5/6. 文本扫描（并行）
    texts = [("qa", r["id"], qa_text(r)) for r in qa]
    texts += [("doc", r["id"], r["text"]) for r in entity_docs + engine_docs]
    texts += [
        (
            "exam",
            str(i["id"]),
            i["question"] + json.dumps(i.get("choices") or {}, ensure_ascii=False),
        )
        for i in exam
    ]
    chunks = [texts[i : i + 2000] for i in range(0, len(texts), 2000)]
    with Pool(workers) as pool:
        scanned = [x for part in pool.map(_scan, chunks) for x in part]
    class_of = {
        r["id"]: r["metadata"]["source_class"] for r in qa + entity_docs + engine_docs
    }
    class_of.update({str(i["id"]): i["metadata"]["source_class"] for i in exam})
    ident = Counter()
    ident_examples: dict[str, list[str]] = defaultdict(list)
    for kind, rid, _, hits in scanned:
        if kind == "qa" and hits:
            cls = class_of[rid]
            ident[cls] += 1
            if len(ident_examples[cls]) < 8:
                ident_examples[cls].append(f"{rid}: {sorted(set(hits))[:4]}")
    report["identifier_residue"] = {
        "qa_rows_with_hits": dict(ident),
        "examples": dict(ident_examples),
    }

    # 4. 交互式目标措辞
    from datagen.knowledge.interactive_targets import prose_violations, rules

    interactive = {(r.spec.category, r.spec.entity) for r in rules()}
    interactive_ids = {e for _, e in interactive}
    random_desc = _random_descriptions()
    flagged, allowed = [], Counter()
    for kind, rid, entity, text in [
        ("qa", r["id"], r["metadata"].get("entity_id"), r["completion"][0]["content"])
        for r in qa
    ] + [
        ("doc", r["id"], r["id"].rsplit("/", 1)[-1], r["text"])
        for r in entity_docs + engine_docs
    ]:
        if entity not in interactive_ids:
            continue
        for sentence in prose_violations(text):
            if entity in random_desc and "随机" in sentence:
                allowed["游戏描述写明随机"] += 1
            elif re.search(r"唯一合格|只有一张|一张合格|三张时|不多于", sentence):
                allowed["合格候选不多于所需数量时直接处理"] += 1
            else:
                flagged.append({"type": kind, "id": rid, "sentence": sentence})
    report["interactive_targets"] = {
        "entities_checked": len(interactive_ids),
        "violations": len(flagged),
        "allowed_by_rule": dict(allowed),
        "examples": flagged[:10],
    }

    # 5. 排除实体
    names = _excluded_names()
    excluded_hits: dict[str, Counter[str]] = {key: Counter() for key in names}
    for key, name in names.items():
        ident_token = key.split(":", 1)[1]
        for kind, rid, text in texts:
            if name in text or (
                ident_token in text
                and re.search(rf"(?<![A-Z_]){ident_token}(?![A-Z_])", text)
            ):
                excluded_hits[key][f"{kind}:{class_of.get(rid, '?')}"] += 1
    report["excluded_entities"] = {
        f"{k}（{names[k]}）": dict(v) for k, v in excluded_hits.items()
    }

    # 6. 实体覆盖
    db_ids = {
        "cards": sorted(calc.gamedb("cards")),
        "relics": sorted(calc.gamedb("relics")),
        "potions": sorted(calc.gamedb("potions")),
        "monsters": sorted(calc.gamedb("monsters")),
        "events": sorted(
            r["entity_id"]
            for r in read_jsonl(DATA / "full_batch2_v2/events/entities.jsonl")
        ),
        "powers": sorted(
            r["entity_id"]
            for r in read_jsonl(DATA / "full_batch2_v2/powers/entities.jsonl")
        ),
    }
    from datagen.knowledge.merged_v3.cleanup import EXCLUDED_ONLY

    db_ids = {
        cat: [i for i in ids if i not in EXCLUDED_ONLY] for cat, ids in db_ids.items()
    }
    train_count: Counter[tuple[str, str]] = Counter()
    exam_count: Counter[tuple[str, str]] = Counter()
    exam_items = {str(i["id"]): i for i in exam}
    for kind, rid, found, _ in scanned:
        keys = {(key[0], key[1]) for key in found}
        if kind == "exam":
            item = exam_items[rid]
            eid = item.get("entity_id") or item["metadata"].get("entity_id")
            if eid and item.get("category") in db_ids:
                keys.add((item["category"], eid))
            for key in keys:
                exam_count[key] += 1
        else:
            for key in keys:
                train_count[key] += 1
    for r in qa + entity_docs:
        eid, cat = r["metadata"].get("entity_id"), r["metadata"].get("category")
        if (
            eid
            and cat in db_ids
            and (cat, eid)
            not in {
                tuple(k)
                for k in mentions(qa_text(r) if r["sample_type"] == "qa" else r["text"])
            }
        ):
            train_count[(cat, eid)] += 1
    coverage = {}
    for cat, ids in db_ids.items():
        train_values = [train_count[(cat, i)] for i in ids]
        exam_values = [exam_count[(cat, i)] for i in ids]
        coverage[cat] = {
            "entities": len(ids),
            "train": _distribution(train_values),
            "exam": _distribution(exam_values),
            "train_zero": [i for i in ids if train_count[(cat, i)] == 0],
            "train_low_lt10": [i for i in ids if 0 < train_count[(cat, i)] < 10],
            "train_low_lt5": [i for i in ids if 0 < train_count[(cat, i)] < 5],
            "exam_zero": [i for i in ids if exam_count[(cat, i)] == 0],
        }
    report["coverage"] = coverage
    report["coverage_note"] = (
        "按训练行（问答＝问＋答，文档＝全文）与闭卷题面＋选项中出现的中文名最长匹配计数；同名实体（如同名卡牌与能力）各计一次；另加元数据实体编号命中但正文无名称的行。"
    )

    # 7. 引擎抽查
    report["engine_resample"] = engine_sample(qa, workers, sample)
    report["combo_render_resample"] = render_sample(qa, workers, 200)
    (OUT / "selfcheck.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("coverage",)},
            ensure_ascii=False,
        )[:6000]
    )
