"""合并五类知识数据为 merged_v3：训练文件、闭卷题库、中途评测集与混合配置清单。

``uv run python -m datagen.knowledge.merged_v3 build [--force] [--workers N]``

只读既有目录；``--force`` 只清空 ``merged_v3/`` 本身。训练文件名与字段沿用
``train/sft/knowledge_data.py``：``qa.jsonl``、``entity_documents.jsonl``、
``engine_documents.jsonl`` 与 ``config_manifests.json``（全量三配置）。
混合配置在 ``mixtures/`` 只列样本 id 与按类别的采样权重，不复制数据。
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datagen.knowledge.merged_v3 import calc, cleanup, combo_render, exam, sources
from datagen.knowledge.merged_v3.sources import DATA, ROOT, SOURCE_CLASSES

Record = dict[str, Any]
OUT = DATA / "merged_v3"
TOKENIZER = ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json"
RULES_AUDIT = DATA / "merged_v3_work/general_rules_audit.json"
ROUND1_MID = ROOT / "outputs/sft/knowledge-full-r1-20261116/input/mid_exam.jsonl"
DOC_VARIANTS = {
    "qa_only": ("qa.jsonl",),
    "qa_entity_code": ("qa.jsonl", "entity_documents.jsonl"),
    "qa_entity_engine_code": (
        "qa.jsonl",
        "entity_documents.jsonl",
        "engine_documents.jsonl",
    ),
}
MIXTURES = {
    "base_only": ("base",),
    "all_no_combo": ("base", "structure", "batch2", "mechanism"),
    "all_balanced": SOURCE_CLASSES,
    "all_full": SOURCE_CLASSES,
}
COMBO_TOKEN_SHARE = 0.25


def write_jsonl(path: Path, rows: list[Record]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode(
        "utf-8"
    )
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def canonical_qa_sha(rows: list[Record]) -> str:
    """与 train/sft/knowledge_data.load_rows 的清单校验相同的 canonical SHA。"""
    canonical = "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True)
        for r in rows
        if r["sample_type"] == "qa"
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def chat_text(row: Record) -> str:
    return "".join(
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        for m in row["prompt"] + row["completion"]
    )


def count_tokens(rows: list[Record]) -> dict[str, int]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER))
    texts = [chat_text(r) if r["sample_type"] == "qa" else r["text"] for r in rows]
    counts: dict[str, int] = {}
    for start in range(0, len(rows), 4096):
        batch = tok.encode_batch(texts[start : start + 4096], add_special_tokens=False)
        for row, enc in zip(rows[start : start + 4096], batch, strict=True):
            counts[row["id"]] = len(enc.ids) + (0 if row["sample_type"] == "qa" else 1)
    return counts


def calc_outputs(workers: int) -> tuple[list[Record], list[Record], list[Record]]:
    fits = calc.build_fits(workers)
    train: list[Record] = []
    exam_items: list[Record] = []
    for fit in fits:
        for record in fit["facts"]:
            fact = calc.fact_from_record(record)
            if fact.split == "train":
                for row in calc.qa_rows(fact):
                    row["metadata"]["source_class"] = "base"
                    row["metadata"]["origin"] = "merged_v3/calc"
                    train.append(row)
            else:
                item = calc.exam_item(fact)
                item["metadata"]["source_class"] = "base"
                item["metadata"]["origin"] = "merged_v3/calc"
                exam_items.append(item)
    return train, exam_items, fits


def calc_coverage(fits: list[Record]) -> Record:
    out: Record = {}
    for category in ("cards", "potions", "monsters"):
        rows = [f for f in fits if f["category"] == category]
        covered = [f for f in rows if f["facts"]]
        out[category] = {
            "entities": len(rows),
            "covered": len(covered),
            "train_facts": sum(
                1 for f in covered for x in f["facts"] if x["split"] == "train"
            ),
            "exam_facts": sum(
                1 for f in covered for x in f["facts"] if x["split"] == "exam"
            ),
            "kinds": dict(Counter(k for f in covered for k in f["kinds"])),
            "uncovered_reasons": dict(
                Counter(f["reason"] for f in rows if not f["facts"])
            ),
            "uncovered": sorted(f["entity_id"] for f in rows if not f["facts"]),
        }
    out["cards"]["bespoke_v2_applications"] = sorted(calc.BESPOKE)
    out["relics"] = {
        "entities": len(calc.gamedb("relics")),
        "covered": 0,
        "reason": "遗物数值多为触发型（回合／战斗计数、拾取时），单牌夹具中没有可成组变化的直接算式；其交互计算由组合题第1／4层覆盖。",
    }
    return out


def yes_no_exam(item: Record) -> bool:
    if (
        item["answer"] in ("是", "否")
        and type(item["answer"]) is str
        and "choices" not in item
    ):
        item["answer"] = item["answer"] == "是"
        item["metadata"]["yes_no_unified"] = True
        return True
    return False


def mixture(
    name: str,
    variant: str,
    rows_by_file: dict[str, list[Record]],
    tokens: dict[str, int],
) -> Record:
    classes = MIXTURES[name]
    ids: dict[str, dict[str, list[str]]] = {}
    class_tokens: Counter[str] = Counter()
    class_rows: Counter[str] = Counter()
    for filename in DOC_VARIANTS[variant]:
        grouped: dict[str, list[str]] = defaultdict(list)
        for row in rows_by_file[filename]:
            cls = row["metadata"]["source_class"]
            if cls in classes:
                grouped[cls].append(row["id"])
                class_tokens[cls] += tokens[row["id"]]
                class_rows[cls] += 1
        ids[filename] = dict(grouped)
    weights = {cls: 1.0 for cls in classes}
    if name == "all_balanced":
        combo = sum(v for k, v in class_tokens.items() if k.startswith("combo_"))
        rest = sum(v for k, v in class_tokens.items() if not k.startswith("combo_"))
        w = COMBO_TOKEN_SHARE * rest / ((1 - COMBO_TOKEN_SHARE) * combo)
        for cls in classes:
            if cls.startswith("combo_"):
                weights[cls] = round(w, 6)
    weighted = {cls: class_tokens[cls] * weights[cls] for cls in classes}
    total_weighted = sum(weighted.values())
    return {
        "name": f"{name}__{variant}",
        "mixture": name,
        "doc_variant": variant,
        "files": list(DOC_VARIANTS[variant]),
        "weight_semantics": "每个样本每轮期望被采样的次数；1为全量一次，小于1为按该比例随机抽取（每轮重新抽）。",
        "class_weights": weights,
        "stats": {
            "rows": sum(class_rows.values()),
            "tokens": sum(class_tokens.values()),
            "weighted_rows": round(sum(class_rows[c] * weights[c] for c in classes), 1),
            "weighted_tokens": round(total_weighted),
            "by_class": {
                cls: {
                    "rows": class_rows[cls],
                    "tokens": class_tokens[cls],
                    "weight": weights[cls],
                    "weighted_tokens": round(weighted[cls]),
                    "weighted_token_share": round(weighted[cls] / total_weighted, 4)
                    if total_weighted
                    else 0,
                }
                for cls in classes
            },
        },
        "ids": ids,
    }


def dedupe(rows: list[Record], key: Any) -> tuple[list[Record], dict[str, int]]:
    """完全相同的问答（问＋答）或文档全文只保留首次出现。"""
    seen: set[Any] = set()
    out, removed = [], Counter()
    for row in rows:
        k = key(row)
        if k in seen:
            removed[row["metadata"]["source_class"]] += 1
            continue
        seen.add(k)
        out.append(row)
    return out, dict(removed)


def qa_text(row: Record) -> str:
    return row["prompt"][1]["content"] + "\n" + row["completion"][0]["content"]


def _class_tokens(rows: list[Record], tokens: dict[str, int]) -> dict[str, int]:
    out: Counter[str] = Counter()
    for r in rows:
        out[r["metadata"]["source_class"]] += tokens[r["id"]]
    return dict(out)


def build(force: bool = False, workers: int = 48) -> Record:
    if OUT.exists() and any(OUT.iterdir()):
        if not force:
            raise SystemExit(f"{OUT} 非空；确认重建请加 --force（只清空 merged_v3/）")
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    report: Record = {"game_version": sources.VERSION}

    calc_train, calc_exam, fits = calc_outputs(workers)
    write_jsonl(OUT / "calc/fits.jsonl", fits)
    coverage = calc_coverage(fits)
    (OUT / "calc/coverage.json").write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2) + "\n"
    )

    rules_audit = json.loads(RULES_AUDIT.read_text()) if RULES_AUDIT.exists() else None
    failed_topics = {
        f"structure.rules.{topic}"
        for topic, verdict in (rules_audit or {}).get("summary", {}).items()
        if verdict == "fail"
    }
    base_rows, base_stats = sources.base_qa()
    structure_rows = [
        r
        for r in sources.structure_qa()
        if r["metadata"].get("record_id") not in failed_topics
    ]
    qa = (
        base_rows
        + calc_train
        + structure_rows
        + sources.batch2_qa()
        + sources.mechanism_qa()
        + sources.combo_qa()
    )
    yes_no = Counter(
        r["metadata"]["source_class"] for r in qa if sources.unify_yes_no(r)
    )
    entity_docs, engine_docs = sources.documents()
    entity_docs = [
        r for r in entity_docs if r["metadata"].get("record_id") not in failed_topics
    ]
    qa, qa_dedup = dedupe(
        qa, lambda r: (r["prompt"][1]["content"], r["completion"][0]["content"])
    )
    entity_docs, doc_dedup = dedupe(entity_docs, lambda r: r["text"])
    qa, removed_qa = cleanup.drop(
        qa, lambda r: cleanup.mentions_excluded(r, qa_text(r))
    )
    entity_docs, removed_docs = cleanup.drop(
        entity_docs, lambda r: cleanup.mentions_excluded(r, r["text"])
    )
    qa, removed_low_info_qa = cleanup.drop(qa, cleanup.low_info_train)
    skeleton_before = cleanup.skeleton_stats(qa)
    qa, rewrite_report = cleanup.rewrite_skeletons(qa)
    qa, qa_dedup_after = dedupe(
        qa, lambda r: (r["prompt"][1]["content"], r["completion"][0]["content"])
    )
    skeleton_after = cleanup.skeleton_stats(qa)
    all_rows = qa + entity_docs + engine_docs
    ids = Counter(r["id"] for r in all_rows)
    duplicated = [k for k, v in ids.items() if v > 1]
    if duplicated:
        raise ValueError(f"训练样本 id 重复：{duplicated[:5]}")

    base_exam, base_exam_stats = sources.base_exam()
    exam_all = (
        base_exam
        + calc_exam
        + [
            i
            for i in sources.structure_exam()
            if i["metadata"].get("record_id") not in failed_topics
        ]
        + sources.batch2_exam()
        + sources.mechanism_exam()
        + sources.combo_exam()
    )
    exam_yes_no = sum(yes_no_exam(i) for i in exam_all)
    exam_ids = Counter(str(i["id"]) for i in exam_all)
    if any(v > 1 for v in exam_ids.values()):
        raise ValueError("闭卷题 id 重复")
    original_exam_counts = {
        "base": base_exam_stats["loaded"],
        **{
            cls: sum(1 for i in exam_all if i["metadata"]["source_class"] == cls)
            for cls in ("structure", "batch2", "mechanism")
        },
        "combo": sum(
            sum(1 for _ in sources.read_jsonl(DATA / f"full_combo/{name}_exam.jsonl"))
            for name in sources.COMBO_FILES.values()
        ),
    }
    exam_all, removed_exam = cleanup.drop(
        exam_all,
        lambda i: cleanup.mentions_excluded(
            i, i["question"] + json.dumps(i.get("choices") or {}, ensure_ascii=False)
        ),
    )
    exam_all, removed_low_info_exam = cleanup.drop(exam_all, cleanup.low_info_exam)
    supplement = cleanup.supplement_power_exam(exam_all)
    exam_all += supplement
    exam_kept, exam_report = exam.annotate(exam_all, qa)
    for item in exam_kept:
        if type(item["answer"]) is bool:
            item["metadata"]["yes_no_equivalent"] = True
    mid, mid_report = exam.mid_set(exam_kept)

    tokens = count_tokens(all_rows)
    combo_tokens = {}
    for layer, name in ((1, "pairs"), (4, "identify")):
        original = [
            sources._combo_row(raw, layer)
            for raw in sources.read_jsonl(
                DATA / f"full_combo/train_selected/{name}_train.jsonl"
            )
        ]
        before = count_tokens(original)
        after_rows = [
            r for r in qa if r["metadata"]["source_class"] == f"combo_l{layer}"
        ]
        after = [tokens[r["id"]] for r in after_rows]
        combo_tokens[f"layer{layer}"] = {
            "before_rows": len(before),
            "before_tokens": sum(before.values()),
            "before_mean": round(sum(before.values()) / len(before), 1),
            "after_rows": len(after),
            "after_tokens": sum(after),
            "after_mean": round(sum(after) / len(after), 1),
            "ask_frames": len(
                {
                    exam.skeleton(r["prompt"][1]["content"].split("。", 1)[-1])
                    for r in after_rows
                }
            ),
            "scene_frames": len(
                {
                    exam.skeleton(r["prompt"][1]["content"].split("。", 1)[0])
                    for r in after_rows
                }
            ),
        }
    rows_by_file = {
        "qa.jsonl": qa,
        "entity_documents.jsonl": entity_docs,
        "engine_documents.jsonl": engine_docs,
    }
    shas = {name: write_jsonl(OUT / name, rows) for name, rows in rows_by_file.items()}
    qa_sha = canonical_qa_sha(qa)
    manifests = {}
    for variant, files in DOC_VARIANTS.items():
        rows = [r for f in files for r in rows_by_file[f]]
        manifests[variant] = {
            "files": list(files),
            "samples": len(rows),
            "tokens": sum(tokens[r["id"]] for r in rows),
            "qa_sha256": qa_sha,
            "stage": "merged_v3/all_full",
            "trainer_ready": True,
        }
    (OUT / "config_manifests.json").write_text(
        json.dumps(manifests, ensure_ascii=False, indent=2) + "\n"
    )
    mixtures_out = OUT / "mixtures"
    mixtures_out.mkdir()
    mixture_stats = {}
    for name in MIXTURES:
        for variant in DOC_VARIANTS:
            m = mixture(name, variant, rows_by_file, tokens)
            (mixtures_out / f"{m['name']}.json").write_text(
                json.dumps(m, ensure_ascii=False) + "\n"
            )
            mixture_stats[m["name"]] = {k: v for k, v in m.items() if k != "ids"}
    write_jsonl(
        OUT / "_build/token_counts.jsonl",
        [{"id": k, "tokens": v} for k, v in tokens.items()],
    )

    exam_sha = write_jsonl(OUT / "exam.jsonl", exam_kept)
    mid_sha = write_jsonl(OUT / "mid_exam.jsonl", mid)
    (OUT / "mid_exam_manifest.json").write_text(
        json.dumps(
            {"mid_sha256": mid_sha, "exam_sha256": exam_sha, **mid_report},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    round1 = {}
    if ROUND1_MID.exists():
        data = ROUND1_MID.read_bytes()
        (OUT / "round1_mid_exam.jsonl").write_bytes(data)
        round1 = {
            "source": str(ROUND1_MID.relative_to(ROOT)),
            "sha256": hashlib.sha256(data).hexdigest(),
            "rows": data.count(b"\n"),
        }

    if rules_audit is not None:
        (OUT / "general_rules_audit.json").write_text(
            json.dumps(rules_audit, ensure_ascii=False, indent=2) + "\n"
        )
    report.update(
        general_rules={
            "summary": (rules_audit or {}).get("summary"),
            "removed_topics": sorted(failed_topics),
        },
        files=shas,
        qa_canonical_sha256=qa_sha,
        base_qa=base_stats,
        base_exam=base_exam_stats,
        yes_no_unified_train=dict(yes_no),
        dedupe={
            "qa": qa_dedup,
            "qa_after_rewrite": qa_dedup_after,
            "entity_documents": doc_dedup,
        },
        excluded_only_entities=cleanup.excluded_manifest(),
        low_information_removed={
            "qa": removed_low_info_qa,
            "exam": removed_low_info_exam,
        },
        skeletons={
            "before": skeleton_before,
            "after": skeleton_after,
            **rewrite_report,
        },
        exam_supplement={
            "count": len(supplement),
            "entities": sorted({i["entity_id"] for i in supplement}),
        },
        combo_tokens=combo_tokens,
        combo_render={
            f"layer{layer}_{split}": combo_render.rendered(layer, split)[1]
            for layer in (1, 4)
            for split in ("train", "exam")
        },
        excluded_entity_removal={
            "qa": removed_qa,
            "entity_documents": removed_docs,
            "exam": removed_exam,
        },
        yes_no_unified_exam=exam_yes_no,
        calc={
            "train_qa": len(calc_train),
            "exam": len(calc_exam),
            "coverage": {
                k: {kk: vv for kk, vv in v.items() if kk != "uncovered"}
                for k, v in coverage.items()
            },
        },
        train={
            "qa_by_class": dict(Counter(r["metadata"]["source_class"] for r in qa)),
            "entity_documents_by_class": dict(
                Counter(r["metadata"]["source_class"] for r in entity_docs)
            ),
            "engine_documents": len(engine_docs),
            "tokens_by_file_class": {
                name: _class_tokens(rows, tokens) for name, rows in rows_by_file.items()
            },
            "max_tokens": max(tokens.values()),
        },
        exam={
            "original_counts": original_exam_counts,
            "original_total": sum(original_exam_counts.values()),
            "removed_zero_delta": base_exam_stats["removed_zero_delta"],
            "removed_excluded_entities": sum(removed_exam.values()),
            "added_calc": len(calc_exam),
            "after_cleanup": len(exam_kept),
            **exam_report,
            "by_class_skill": dict(
                Counter(
                    f"{i['metadata']['source_class']}|{i['metadata']['exam_skill']}"
                    for i in exam_kept
                )
            ),
            "by_skill": dict(Counter(i["metadata"]["exam_skill"] for i in exam_kept)),
            "recall_template_seen": dict(
                Counter(
                    f"{i['metadata']['source_class']}|{i['metadata']['template_seen']}"
                    for i in exam_kept
                    if i["metadata"]["exam_skill"] == "recall"
                )
            ),
            "template_seen": dict(
                Counter(i["metadata"]["template_seen"] for i in exam_kept)
            ),
            "low_information": sum(
                1 for i in exam_kept if i["metadata"].get("low_information")
            ),
            "answer_policy": dict(
                Counter(str(i["metadata"].get("answer_policy")) for i in exam_kept)
            ),
        },
        mid=mid_report,
        round1_mid=round1,
        manifests=manifests,
        mixtures=mixture_stats,
    )
    (OUT / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    return report
