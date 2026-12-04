"""合并冻结的 v6_2 和八组隐藏规则，修订已核对的知识；不运行模拟器或训练。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from datagen.knowledge import merged_v5 as V5
from datagen.knowledge import merged_v6 as V6
from datagen.knowledge import merged_v7_revisions as R
from datagen.knowledge import terminology as T
from datagen.knowledge.hidden_rules_v1 import normalized as hidden_normalized
from datagen.knowledge.merged_v3.build import (
    DOC_VARIANTS,
    canonical_qa_sha,
    count_tokens,
)
from datagen.knowledge.merged_v3.exam import normalized
from datagen.knowledge.merged_v3.sources import DATA, ROOT
from eval.knowledge_exam import grade_question

Record = dict[str, Any]
SRC = DATA / "merged_v6_2"
HIDDEN = DATA / "hidden_rules_v1"
OUT = DATA / "merged_v7"
REVISION = OUT.name
REPORT = ROOT / "log/知识数据_merged_v7.md"
TRAIN_FILES = DOC_VARIANTS["qa_entity_engine_code"]
PROTECTED = {
    "gold_v1": V6.GOLD,
    "robust_v1": V6.ROBUST,
    "通用回归集": ROOT / "data/eval/general_regression_v1/questions.jsonl",
}


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def write_rows(path: Path, rows: list[Record]) -> str:
    digest = hashlib.sha256()
    with path.open("wb") as stream:
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            stream.write(line)
            digest.update(line)
    return digest.hexdigest()


def index(rows: list[Record]) -> dict[str, Record]:
    out = {r["id"]: r for r in rows}
    if len(out) != len(rows):
        raise ValueError("记录 ID 重复")
    return out


def reserved(obj: Any) -> bool:
    def held(value: Any) -> bool:
        return type(value) is int and 0 <= value < 20

    if isinstance(obj, dict):
        return any(
            (key in {"seed", "split_seed"} and held(value))
            or (key == "seeds" and isinstance(value, list) and any(map(held, value)))
            or reserved(value)
            for key, value in obj.items()
        )
    return isinstance(obj, list) and any(map(reserved, obj))


def delta(old_rows: list[Record], new_rows: list[Record]) -> Record:
    old, new = index(old_rows), index(new_rows)
    return {
        "old": len(old),
        "new": len(new),
        "added": [k for k in new if k not in old],
        "corrected": [k for k in old if k in new and old[k] != new[k]],
        "deleted": [k for k in old if k not in new],
    }


def mid_exam(
    old_mid: list[Record], exam: list[Record], hidden: list[Record]
) -> list[Record]:
    by_id = index(exam)
    rng = random.Random(20261120)
    groups = sorted({r["metadata"]["rule_group"] for r in hidden})
    selected = [
        rng.choice([r for r in hidden if r["metadata"]["rule_group"] == g])
        for g in groups
    ]
    remaining = [r for r in hidden if r not in selected]
    selected += rng.sample(remaining, 40 - len(selected))
    return [by_id[i["id"]] for i in old_mid if i["id"] in by_id] + sorted(
        selected, key=lambda r: r["id"]
    )


def checks(
    data: dict[str, list[Record]],
    exam: list[Record],
    english: list[Record],
    hidden_qa: list[Record],
    hidden_exam: list[Record],
) -> Record:
    qa = data["qa.jsonl"]
    train = [r for rows in data.values() for r in rows]
    index(train)
    index(exam + english)
    train_q = {normalized(V5.train_question(r)) for r in qa}
    train_q.update(normalized(r["text"]) for r in train if r["sample_type"] != "qa")
    protected = {k: V5.read(p) for k, p in PROTECTED.items()}
    overlaps = {}
    for name, rows in {"中文题库": exam, "英文题库": english, **protected}.items():
        ids = {r["id"] for r in rows if "id" in r}
        overlaps[name] = {
            "scanned": len(rows),
            "train_question_overlap": sum(
                normalized(r["question"]) in train_q for r in rows
            ),
            "train_id_overlap": sum(r["id"] in ids for r in train),
        }
    situ = V5.selfcheck(qa, exam)
    hidden_train_q = {hidden_normalized(V5.train_question(r)) for r in hidden_qa}
    hidden_exam_q = {hidden_normalized(r["question"]) for r in hidden_exam}
    train_cases, exam_cases = (
        {
            r["metadata"]["scenario_key"]
            for r in rows
            if r["metadata"].get("scenario_key")
        }
        for rows in (hidden_qa, hidden_exam)
    )
    signatures = V6.gold_signatures()
    errors = {
        "reserved_seed_rows": [r["id"] for r in train if reserved(r["metadata"])],
        "obsolete_rows": [
            r["id"]
            for r in train + exam + english
            if R.OBSOLETE.search(T.record_text(r))
        ],
        "gold_signature_overlap": [
            r["id"] for r in qa if V6.gold_overlap(V5.train_question(r), signatures)
        ],
        "hidden_normalized_overlap": len(hidden_train_q & hidden_exam_q),
        "hidden_scenario_overlap": len(train_cases & exam_cases),
        "train_exam_verbatim": situ["train_exam_verbatim"],
        "choice_question_options_overlap": situ["choice_question_options_overlap"],
        "fact_situation_overlap": situ["fact_situation_overlap"],
        "external_overlap": {
            k: v
            for k, v in overlaps.items()
            if v["train_question_overlap"] or v["train_id_overlap"]
        },
    }
    if any(errors.values()):
        raise ValueError(json.dumps(errors, ensure_ascii=False))
    changed = (
        hidden_qa
        + hidden_exam
        + [r for r in qa + exam if r["metadata"].get("v7_revision")]
    )
    terms = T.scan_records(
        changed
        + [
            r
            for r in data["entity_documents.jsonl"]
            if r["metadata"].get("v7_revision")
        ]
    )
    if terms["records_with_errors"]:
        raise ValueError(f"术语阻断：{terms['findings']}")
    revised_protocol_qa = [
        r
        for r in qa
        if r["metadata"].get("v7_revision")
        and r["metadata"].get("answer_format") == "yes_no"
    ]
    for row in revised_protocol_qa:
        md = row["metadata"]
        item = {"answer": md["answer_value"], "metadata": {"form": "yes_no"}}
        if not grade_question(row["completion"][0]["content"], item)["correct"]:
            raise ValueError(f"修订训练判断题格式不符：{row['id']}")
    self_eval = V5.gold_self_eval(exam + english)
    if (
        self_eval["strict"] != self_eval["items"]
        or self_eval["loose"] != self_eval["items"]
    ):
        raise ValueError(f"题库金标自评失败：{self_eval}")
    return {
        "checks": errors,
        "overlaps": overlaps,
        "term_records": terms["records"],
        "gold_self_eval": self_eval,
    }


def revise(
    old: dict[str, list[Record]], previous: list[Record]
) -> tuple[dict[str, list[Record]], list[Record]]:
    from copy import deepcopy

    qa, entity, engine, exam = map(index, (*old.values(), previous))
    for rid, edit in R.QUESTIONS.items():
        qa[rid] = deepcopy(qa[rid])
        R.revise_qa(qa[rid], edit)
    for rid, (issue, text) in R.DOCS.items():
        entity[rid] = deepcopy(entity[rid])
        entity[rid]["text"] = text
        R.mark(entity[rid], issue, {"U32": R.U32, "U33": R.U33, "U38": R.U38}[issue])
    for rid in R.ENGINE_RULES:
        engine[rid] = deepcopy(engine[rid])
        R.revise_engine(engine[rid])
    for rid in R.EXAM_IDS:
        exam[rid] = deepcopy(exam[rid])
        R.revise_exam(exam[rid])
    return {
        filename: list(rows.values())
        for filename, rows in zip(TRAIN_FILES, (qa, entity, engine), strict=True)
    }, list(exam.values())


def manifests(
    out: Path, data: dict[str, list[Record]], tokens: dict[str, int]
) -> Record:
    qa_sha = canonical_qa_sha(data["qa.jsonl"])
    configs = {
        name: {
            "files": list(files),
            "samples": sum(len(data[f]) for f in files),
            "tokens": sum(tokens[r["id"]] for f in files for r in data[f]),
            "qa_sha256": qa_sha,
            "stage": f"{REVISION}/all_full",
            "trainer_ready": True,
        }
        for name, files in DOC_VARIANTS.items()
    }
    save_json(out / "config_manifests.json", configs)
    holdout = {
        c["id"] for c in json.loads((out / "holdout_cards.json").read_text())["cards"]
    }
    filtered = {
        f: [r for r in rows if not (V5.is_application(r) and V5._involves(r, holdout))]
        for f, rows in data.items()
    }
    (out / "mixtures").mkdir()
    stats: Record = {}

    def save(mix: Record) -> None:
        path = out / "mixtures" / f"{mix['name']}.json"
        path.write_text(json.dumps(mix, ensure_ascii=False) + "\n")
        stats[mix["name"]] = mix["stats"]

    for name in V5.MIXTURES:
        for variant in DOC_VARIANTS:
            m = V5.mixture(name, variant, data, tokens)
            h = V5.mixture(name, variant, filtered, tokens)
            h.update(
                name=f"{m['name']}_holdout_cards",
                holdout_cards_file="holdout_cards.json",
                removed_rows=m["stats"]["rows"] - h["stats"]["rows"],
            )
            save(m)
            save(h)
    for suffix, classes in (("A", ("base", "boss")), ("B", None)):
        m = V5.mixture("base_only", "qa_entity_code", data, tokens, classes)
        m.update(
            name=f"base_only_en_ab_{suffix}",
            comparison="A＝基础中文＋首领，B＝A＋纯英文问答",
        )
        save(m)
    return {"configs": configs, "mixtures": stats}


def build(out: Path) -> Record:
    old = {f: V5.read(SRC / f) for f in TRAIN_FILES}
    previous, previous_mid, english = (
        V5.read(SRC / f) for f in ("exam.jsonl", "mid_exam.jsonl", "exam_en.jsonl")
    )
    hidden_qa, hidden_exam = (V5.read(HIDDEN / f) for f in ("qa.jsonl", "exam.jsonl"))
    if (len(hidden_qa), len(hidden_exam)) != (1323, 546):
        raise ValueError("输入不是八组隐藏规则的完整版本")
    data, exam = revise(old, previous)
    data["qa.jsonl"].extend(hidden_qa)
    exam.extend(hidden_exam)
    mid = mid_exam(previous_mid, exam, hidden_exam)
    report = checks(data, exam, english, hidden_qa, hidden_exam)
    report["revision"] = REVISION
    report["changes"] = {f: delta(old[f], data[f]) for f in TRAIN_FILES}
    for filename, before, after in (
        ("exam.jsonl", previous, exam),
        ("mid_exam.jsonl", previous_mid, mid),
        ("exam_en.jsonl", english, english),
    ):
        report["changes"][filename] = delta(before, after)
    # 保留原 ID 与原顺序；修订表和对照表都可脱离行号复查。
    before = {r["id"]: i for i, r in enumerate(previous, 1)}
    after = {r["id"]: i for i, r in enumerate(exam, 1)}
    corrected = set(report["changes"]["exam.jsonl"]["corrected"])
    write_rows(
        out / "exam_revision_map.jsonl",
        [
            {
                "id": rid,
                "v6_2_number": before.get(rid),
                "v7_number": after.get(rid),
                "status": "added"
                if rid not in before
                else "deleted"
                if rid not in after
                else "corrected"
                if rid in corrected
                else "unchanged",
            }
            for rid in dict.fromkeys([*before, *after])
        ],
    )
    for f, rows in data.items():
        write_rows(out / f, rows)
    for f in ("exam_en.jsonl", "holdout_cards.json"):
        shutil.copyfile(SRC / f, out / f)
    exam_sha = write_rows(out / "exam.jsonl", exam)
    mid_sha = write_rows(out / "mid_exam.jsonl", mid)
    save_json(
        out / "mid_exam_manifest.json",
        {
            "size": len(mid),
            "mid_sha256": mid_sha,
            "exam_sha256": exam_sha,
            "revision": REVISION,
        },
    )
    tokens = count_tokens([r for rows in data.values() for r in rows])
    report.update(manifests(out, data, tokens))
    old_mix = SRC / "mixtures/all_full__qa_only.json"
    report["old_qa_by_class"] = json.loads(old_mix.read_text())["stats"]["by_class"]
    report["old_configs"] = json.loads((SRC / "config_manifests.json").read_text())
    report["hidden_train_tokens"] = sum(tokens[r["id"]] for r in hidden_qa)
    tr = Counter(r["metadata"]["rule_group"] for r in hidden_qa)
    ex = Counter(r["metadata"]["rule_group"] for r in hidden_exam)
    report["hidden_groups"] = {
        g: {"train": tr[g], "exam": ex[g]} for g in sorted(tr.keys() | ex.keys())
    }
    save_json(out / "build_report.json", report)
    (out / "DATA_CARD.md").write_text(render(report))
    return report


def render(r: Record) -> str:
    changes = r["changes"]
    qa, old_qa = r["mixtures"]["all_full__qa_only"], r["old_qa_by_class"]
    lines = [
        "# 知识数据 merged_v7",
        "",
        f"训练问答 **{qa['rows']:,} 条**，中文题库 **{changes['exam.jsonl']['new']:,} 题**。合入八组隐藏规则（{len(changes['qa.jsonl']['added']):,} 条训练、{len(changes['exam.jsonl']['added']):,} 道留出题），并按现行模拟器规则修订；不含本轮待定稿的读局面题和工具用法。数据在 `data/knowledge/v0/merged_v7/`。",
        "",
        "复建：`uv run python -m datagen.knowledge.merged_v7 --force`。冻结输入只读，不运行训练。",
        "",
        "## 规模与占比",
        "",
        "以既有 Qwen3-4B tokenizer 和原计数口径比较（问答含聊天标记，文档计结束标记）。隐藏规则归 `base`，共 "
        + f"{r['hidden_train_tokens']:,} token。",
        "",
        "| 清单 | v6_2 条数 | v7 条数 | v6_2 token | v7 token |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, new in r["configs"].items():
        old = r["old_configs"][key]
        lines.append(
            f"| `all_full__{key}` | {old['samples']:,} | {new['samples']:,} | {old['tokens']:,} | {new['tokens']:,} |"
        )
    lines += [
        "",
        "下表分母为各版问答总条数、问答总 token。",
        "",
        "| 类别 | v6_2 条数（占比） | v7 条数（占比） | v6_2 token（占比） | v7 token（占比） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cls, new in qa["by_class"].items():
        old = old_qa[cls]
        vals = [
            (old[k], sum(c[k] for c in old_qa.values()))
            if v == "old"
            else (new[k], qa[k])
            for k in ("rows", "tokens")
            for v in ("old", "new")
        ]
        lines.append(
            f"| `{cls}` | "
            + " | ".join(f"{n:,}（{n / total:.2%}）" for n, total in vals)
            + " |"
        )
    lines += [
        "",
        "延续 `base_only`、`all_no_combo`、`all_balanced`、`all_full` 的三个文档变体、留出牌变体及中英文 A/B，共 "
        + f"{len(r['mixtures'])} 份混合清单。",
        "",
        "## 修订与题号对照",
        "",
        "| 文件 | v6_2 | v7 | 新增 | 更正 | 删除 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for f, change in changes.items():
        lines.append(
            f"| `{f}` | {change['old']:,} | {change['new']:,} | {len(change['added']):,} | {len(change['corrected']):,} | {len(change['deleted']):,} |"
        )
    lines += [
        "",
        "旧题 ID 与位置保持对应；`exam_revision_map.jsonl` 列中文题库的旧题号、新题号（从 1 开始）和状态。中途集保留旧题的成员与顺序，并补抽 40 道隐藏规则题；完整更正 ID 见 `build_report.json`。",
        "",
        "| 编号 | 修订内容 |",
        "| --- | --- |",
        "| U32 | 冷光合唱团同时检查可用遗物袋，变形灵林谷按可变化牌计数，滑脚木桥要求至少一张可移除牌，人形洞穴之地允许合格 X 费牌。更正 4 份实体文档及清单内 22 条门槛问答；同步事件引擎摘录，并修订移除、附魔及变化目标的问答与辨析题。木雕与螺旋漩涡的资格来自隐藏规则，仍默认排除。 |",
        "| U33 | 顺走文档及辨析题明确击杀后可领取或放弃，领取才加回原牌；专属奖励与普通牌奖独立，金币独立结算。 |",
        "| U38 | 熵抽牌后可选目标、要选足层数；手牌不足自动全选。修订实体、原理与应用问答、题库及回合开始引擎摘录。 |",
        "| U42–U45 | 战斗单体药水可选敌；合法页面可弃瓶、可对随时型药水在战斗外使用。自选战后奖励可任意顺序逐项领取或放弃，满栏可先弃瓶；宝箱遗物可跳过。更正相关引擎摘录。 |",
        "| U28–U30 | 奖励引擎摘录注明白兽雕像强制掉落不改保底、空稀有度循环替补、商店遗物袋无合格商品以 1 金币的头环兜底。 |",
        "| U37、U39 | 在变化引擎摘录区分战斗外状态牌和状态稀有度的衍生牌，按实际所属牌池取样。 |",
        "",
        "U32 问答号：冷光合唱团 12–17、变形灵林谷 6–11、滑脚木桥与人形洞穴之地各 6、7、9–11。",
        "",
        "## 检查",
        "",
        "| 核对范围 | 评测行数 | 训练题面重合 | 训练 ID 重合 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, val in r["overlaps"].items():
        lines.append(
            f"| {key} | {val['scanned']:,} | {val['train_question_overlap']} | {val['train_id_overlap']} |"
        )
    ev = r["gold_self_eval"]
    lines += [
        "",
        "- 训练元数据中保留种子 0–19：0 条；隐藏规则训练／题库局面键重合：0；题面＋选项重合：0；真标准场景签名重合：0。",
        f"- 新增及修订问答、实体文档术语检查：{r['term_records']:,} 条，阻断 0。中文加英文题库金标自评：严格 {ev['strict']:,}/{ev['items']:,}、宽松 {ev['loose']:,}/{ev['items']:,}。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="重建 merged_v7，不修改输入目录"
    )
    force = parser.parse_args().force
    if OUT.exists() and not force:
        parser.error(f"{OUT} 已存在；重建请用 --force")
    with TemporaryDirectory(prefix=".merged_v7-", dir=OUT.parent) as tmp:
        staged = Path(tmp) / REVISION
        staged.mkdir()
        result = build(staged)
        if OUT.exists():
            shutil.rmtree(OUT)
        staged.rename(OUT)
    REPORT.write_text(render(result))
    print(
        f"{OUT}：{result['configs']['qa_only']['samples']} 条问答，{result['changes']['exam.jsonl']['new']} 道中文题库"
    )


if __name__ == "__main__":
    main()
