"""游戏结构知识样例聚合；只写preview，不生成全量或启动模型服务。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from datagen.knowledge import source
from datagen.knowledge.constraints import EXCLUDED_EVENT_IDS, GAME_VERSION
from datagen.knowledge.generate import token_counter

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/knowledge/v0/preview/structure"
PREVIEW = ROOT / "log/提示词预览/知识数据样例_v0.md"
HEADING = "\n## 游戏结构知识样例（v0.111.0）\n"
SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0，用自然简洁的中文回答。"
    "未另行说明时按单人、进阶0、没有额外效果理解。"
    "角色初始值指涅奥选择前；地图采用默认未完成事件排除名单，不另加禁用项。"
)
CATEGORIES = {
    "character_basics": "角色基础",
    "terms": "术语与关键词",
    "enemy_locations": "敌人出现位置",
    "map_contents": "地图内容",
    "encounter_rules": "战斗强弱与抽取规则",
}


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
        )
    )


def name_aliases(world: dict[str, Any]) -> dict[str, str]:
    aliases = {}
    monster_aliases = {}
    by_id = {}
    for category in ("cards", "relics", "potions", "monsters", "events", "encounters"):
        for row in load(ROOT / f"gamedb/v0.111.0/{category}.json"):
            names = row.get("name") or {
                lang: row.get(lang, {}).get("name") for lang in ("zhs", "eng")
            }
            zh = names.get("zhs")
            if not zh:
                continue
            by_id[row["id"]] = zh
            english = names.get("eng")
            if english:
                aliases[english.casefold()] = zh
            aliases[row["id"].replace("_", " ").title().casefold()] = zh
            aliases[row["id"].casefold()] = zh
            aliases[
                "".join(part.title() for part in row["id"].split("_")).casefold()
            ] = zh
            if category == "monsters":
                for alias in (
                    english or "",
                    row["id"],
                    row["id"].replace("_", " ").title(),
                    "".join(part.title() for part in row["id"].split("_")),
                ):
                    if alias:
                        monster_aliases[alias.casefold()] = zh
    # 位置与编组事实来自引擎，数据库仅给同一内部实体的已有中文名。
    for map_ in world["inventory"]["maps"]:
        for event in map_["events"]:
            if event["id"] in by_id:
                aliases[event["name"].casefold()] = by_id[event["id"]]
        for values in map_["encounters"].values():
            for encounter in values:
                if encounter["id"] in by_id:
                    aliases[encounter["name"].casefold()] = by_id[encounter["id"]]
    # 单怪遭遇可与怪物同英文名；正文优先怪物名，避免Nibbit被替成遭遇叙述。
    aliases.update(monster_aliases)
    if "dense vegetation" in aliases and "wriggler" in aliases:
        aliases["dense vegetation wriggler"] = (
            aliases["dense vegetation"] + "中的" + aliases["wriggler"]
        )
    for map_ in world["inventory"]["maps"]:
        aliases.pop(map_["name"].casefold(), None)
    return aliases


def localizer(aliases: dict[str, str]):
    @lru_cache(maxsize=128)
    def pattern(candidates: tuple[str, ...]):
        return re.compile(
            r"(?<![A-Za-z0-9_])(?:"
            + "|".join(re.escape(k) for k in candidates)
            + r")(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )

    def translate(text: str) -> str:
        folded = text.casefold()
        if folded in aliases:
            return aliases[folded]
        candidates = tuple(
            sorted((k for k in aliases if k in folded), key=len, reverse=True)
        )
        if not candidates:
            return text
        return pattern(candidates).sub(lambda m: aliases[m[0].casefold()], text)

    return translate


@lru_cache(maxsize=128)
def source_snapshot(
    path_string: str, modified_ns: int, size: int
) -> tuple[list[str], str]:
    path = Path(path_string)
    raw = path.read_text()
    lines = (source.production_rust(raw) if path.suffix == ".rs" else raw).splitlines()
    return lines, hashlib.sha256(raw.encode()).hexdigest()


def checked_sources(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    checked = []
    for item in items:
        path = (ROOT / item["path"]).resolve()
        if not (
            path.is_relative_to(ROOT / "third_party/spire-mentor/sts2-rs/crates")
            and path.suffix == ".rs"
            or path.is_relative_to(ROOT / "sim")
            and path.suffix == ".py"
        ):
            raise ValueError(f"结构知识证据须为生产代码：{item['path']}")
        stat = path.stat()
        lines, digest = source_snapshot(str(path), stat.st_mtime_ns, stat.st_size)
        start, end = item["start_line"], item["end_line"]
        if not 1 <= start <= end <= len(lines):
            raise ValueError(f"证据行号超界：{item}")
        quote = "\n".join(
            line for line in lines[start - 1 : end] if not line.lstrip().startswith("#")
        )
        if not quote.strip():
            raise ValueError(f"证据仅有注释：{item}")
        checked.append(
            {
                **item,
                "quote": quote,
                "source_sha256": digest,
            }
        )
    return checked


def normalized_records(bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    world = next(b for b in bundles if "maps" in b["inventory"])
    for map_ in world["inventory"]["maps"]:
        if {e["id"] for e in map_["events"]} & EXCLUDED_EVENT_IDS:
            raise ValueError("地图事件清单包含排除事件")
    localize = localizer(name_aliases(world))
    records = []
    for bundle in bundles:
        for original in bundle["records"]:
            record = json.loads(json.dumps(original))
            if record["category"] not in CATEGORIES:
                raise ValueError("未知结构知识类别")
            if record["category"] in {
                "enemy_locations",
                "map_contents",
                "encounter_rules",
            }:
                for field in ("title", "text"):
                    record[field] = localize(record[field])
                for qa in record["qa"]:
                    qa["question"], qa["answer"] = (
                        localize(qa["question"]),
                        localize(qa["answer"]),
                    )
                for exam in record["exam"]:
                    exam["question"] = localize(exam["question"])
                    exam["choices"] = {
                        k: localize(v) for k, v in exam["choices"].items()
                    }
            prose = [
                record["title"],
                record["text"],
                *[s for q in record["qa"] for s in (q["question"], q["answer"])],
                *[
                    s
                    for q in record["exam"]
                    for s in (q["question"], *q["choices"].values())
                ],
            ]
            if any(re.search(r"\b[A-Z][A-Z0-9_]{3,}\b", text) for text in prose):
                raise ValueError(f"正文出现内部标识：{record['id']}")
            metadata = record["metadata"]
            if metadata["game_version"] != GAME_VERSION or not metadata["sources"]:
                raise ValueError("缺少版本或生产证据")
            metadata["sources"] = checked_sources(metadata["sources"])
            metadata.update(preview_only=True, training_eligible=False)
            for i, exam in enumerate(record["exam"]):
                if (
                    set(exam["choices"]) != set("ABCD")
                    or len(set(exam["choices"].values())) != 4
                ):
                    raise ValueError(f"四选一选项不唯一：{record['id']}")
                correct = exam["choices"][exam["answer"]]
                values = list(exam["choices"].values())
                random.Random(f"structure:{record['id']}:{i}").shuffle(values)
                exam["choices"] = dict(zip("ABCD", values, strict=True))
                exam["answer"] = "ABCD"[values.index(correct)]
            records.append(record)
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("结构记录ID重复")
    expected = {
        "character_basics": 5,
        "terms": 15,
        "enemy_locations": 10,
        "map_contents": 4,
        "encounter_rules": 2,
    }
    if Counter(r["category"] for r in records) != expected:
        raise ValueError("样例规模与约定不符")
    return records


def export_records(
    records: list[dict[str, Any]], output: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    documents, questions, exams = [], [], []
    for record in records:
        metadata = {
            **record["metadata"],
            "record_id": record["id"],
            "category": record["category"],
        }
        if record["category"] == "enemy_locations":
            metadata["entity_id"] = record["id"].split("/", 1)[1].upper()
            metadata["question_type"] = "introduction_location"
        documents.append(
            {
                "id": "structure/" + record["id"],
                "sample_type": "entity_document",
                "loss_mode": "full_text",
                "text": record["title"] + "\n\n" + record["text"],
                "metadata": metadata,
            }
        )
        for i, qa in enumerate(record["qa"]):
            questions.append(
                {
                    "id": f"structure/{record['id']}/qa/{i}",
                    "sample_type": "qa",
                    "loss_mode": "completion_only",
                    "prompt": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": qa["question"]},
                    ],
                    "completion": [{"role": "assistant", "content": qa["answer"]}],
                    "metadata": metadata,
                }
            )
        for i, exam in enumerate(record["exam"]):
            exams.append(
                {
                    "id": f"structure/{record['id']}/exam/{i}",
                    "category": record["category"],
                    "question_type": "game_structure",
                    "character": record["id"].split("/", 1)[1]
                    if record["category"] == "character_basics"
                    else "shared",
                    **exam,
                    "system_prompt": SYSTEM
                    + '只输出完整JSON：{"答案":...}；选择题答选项字母。',
                    "metadata": metadata,
                }
            )
    jsonl(output / "documents.jsonl", documents)
    jsonl(output / "qa.jsonl", questions)
    jsonl(output / "exam.jsonl", exams)
    return documents, questions, exams


def enemy_overlays(records: list[dict[str, Any]], output: Path) -> list[dict[str, Any]]:
    original = {
        r["metadata"]["entity_id"]: r
        for line in (OUTPUT.parent / "entity_documents.jsonl").read_text().splitlines()
        if (r := json.loads(line))["metadata"]["category"] == "monsters"
    }
    result = []
    for record in records:
        if record["category"] != "enemy_locations":
            continue
        entity = record["id"].split("/", 1)[1].upper()
        base = original.get(entity)
        text = (
            base["text"] + "\n\n## 出现位置\n" if base else record["title"] + "\n\n"
        ) + record["text"]
        result.append(
            {
                "id": f"entity/monsters/{entity}/with_locations",
                "sample_type": "entity_document",
                "loss_mode": "full_text",
                "text": text,
                "metadata": {
                    **(base["metadata"] if base else {}),
                    "entity_id": entity,
                    "category": "monsters",
                    "game_version": GAME_VERSION,
                    "location": record["metadata"],
                    "base_document_preserved": base is not None,
                    "scope": "原5实体复制追加位置；新增5实体本次仅位置介绍",
                    "preview_only": True,
                    "training_eligible": False,
                },
            }
        )
    jsonl(output / "enemy_documents_with_locations.jsonl", result)
    return result


def markdown_record(record: dict[str, Any]) -> str:
    text = f"\n### {record['title']}\n\n{record['text']}\n\n**训练问答**\n"
    for q in record["qa"]:
        text += f"\n问：{q['question']}\n\n答：{q['answer']}\n"
    text += "\n**闭卷选择题**\n"
    for q in record["exam"]:
        text += (
            "\n"
            + q["question"]
            + "\n\n"
            + "\n".join(f"- {k}. {v}" for k, v in q["choices"].items())
            + f'\n\n标准答案：`{{"答案": "{q["answer"]}"}}`\n'
        )
    return text


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "---|" * len(headers),
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def character_table(bundle: dict[str, Any], localize: Any) -> str:
    titles = {
        r["id"].split("/", 1)[1]: r["title"].split("的", 1)[0]
        for r in bundle["records"]
    }
    rows = []
    for character, values in bundle["inventory"].items():
        base, reduced = values[0], values[2]
        deck = "、".join(f"{localize(card)}×{n}" for card, n in base["deck"].items())
        relics = "、".join(localize(r.rsplit(".", 1)[-1]) for r in base["relics"])
        rows.append(
            [
                titles[character.lower()],
                f"{base['hp']}/{base['max_hp']}",
                f"{reduced['hp']}/{reduced['max_hp']}",
                base["gold"],
                relics,
                deck,
            ]
        )
    return (
        "\n### 五角色初始值\n\n生命按当前／最大列出。进阶2起当前生命为最大生命的80%后向下取整；进阶4起药水槽从3减到2；进阶5起各牌组额外加入1张进阶之灾。\n\n"
        + markdown_table(
            [
                "角色",
                "进阶0—1生命",
                "进阶2—10生命",
                "金币",
                "初始遗物",
                "进阶0—4完整初始牌组",
            ],
            rows,
        )
        + "\n"
    )


def replace_section(path: Path, heading: str, body: str) -> None:
    """更新一个报告节，保留此前批准内容及后面的其它报告节。"""
    original = path.read_text()
    before, found, tail = original.partition(heading)
    end = "\n<!-- END " + heading.strip().removeprefix("## ") + " -->\n"
    rest = ""
    if found:
        _, closed, rest = tail.partition(end)
        if not closed:
            following = tail.find("\n## ")
            rest = tail[following:] if following >= 0 else ""
    path.write_text(before + heading + body + end + rest)


def generate(output: Path = OUTPUT, preview: Path = PREVIEW) -> dict[str, Any]:
    if output.resolve() != OUTPUT or preview.resolve() != PREVIEW:
        raise ValueError("本轮仅写固定样例目录及指定预览文档")
    bundles = [
        load(output / f"{name}.json") for name in ("characters", "terms", "world")
    ]
    records = normalized_records(bundles)
    documents, questions, exams = export_records(records, output)
    overlays = enemy_overlays(records, output)
    count = token_counter(ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json")
    term_upper = bundles[1]["inventory"]["card_keywords"][
        "deduplicated_topic_upper_bound"
    ]
    targets = {
        "character_basics": 5,
        "terms": term_upper,
        "enemy_locations": len(
            bundles[2]["inventory"]["combat_origin_graph"]["enemy_maps"]
        ),
        "map_contents": 4,
        "encounter_rules": 2,
    }
    stats = {}
    for category, title in CATEGORIES.items():
        docs = [d for d in documents if d["metadata"]["category"] == category]
        qa = [q for q in questions if q["metadata"]["category"] == category]
        mc = [q for q in exams if q["category"] == category]
        tokens = sum(count(d["text"]) for d in docs) + sum(
            count("\n".join(m["content"] for m in q["prompt"] + q["completion"]))
            for q in qa
        )
        stats[category] = {
            "title": title,
            "sample_documents": len(docs),
            "sample_qa": len(qa),
            "sample_exam": len(mc),
            "target_documents": targets[category],
            "estimated_full_qa": round(len(qa) / len(docs) * targets[category]),
            "sample_text_tokens": tokens,
            "estimated_full_text_tokens": round(tokens / len(docs) * targets[category]),
        }
    save(output / "records.json", records)
    report = {
        "game_version": GAME_VERSION,
        "stage": "preview",
        "counts": stats,
        "documents": len(documents),
        "qa": len(questions),
        "exam": len(exams),
        "enemy_overlays": len(overlays),
        "estimate_scope": "正文与QA的Qwen3-4B tokenizer长度，不是模型调用usage；术语按生产目录上限估算，位置按正常四图/允许事件与召唤闭包的引擎类型估算，未展开其余位置语料。",
        "verification": {
            k: b["verification"]
            for k, b in zip(("characters", "terms", "world"), bundles, strict=True)
        },
    }
    save(output / "report.json", report)
    manifest = {
        "first_batch_additions": list(CATEGORIES),
        "game_version": GAME_VERSION,
        "documents": "documents.jsonl",
        "qa": "qa.jsonl",
        "exam": "exam.jsonl",
        "enemy_entity_overlay": "enemy_documents_with_locations.jsonl",
        "shared_by_ablation_groups": True,
        "enemy_document_policy": "正式生成时把位置段并入对应实体，standalone与overlay不同时重复入训；本轮仅验收。",
        "counts": stats,
        "merge_policy": "正式第一批三组消融共用新增知识QA；本次验收样例只供审阅，用户确认后按相同schema生成正式材料，不把当前preview文件入训。",
        "preview_only": True,
        "training_eligible": False,
    }
    save(output / "manifest.json", manifest)
    world = bundles[2]["inventory"]
    localize = localizer(name_aliases(bundles[2]))
    text = "\n本节包含5角色、15术语、10敌人位置、4地图候选清单和完整遭遇规则；只交样例，不生成其余敌人位置或全部术语题。角色初始值均在涅奥选择前读取。地图专属敌人已比较允许事件战斗、生产召唤和死亡生成，保留不同引擎类型；无可靠中文的名称保留引擎英文。每类展示2个完整例子，地图额外展示1篇以覆盖三幕。\n"
    text += "\n### 新增五类规模与全量估算\n\n" + markdown_table(
        [
            "类别",
            "样例篇数",
            "样例QA",
            "样例选择题",
            "全量篇数目标",
            "全量QA估计",
            "全量正文＋QA token估计",
        ],
        [
            [
                v["title"],
                v["sample_documents"],
                v["sample_qa"],
                v["sample_exam"],
                f"≤{v['target_documents']}（目录上限）"
                if k == "terms"
                else v["target_documents"],
                v["estimated_full_qa"],
                v["estimated_full_text_tokens"],
            ]
            for k, v in stats.items()
        ],
    )
    text += "\n\n以上token为离线文本长度，不是模型调用账单；未据此启动全量。术语上限包含未逐项确认可用性的内部目录项，正式扩充前须再筛选；第二批265项状态不在本次生成范围。\n"
    text += (
        character_table(bundles[0], localize)
        + "\n### 本批术语清单与取舍\n\n"
        + "、".join(bundles[1]["inventory"]["terms"])
        + "。\n\n优先收录高频攻击／格挡修正、灾厄／中毒、五类球、核心牌堆关键词及卡牌修饰定义。其它能力状态留第二批；集中在球词条内解释，不另冒充一个主词。附魔和侵蚀只讲定义与已核对的具名例，不编未执行的数值。\n"
    )
    text += "\n### 全部地图与候选池数量\n\n地图沿用模拟器英文名。事件数量已排除9项并应用幕限制；其它生命、金币、药水与牌组条件在抽取时继续判断。遭遇数按遭遇定义计数，不按敌人种类或编组变体计数。先古和事件内战斗单列。\n\n"
    text += markdown_table(
        [
            "幕",
            "地图",
            "弱小普通",
            "强大普通",
            "精英",
            "首领",
            "随机事件",
            "事件战斗",
            "任务事件",
            "专属敌人类型",
            "先古候选",
        ],
        [
            [
                m["act"],
                m["name"],
                *[
                    m["counts"][k]
                    for k in (
                        "weak",
                        "strong",
                        "elite",
                        "boss",
                        "events",
                        "event_battles",
                    )
                ],
                len(m.get("special_events", [])),
                len(m["exclusive_enemies"]),
                localize("、".join(m["ancient_pool"])),
            ]
            for m in world["maps"]
        ],
    )
    text += "\n\n### 跨幕共享事件\n\n共享按至少两个幕的允许集合判断，表内给全地图位置；同一事件在不同地图仍可能有其它出场条件。\n\n"
    map_labels = {m["id"]: f"第{m['act']}幕 {m['name']}" for m in world["maps"]}
    shared_rows = []
    for value in world["shared_events"].values():
        places = value["eligible_maps"]
        if (
            len(
                {world_m["act"] for world_m in world["maps"] if world_m["id"] in places}
            )
            > 1
        ):
            shared_rows.append(
                [localize(value["name"]), "、".join(map_labels[k] for k in places)]
            )
    text += markdown_table(["事件", "可出现地图"], shared_rows)
    text += (
        "\n\n### 用户口述核对\n\n"
        + "\n".join(
            "- " + localize(d["user_statement"]) + "：" + localize(d["simulator_rule"])
            for d in bundles[2]["differences"]
        )
        + "\n"
    )
    show = {
        "character_basics": ["character/ironclad", "character/necrobinder"],
        "terms": ["term/vulnerable", "term/orbs"],
        "enemy_locations": ["enemy/nibbit", "enemy/aeonglass"],
        "map_contents": ["map/overgrowth", "map/hive", "map/glory"],
        "encounter_rules": [
            "encounter/normal_distribution",
            "encounter/draw_and_repetition",
        ],
    }
    by_id = {r["id"]: r for r in records}
    for category, identities in show.items():
        text += f"\n### {CATEGORIES[category]}：完整样例\n"
        text += "".join(markdown_record(by_id[k]) for k in identities)
    text += "\n### 样例产物与验收\n\n全部样例与来源、执行记录在 `data/knowledge/v0/preview/structure/`。`enemy_documents_with_locations.jsonl`复制原5个实体文档追加位置，并给新增5个输出位置介绍；旧文档和已审预览不覆写。`manifest.json`登记并入第一批的5类及三组消融共用策略；所有本轮文件标记为验收样例、禁止入训。\n\n```bash\nuv run python -m datagen.knowledge.structure\nuv run pytest -q tests/test_knowledge_structure*.py\nuv run python -m eval.knowledge_exam --mock --input data/knowledge/v0/preview/structure/exam.jsonl --output data/knowledge/v0/preview/structure/mock_results.jsonl --concurrency 4\n```\n"
    text += "\n\n### 核对范围与统计口径\n\n角色为5角色×11进阶×3种子，共165次涅奥奖励前初始构造；测试另用留出的3个种子复核。地图使用种子0—7、13，进阶0与10，共18次建局，在四图实际进入普通、精英、首领及事件战斗；使用公开debug定位和跳过结算检查队列边界，这些不作为自然通关轨迹。额外15组正常版本化工厂＋合法动作短轨迹核对全部11条跨类型召唤边，完整图谱含18条边，未定来源为空。\n\n位置索引共有107个正常四图／允许事件及召唤闭包的引擎敌人类型；与旧数据库115条实体目录的计数单位和纳入范围不同。专属列表按类型计，茂密植被中的扭动虫与常规扭动虫分列；地图数量按遭遇定义、事件数量按允许幕后的潜在池，不把已注册但未入池的遭遇算入Hive。原20实体的多样化短训工程集另存，当前结构验收样例不混入。\n"
    prefix = preview.read_text().split(HEADING, 1)[0]
    save(
        output / "delivery.json",
        {
            "preserved_prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
            "preserved_prefix_bytes": len(prefix.encode()),
            "preview_only": True,
        },
    )
    replace_section(preview, HEADING, text)
    save(OUTPUT.parent.parent / "first_batch_scope.json", manifest)
    (output / "sample_reader.md").write_text(
        "# 本次游戏结构知识样例全篇\n" + "".join(markdown_record(r) for r in records)
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild", action="store_true", help="重新执行三个样例构建器；不触发全量"
    )
    args = parser.parse_args()
    if args.rebuild:
        from datagen.knowledge import (
            structure_characters,
            structure_terms,
            structure_world,
        )

        for name, module in (
            ("characters", structure_characters),
            ("terms", structure_terms),
            ("world", structure_world),
        ):
            save(OUTPUT / f"{name}.json", module.build())
    report = generate()
    print(
        json.dumps(
            {k: report[k] for k in ("stage", "documents", "qa", "exam", "counts")},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
