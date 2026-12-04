"""全量能力的逐事实源码教材；资料缺失即中止，不以数据库描述补答案。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from datagen.knowledge import source

from . import power_sources
from .source_layout import clean_code

Record = dict[str, Any]
HERE = Path(__file__).parent
CATALOG_FILES = tuple(HERE / f"power_catalog_{group}.json" for group in "abc")
PINS_FILE = HERE / "power_catalog_pins.json"


def full_path(path: str) -> str:
    if path.startswith("core/"):
        return source.CORE + path.removeprefix("core/")
    if path.startswith("content/"):
        return source.CONTENT + path.removeprefix("content/")
    if path.startswith((source.CORE, source.CONTENT)) and ".." not in Path(path).parts:
        return path
    raise ValueError(f"能力事实必须定位core/content生产源码：{path}")


def fragment(path: str, first: int, last: int) -> Record:
    """保留原换行和缩进，移除注释/测试并固定目标版本。"""
    path = full_path(path)
    production, digest = power_sources.production_file(path)
    lines = production.splitlines()
    if not 1 <= first <= last <= len(lines):
        raise ValueError(f"能力事实源码行号越界：{path}:{first}—{last}")
    code = "\n".join(lines[first - 1 : last])
    code, _ = source.specialize_v0111(code)
    code = power_sources._fixed_version(code).strip("\n")
    if not code.strip():
        raise ValueError(f"能力事实指向空白/注释/测试：{path}:{first}—{last}")
    return {
        "kind": "source",
        "path": path,
        "start_line": first,
        "end_line": last,
        "code": code,
        "version_status": power_sources.VERSION,
        "file_sha256": digest,
        "layout": "production_indentation_and_line_breaks",
    }


def load_catalog(sample_ids: tuple[str, ...]) -> dict[str, Record]:
    missing = [str(p) for p in CATALOG_FILES if not p.is_file()]
    if missing:
        raise FileNotFoundError("全量能力源码教材尚未到齐：" + "、".join(missing))
    result: dict[str, Record] = {}
    for path in CATALOG_FILES:
        rows = json.loads(path.read_text())
        if not isinstance(rows, dict):
            raise TypeError(f"能力源码教材顶层须为ID字典：{path}")
        for ident, record in rows.items():
            if ident in result:
                raise ValueError(f"能力源码教材身份重复：{ident}")
            facts = record.get("facts", [])
            if not record.get("name") or not facts:
                raise ValueError(f"能力源码教材缺少中文名称/事实：{ident}")
            if not re.search(r"[\u4e00-\u9fff]", record["name"]):
                raise ValueError(f"能力名称尚未中文化：{ident}")
            for fact in facts:
                if not fact.get("text", "").strip() or not fact.get("sources"):
                    raise ValueError(f"能力事实缺少正文或源码定位：{ident}")
                for location in fact["sources"]:
                    fragment(
                        location["path"], location["start_line"], location["end_line"]
                    )
            result[ident] = record
    expected = set(power_sources.database()) - set(sample_ids) - {"GRAVITY"}
    if set(result) != expected:
        raise ValueError(
            f"全量能力源码教材清单不符；缺少{sorted(expected - set(result))}；多出{sorted(set(result) - expected)}"
        )
    if not PINS_FILE.is_file():
        raise FileNotFoundError(f"能力事实源码审阅摘要尚未登记：{PINS_FILE}")
    pins = json.loads(PINS_FILE.read_text())
    paths = {
        full_path(s["path"])
        for r in result.values()
        for f in r["facts"]
        for s in f["sources"]
    }
    if set(pins) != paths:
        raise ValueError("能力事实源码审阅摘要未完整覆盖当前引用")
    for path, expected_hash in pins.items():
        if (
            hashlib.sha256((source.ROOT / path).read_bytes()).hexdigest()
            != expected_hash
        ):
            raise ValueError(f"能力教材审阅后的生产源码已改变：{path}")
    return result


def read_verified_record(ident: str) -> Record | None:
    """单实体只读入口；未到位/未知返回None，不等待全量文件，也不启动游戏。"""
    for path in CATALOG_FILES:
        if not path.is_file():
            continue
        rows = json.loads(path.read_text())
        record = rows.get(ident)
        if record is None:
            continue
        if not record.get("facts"):
            raise ValueError(f"能力源码教材缺少已核对事实：{ident}")
        pins = json.loads(PINS_FILE.read_text()) if PINS_FILE.is_file() else None
        for fact in record["facts"]:
            if not fact.get("text") or not fact.get("sources"):
                raise ValueError(f"能力事实尚缺正文/证据：{ident}")
            for location in fact["sources"]:
                row = fragment(
                    location["path"], location["start_line"], location["end_line"]
                )
                if (
                    pins is not None
                    and pins.get(row["path"])
                    != hashlib.sha256(
                        (source.ROOT / row["path"]).read_bytes()
                    ).hexdigest()
                ):
                    raise ValueError(f"能力事实源码摘要不符：{ident}/{row['path']}")
        return record
    return None


def document(name: str, facts: list[str], sources: list[Record]) -> str:
    result = f"# {name}\n" + "\n".join(facts)
    for row in sources:
        result += (
            f"\n\n{Path(row['path']).name}\n```rust\n{clean_code(row['code'])}\n```"
        )
    return result


def sources_and_facts(record: Record) -> tuple[list[Record], list[list[int]]]:
    rows: list[Record] = []
    indices: list[list[int]] = []
    seen: dict[tuple[str, int, int], int] = {}
    for fact in record["facts"]:
        references = []
        for location in fact["sources"]:
            key = (
                full_path(location["path"]),
                location["start_line"],
                location["end_line"],
            )
            if key not in seen:
                seen[key] = len(rows)
                rows.append(fragment(*key))
            references.append(seen[key])
        indices.append(references)
    return rows, indices
