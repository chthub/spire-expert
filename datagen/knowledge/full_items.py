"""首批全量实体：595 卡牌、298 遗物、64 药水（无模型、无游戏运行）。

数值优先读取独立 Rust probe / Python 绑定快照；numeric_audit 负责解释
逐变量的语义证据。execution、compiled_definition、static_derived 分层，
unavailable 与图标字段仅进 metadata。数据库只用于身份、分类、双语模板。

load_records(ids={"SQUEEZE"}) 可缩小名单；inventory() 给出守恒计数及逐项缺口。
没有文件导出副作用。descriptions 两种语言均为 {base, upgraded?}。
"""

from __future__ import annotations

from release_config import path as release_path

import hashlib
import itertools
import json
import re
import subprocess
from collections import Counter
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from datagen.knowledge.source import production_rust
from sim.textfmt import render_smart, strip_markup

ROOT = Path(__file__).resolve().parents[2]
VERSION = "v0.111.0"
DB = Path("gamedb") / VERSION
CRATES = release_path('FULL_ITEMS_THIRD_PARTY_SPIRE_MENTOR_STS2_RS_CRATES', 'third_party/spire-mentor/sts2-rs/crates')
CONTENT = CRATES / "sts2-content/src"
CATEGORIES = ("cards", "relics", "potions")
EXPECTED_COUNTS = {"cards": 595, "relics": 298, "potions": 64}
Record = dict[str, Any]

# 这里只排除探针注册表的旧存档占位符；绝不排除有名称的正常实体。
EXCLUSIONS = (
    {
        "category": "relics",
        "id": "DEPRECATED_RELIC",
        "reason": "旧存档兼容占位符；不在 v0.111.0 的298项命名遗物清单中。",
        "source_path": str(CONTENT / "relics/common.rs"),
        "source_needle": 'relic_factory!(pub deprecated_relic, DeprecatedRelic, "DEPRECATED_RELIC", Common, RelicEffect::Noop);',
    },
)

# 标签不改变原字段语义；抽牌仅在 method 明确为 drawn 时提供 extra_draw 别名。
LABELS = {
    "base_cost": "牌面能量费用（-1为X，-2为不可主动打出）",
    "base_damage": "POD伤害基础值（不等同实际伤害）",
    "base_block": "POD格挡基础值（不等同实际格挡）",
    "calculation_base": "静态计算基础值（不等同动态手牌预览）",
    "probe_executed_damage": "直接分派probe夹具中敌人生命减少量（不代表通常合法出牌伤害）",
    "calculated_block": "静态格挡基础值（CalculationBase）",
    "extra_damage": "计数变化对应的伤害增减量",
    "extra_draw": "本次分派实际抽牌数",
    "damage": "已核验伤害变量",
    "block": "已核验格挡变量",
    "strength": "已核验力量变量",
    "dexterity": "已核验敏捷变量",
    "heal": "已核验回复生命变量",
    "flags": "卡牌关键词",
    "card_type": "卡牌类型",
    "target_type": "目标类型",
    "x_cost": "是否为可打出的X费牌",
    "is_x_cost": "是否为可打出的X费牌",
    "unplayable": "是否具有不可主动打出分类（不判断当步合法动作）",
    "identity": "双语名称元数据",
    "native_registered": "原生注册表中存在此实体",
    "star_cost": "星星费用",
    "hit_count": "夹具中敌人受到伤害的事件数",
}
PRESENTATION_FIELDS = {"energyPrefix", "singleStarIcon"}
PROBE_SCOPE = (
    "独立Rust probe固定夹具、直接调用分派；不代表正常对局或合法出牌验证。"
    "逐变量的计数、目标与条件见method及原始观测；未完成的选择不当作已执行效果。"
)


def _read(path: Path) -> Any:
    return json.loads((ROOT / path).read_text())


def _git(*args: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(ROOT / "third_party/spire-mentor"), *args]
    )


def _registered_patches_only(patches: list[bytes]) -> bool:
    """上游工作区相对 HEAD 的改动，是否恰好等于把 sim/patches/series 里的补丁依次打到 HEAD 上。"""
    import tempfile

    diff = _git("diff", "--no-ext-diff", "--binary", "HEAD")
    try:
        text = diff.decode()
    except UnicodeDecodeError:
        return False
    now = {line.removeprefix("+++ b/") for line in text.splitlines() if line.startswith("+++ b/")}
    want = {line.removeprefix("+++ b/") for p in patches for line in p.decode().splitlines() if line.startswith("+++ b/")}
    # 补丁新建的文件（--- /dev/null）在上游仓库里未跟踪，不出现在 git diff 里
    created: set[str] = set()
    for p in patches:
        lines = p.decode().splitlines()
        for a, b in itertools.pairwise(lines):
            if a == "--- /dev/null" and b.startswith("+++ b/"):
                created.add(b.removeprefix("+++ b/"))
    upstream = ROOT / "third_party/spire-mentor"
    if not now or now != want - created or not all((upstream / rel).exists() for rel in created):
        return False
    with tempfile.TemporaryDirectory() as tmp:
        for rel in want - created:
            dst = Path(tmp) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(_git("show", f"HEAD:{rel}"))
        for p in patches:
            res = subprocess.run(["git", "apply", "-"], cwd=tmp, input=p, capture_output=True, check=False)
            if res.returncode != 0:
                return False
        return all((Path(tmp) / rel).read_bytes() == (upstream / rel).read_bytes() for rel in want)


def _source_fingerprint(expected: str) -> Record:
    """完整复核审计的源码集合；仅允许逐字匹配的登记事件池补丁。"""
    probe = ROOT / "gamedb/engine_probe"
    paths = list((ROOT / CRATES).glob("sts2-*/src/**/*.rs"))
    paths += list((probe / "src").glob("*.rs")) + [
        probe / "Cargo.toml",
        probe / "Cargo.lock",
    ]
    current = hashlib.sha256()
    for path in sorted(paths):
        current.update(str(path.relative_to(ROOT)).encode())
        current.update(path.read_bytes())
    result: Record = {
        "observed_source_sha256": expected,
        "current_source_sha256": current.hexdigest(),
        "source_files": len(paths),
    }
    if current.hexdigest() == expected:
        result["status"] = "exact"
        return result
    series = [
        line.strip()
        for line in (ROOT / "sim/patches/series").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    patch_paths = [Path("sim/patches") / name for name in series]
    patches = [(ROOT / p).read_bytes() for p in patch_paths]
    if not _registered_patches_only(patches):
        raise ValueError("原生观测源码指纹失配，且上游改动不等于登记的事件池补丁")
    patch_path = patch_paths[0]
    patch = b"".join(patches)
    changed = {
        line.removeprefix("+++ b/")
        for p in patches
        for line in p.decode().splitlines()
        if line.startswith("+++ b/")
    }
    base = hashlib.sha256()
    upstream = ROOT / "third_party/spire-mentor"
    for path in sorted(paths):
        base.update(str(path.relative_to(ROOT)).encode())
        relative = (
            str(path.relative_to(upstream)) if path.is_relative_to(upstream) else ""
        )
        base.update(
            _git("show", f"HEAD:{relative}")
            if relative in changed
            else path.read_bytes()
        )
    if base.hexdigest() != expected:
        raise ValueError("登记补丁还原后仍与原生观测源码指纹不符，必须重新审计")
    result.update(
        status="registered_event_patch",
        patch_path=str(patch_path),
        patch_series=[str(p) for p in patch_paths],
        patch_sha256=hashlib.sha256(patch).hexdigest(),
        patched_files=sorted(changed),
        detail="当前生产源码仅增加 sim/patches/series 登记的补丁；补丁前完整源码与数值观测指纹相同。",
    )
    return result


def _bundle() -> Record:
    native = _read(DB / "engine_observations.json")
    binding = _read(DB / "binding_observations.json")
    audit = _read(DB / "numeric_audit.json")
    if any(doc["version"] != VERSION for doc in (native, binding, audit)):
        raise ValueError("实体观测版本必须全部为v0.111.0")
    if audit["source_sha256"] != native["source_sha256"]:
        raise ValueError("数值审计与原生观测的源码指纹不同")
    provenance = _source_fingerprint(native["source_sha256"])
    rows = {category: _read(DB / f"{category}.json") for category in CATEGORIES}
    for category in CATEGORIES:
        ids = [r["id"] for r in rows[category]]
        observed = [r["id"] for r in native[category]]
        if len(ids) != EXPECTED_COUNTS[category] or len(set(ids)) != len(ids):
            raise ValueError(f"实体枚举不守恒：{category}")
        if len(set(observed)) != len(observed) or set(ids) - set(observed):
            raise ValueError(f"原生观测缺项或重复：{category}")
        extras = set(observed) - set(ids)
        if extras != {e["id"] for e in EXCLUSIONS if e["category"] == category}:
            raise ValueError(f"未登记的原生注册表额外实体：{category}/{extras}")
    for excluded in EXCLUSIONS:
        code = production_rust((ROOT / excluded["source_path"]).read_text())
        if excluded["source_needle"] not in code:
            raise ValueError("旧存档占位符的生产定义已改变")
    variants = audit["cards"]["variants"]
    expected = {(r["id"], up) for r in rows["cards"] for up in (False, True)}
    if (
        len(variants) != len(expected)
        or {(r["id"], r["upgraded"]) for r in variants} != expected
    ):
        raise ValueError("卡牌审计必须完整包含1190个变体")
    for category in ("relics", "potions"):
        if Counter(r["id"] for r in audit[category]) != Counter(
            r["id"] for r in rows[category]
        ):
            raise ValueError(f"逐字段审计枚举不守恒：{category}")
    if Counter(r["id"] for r in binding["cards"]) != Counter(
        r["id"] for r in rows["cards"]
    ):
        raise ValueError("Python绑定卡牌枚举不守恒")
    from datagen.knowledge.full_card_definitions import overrides as card_overrides
    from datagen.knowledge.full_item_overrides import overrides

    return {
        "native": native,
        "binding": binding,
        "audit": audit,
        "rows": rows,
        "provenance": provenance,
        "overrides": overrides(),
        "card_overrides": card_overrides(),
    }


def _source(
    kind: str, category: str, id_: str, field: str, method: str, **extra: Any
) -> Record:
    return {
        "kind": kind,
        "path": str(
            DB
            / (
                "engine_observations.json"
                if kind == "engine_registry"
                else "numeric_audit.json"
                if kind != "database_metadata"
                else f"{category}.json"
            )
        ),
        "observation_path": str(DB / "engine_observations.json"),
        "entity_id": id_,
        "field": field,
        "detail": method,
        "method": method,
        "game_version": VERSION,
        **extra,
    }


def _fact(
    key: str, value: Any, source: Record, variant: str | None = None, **extra: Any
) -> Record:
    fact = dict(
        key=key,
        label=LABELS.get(key, f"已核验变量 {source['field']}"),
        value=value,
        source=source,
        **extra,
    )
    if variant is not None:
        fact["variant"] = variant
    return fact


def _snake(field: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", field).lower().replace(".", "_")


def _arms(code: str) -> dict[str, str]:
    """只读取受指纹保护的生成表match臂，支持同一臂的多个CardId。"""
    matches = list(
        re.finditer(r"(?m)^\s*(CardId::\w+(?:\s*\|\s*CardId::\w+)*)\s*=>", code)
    )
    return {
        name.upper(): code[
            m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(code)
        ]
        for i, m in enumerate(matches)
        for name in re.findall(r"CardId::(\w+)", m[1])
    }


def _keyword_upgrades() -> dict[str, Record]:
    """关键词是分类；升级覆盖从当前v111生产表读取，不从DB升级数值推断。"""
    generated = CONTENT / "cards/card_upgrades_generated.rs"
    versioned = CONTENT / "cards/v0111.rs"
    code = production_rust((ROOT / generated).read_text())
    arms = _arms(code)
    version_code = production_rust((ROOT / versioned).read_text())
    v111 = version_code.split("fn v0111_upgrade_delta(", 1)[1].split("\n}", 1)[0]
    overrides = _arms(v111)
    result = {}
    for engine_id, arm in arms.items():
        path = generated
        if engine_id in overrides:
            arm, path = overrides[engine_id], versioned
        delegate = re.search(r"crate::cards::(\w+)::(\w+)::upgrade\(\)", arm)
        if delegate:
            path = CONTENT / f"cards/{delegate[1]}/{delegate[2]}.rs"
            arm = production_rust((ROOT / path).read_text()).split("fn upgrade(", 1)[1]
        match = re.search(r"keywords:\s*Some\(([^;]*?)\),?\s*\n", arm)
        if path == versioned:
            match = re.search(r"=>\s*keywords\((.*?)\)", "=>" + arm)
        if match:
            flags = re.findall(r"CardKeywords::(\w+)", match[1])
            result[engine_id] = {
                "flags": [f.title() for f in flags if f != "NONE"],
                "path": str(path),
                "expression": match[0].strip(),
            }
    return result


def _masked_template(template: str, context: Record, omitted: set[str]) -> str:
    """未知表达式整块屏蔽，避免render_smart对未知条件擅选假分支。"""
    out, i = [], 0
    while i < len(template):
        if template[i] != "{":
            out.append(template[i])
            i += 1
            continue
        end, depth = i, 1
        while depth and end + 1 < len(template):
            end += 1
            depth += (template[end] == "{") - (template[end] == "}")
        if depth:
            raise ValueError("双语模板花括号未闭合")
        inner = template[i + 1 : end]
        field = inner.split(":", 1)[0].strip()
        if field and field not in context:
            omitted.add(field)
            out.append("⟪UNKNOWN⟫")
        else:
            out.append("{" + _masked_template(inner, context, omitted) + "}")
        i = end + 1
    return "".join(out)


def _descriptions(record: Record, row: Record, contexts: Mapping[str, Record]) -> None:
    record["descriptions"] = {lang: {} for lang in ("zhs", "eng")}
    omissions = []
    for variant, variables in contexts.items():
        for lang in ("zhs", "eng"):
            context = {
                **variables,
                "IfUpgraded": variant == "upgraded",
                "InCombat": False,
                "energyPrefix": "",
                "singleStarIcon": "",
            }
            omitted: set[str] = set()
            template = _masked_template(row["template"][lang], context, omitted)
            missing: list[str] = []
            text = strip_markup(render_smart(template, context, missing), lang)
            if missing or "{" in text or "}" in text:
                raise ValueError(f"描述渲染残留变量：{record['id']}/{lang}/{missing}")
            # 数值未取得时省略整个句子；不把候选值、占位符或未知条件放进训练正文。
            parts = re.split(r"(?<=[。！？.!])\s*|\n+", text)
            kept = [p for p in parts if p.strip() and "⟪UNKNOWN⟫" not in p]
            if not kept:
                kept = [
                    f"{record['name_zh']}是{ {'cards': '一张卡牌', 'relics': '一件遗物', 'potions': '一种药水'}[record['category']] }。"
                    if lang == "zhs"
                    else f"{record['name_en']} is a { {'cards': 'card', 'relics': 'relic', 'potions': 'potion'}[record['category']] }。".replace(
                        "。", "."
                    )
                ]
            record["descriptions"][lang][variant] = "\n".join(p.strip() for p in kept)
            if omitted:
                omissions.append(
                    {
                        "lang": lang,
                        "variant": variant,
                        "fields": sorted(omitted),
                        "policy": "省略含未取得变量的整句；原模板仅保存在metadata。",
                    }
                )
    record["metadata"]["description_omissions"] = omissions
    record["metadata"]["templates"] = row["template"]


def _checks(record: Record, checks: list[Record], variant: str | None = None) -> Record:
    context: Record = {}
    for original_check in checks:
        check: Record = original_check
        field, value = check["field"], check["engine"]
        if check["status"] == "conflict":
            raise ValueError(f"数值审计冲突：{record['id']}/{field}")
        if (
            check["status"] == "unavailable"
            or value is None
            or field in PRESENTATION_FIELDS
        ):
            entry = {
                "field": field,
                "reason": check["method"],
                "candidate": check.get("database"),
                "evidence_kind": "unavailable",
                "variant": variant,
                "legal_variant": variant != "upgraded"
                or record.get("can_upgrade", True),
            }
            target = (
                "presentation_fields"
                if field in PRESENTATION_FIELDS or check.get("database") is None
                else "unavailable_variables"
            )
            entry["audit_field_kind"] = (
                "presentation" if target == "presentation_fields" else "numeric"
            )
            definitions = (
                record["metadata"]
                .get("card_production_definitions", {})
                .get(variant, {})
            )
            definition = definitions.get(
                field, record["metadata"]["production_definitions"].get(field)
            )
            if field in PRESENTATION_FIELDS or definition is None:
                record["metadata"][target].append(entry)
                continue
            if definition["evidence_kind"] != "production_definition":
                raise ValueError(f"源码补充值证据层级错误：{record['id']}/{field}")
            if (
                definition["game_version"] != VERSION
                or not definition["sources"]
                or any(
                    source["game_version"] != VERSION
                    for source in definition["sources"]
                )
            ):
                raise ValueError(f"源码补充值缺少v111来源：{record['id']}/{field}")
            record["metadata"]["audit_unavailable_resolved_by_definition"].append(entry)
            value = definition["value"]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(
                    f"数值变量的源码补充值必须为数值：{record['id']}/{field}"
                )
            check = {
                **check,
                "engine": value,
                "evidence_kind": "production_definition",
                "method": definition["validation_note"],
                "definition": definition,
            }
        kind = check["evidence_kind"]
        if kind not in {
            "execution",
            "compiled_definition",
            "static_derived",
            "production_definition",
        }:
            raise ValueError(f"未知证据层级：{kind}")
        source = _source(
            {
                "execution": "engine_execution",
                "compiled_definition": "engine_compiled_definition",
                "static_derived": "engine_static_derived",
                "production_definition": "engine_source",
            }[kind],
            record["category"],
            record["id"],
            field,
            check["method"],
            evidence_kind=kind,
        )
        if kind == "production_definition":
            definition = check["definition"]
            source = {
                "kind": "engine_source",
                "path": definition["sources"][0]["path"],
                "field": field,
                "game_version": VERSION,
                "evidence_kind": "production_definition",
                "method": definition["validation_note"],
                "detail": definition["validation_note"],
                "sources": definition["sources"],
                "value_kind": definition["value_kind"],
            }
        context[field] = value
        if kind == "static_derived":
            record["metadata"]["static_derived_variables"].append(
                {
                    "field": field,
                    "value": value,
                    "variant": variant,
                    "source": source,
                    "detail": "仅供静态描述渲染；不得作为动态牌面值教学。",
                }
            )
            continue
        key = _snake(field)
        if field.endswith("Power") and field[:-5] in {"Strength", "Dexterity"}:
            key = _snake(field[:-5])
        # POD费用有单独的不可打出编码；避免审计里的-1被误解为可打出的X费。
        if field == "cost":
            continue
        scope = {
            "production_definition": "v0.111.0生效Rust生产定义；不作为执行观测。具体语义及版本依据见source。",
            "compiled_definition": "独立Rust probe编译的公共常量、版本函数或handler定义；未声称效果执行通过。",
            "execution": PROBE_SCOPE,
        }[kind]
        fact = _fact(key, value, source, variant, scope=scope)
        if not any(
            f["key"] == key and f.get("variant") == variant for f in record["facts"]
        ):
            record["facts"].append(fact)
        context[field] = value
        if field == "Cards" and "drawn" in check["method"]:
            record["facts"].append(
                _fact("extra_draw", value, source, variant, scope=scope)
            )
    return context


def _card(
    record: Record,
    row: Record,
    native: Record,
    bound: Record,
    audited: list[Record],
    upgrades: Record,
) -> None:
    contexts = {}
    record["can_upgrade"] = bool(native["variants"][0]["upgradable"])
    record["is_x_cost"] = bool(
        native["variants"][0]["is_x_cost"] and "Unplayable" not in row["keywords"]
    )
    record["metadata"]["legal_variants"] = (
        ["base", "upgraded"] if record["can_upgrade"] else ["base"]
    )
    record["metadata"]["keyword_names_zh"] = {"Sly": "奇巧"}
    record["metadata"]["native_pod"] = {}
    record["metadata"]["calculated_samples"] = {}
    for up in (False, True):
        variant = "upgraded" if up else "base"
        fact_start = len(record["facts"])
        legal_variant = not up or record["can_upgrade"]
        n, b, a = (
            native["variants"][int(up)],
            bound["variants"][int(up)],
            audited[int(up)],
        )
        if n["upgraded"] != up or a["upgraded"] != up:
            raise ValueError("卡牌升级变体顺序错误")
        for field, wire in (
            ("cost", "base_cost"),
            ("damage", "base_damage"),
            ("block", "base_block"),
        ):
            if n[field] != b[wire] or a["pod"][field] != n[field]:
                raise ValueError(
                    f"原生/Python绑定/POD审计不一致：{record['id']}/{variant}/{field}"
                )
        flags = list(row["keywords"])
        keyword_source = {
            **record["metadata_source"],
            "field": "keywords",
            "detail": "数据库的非数值关键词分类；升级变化另核对生产定义。",
        }
        override = upgrades.get(native["engine_id"].replace("_", "")) if up else None
        if override:
            flags = override["flags"]
            keyword_source = {
                "kind": "engine_source",
                "field": "keywords",
                "game_version": VERSION,
                "path": override["path"],
                "detail": override["expression"],
                "evidence_kind": "source_definition",
            }
        unplayable = "Unplayable" in flags
        is_x_cost = bool(n["is_x_cost"] and not unplayable)
        cost = -2 if unplayable or (n["cost"] == -1 and not is_x_cost) else n["cost"]
        audited_x = next(c["engine"] for c in a["checks"] if c["field"] == "x_cost")
        if is_x_cost != audited_x:
            raise ValueError(f"X费分类与原生审计不一致：{record['id']}")
        source = _source(
            "engine_execution",
            "cards",
            record["id"],
            "POD",
            "native versioned POD; Python run factory cross-check",
            evidence_kind="execution",
            binding_path=str(DB / "binding_observations.json"),
        )
        record["facts"].extend(
            [
                _fact(
                    "base_cost",
                    cost,
                    {
                        **source,
                        "field": "cost",
                        "detail": "原生cost；Unplayable分类使用-2，X保留-1。",
                    },
                    variant,
                ),
                _fact(
                    "base_damage", n["damage"], {**source, "field": "damage"}, variant
                ),
                _fact("base_block", n["block"], {**source, "field": "block"}, variant),
                _fact(
                    "star_cost",
                    n["star_cost"],
                    {**source, "field": "star_cost"},
                    variant,
                ),
                _fact("flags", flags, keyword_source, variant),
                _fact("unplayable", unplayable, keyword_source, variant),
                _fact(
                    "is_x_cost",
                    is_x_cost,
                    {
                        **source,
                        "field": "is_x_cost",
                        "detail": "原生predicate结合Unplayable分类；Quest sentinel不当作X费。",
                    },
                    variant,
                ),
            ]
        )
        for key, field in (("card_type", "type"), ("target_type", "target")):
            record["facts"].append(
                _fact(
                    key,
                    row[field],
                    {**record["metadata_source"], "field": field},
                    variant,
                )
            )
        context = _checks(record, a["checks"], variant)
        if legal_variant:
            contexts[variant] = context
        effect = n["effect"]
        if (
            not unplayable
            and effect["result"] == "Resolved"
            and effect["after"]["choice"] is None
        ):
            damage = effect["before"]["enemy_hp"] - effect["after"]["enemy_hp"]
            record["facts"].append(
                _fact(
                    "probe_executed_damage",
                    damage,
                    {
                        **source,
                        "field": "effect.enemy_hp_delta",
                        "detail": "native dispatch before.enemy_hp - after.enemy_hp",
                    },
                    variant,
                    scope=PROBE_SCOPE,
                )
            )
        record["metadata"]["native_pod"][variant] = {
            k: n[k]
            for k in ("cost", "damage", "block", "is_x_cost", "star_cost", "upgradable")
        }
        samples = n["samples"] if any("engine_counts" in c for c in a["checks"]) else []
        if samples:
            record["metadata"]["calculated_samples"][variant] = samples
        if not legal_variant:
            del record["facts"][fact_start:]
        if record["id"] == "SQUEEZE":
            record["metadata"]["preview_discrepancy"] = {
                "actual_zero_count": [25, 30],
                "hand_preview_zero_count": [30, 36],
                "reason": "手牌预览把自身计入奥斯提攻击牌；训练正文使用CalculationBase及实际分派伤害。",
            }
    _descriptions(record, row, contexts)


def load_records(
    ids: Collection[str] | Mapping[str, Collection[str]] | None = None,
) -> list[Record]:
    """完整三类实体；可传全局ID集合或 {category: IDs}，未知ID显式报错。"""
    bundle = _bundle()
    wanted = (
        None
        if ids is None
        else (
            {c: set(ids.get(c, ())) for c in CATEGORIES}
            if isinstance(ids, Mapping)
            else {c: set(ids) for c in CATEGORIES}
        )
    )
    if isinstance(ids, Mapping) and set(ids) - set(CATEGORIES):
        raise KeyError(f"未知实体类别：{set(ids) - set(CATEGORIES)}")
    all_ids = {r["id"] for rows in bundle["rows"].values() for r in rows}
    requested = set().union(*wanted.values()) if wanted is not None else set()
    if requested - all_ids:
        raise KeyError(f"未知实体ID：{sorted(requested - all_ids)}")
    if isinstance(ids, Mapping):
        for category, selected in ids.items():
            unknown = set(selected) - {r["id"] for r in bundle["rows"][category]}
            if unknown:
                raise KeyError(f"类别内未知实体ID：{category}/{sorted(unknown)}")
    upgrades = _keyword_upgrades()
    native = {c: {r["id"]: r for r in bundle["native"][c]} for c in CATEGORIES}
    bound = {r["id"]: r for r in bundle["binding"]["cards"]}
    card_audit = {
        (r["id"], r["upgraded"]): r for r in bundle["audit"]["cards"]["variants"]
    }
    result = []
    for category in CATEGORIES:
        simple_audit = (
            {r["id"]: r for r in bundle["audit"].get(category, [])}
            if category != "cards"
            else {}
        )
        for row in bundle["rows"][category]:
            id_ = row["id"]
            if wanted is not None and id_ not in wanted[category]:
                continue
            record: Record = {
                "category": category,
                "id": id_,
                "name_zh": row["name"]["zhs"],
                "name_en": row["name"]["eng"],
                "character": row.get("character", row.get("pool", "shared")),
                "rarity": row.get("rarity"),
                "type": row.get("type"),
                "target": row.get("target"),
                "game_version": VERSION,
                "facts": [],
                "engine_build": bundle["binding"]["build_info"],
                "metadata_source": {
                    "kind": "database_metadata",
                    "path": str(DB / f"{category}.json"),
                    "detail": "仅身份、分类、已对齐双语文本模板；数值不读取DB vars/desc。",
                },
                "metadata": {
                    "source_fingerprint": bundle["provenance"],
                    "engine_build_scope": "engine_build为已保存Python观测的build_info；本模块不加载或运行游戏引擎。",
                    "unavailable_variables": [],
                    "presentation_fields": [],
                    "static_derived_variables": [],
                    "production_definitions": {
                        field: definition
                        for (cat, entity_id, field), definition in bundle[
                            "overrides"
                        ].items()
                        if cat == category and entity_id == id_
                    },
                    "card_production_definitions": {
                        variant: {
                            field: definition
                            for (entity_id, field, upgraded), definition in bundle[
                                "card_overrides"
                            ].items()
                            if category == "cards"
                            and entity_id == id_
                            and upgraded == (variant == "upgraded")
                        }
                        for variant in ("base", "upgraded")
                    }
                    if category == "cards"
                    else {},
                    "audit_unavailable_resolved_by_definition": [],
                },
            }
            record["facts"].append(
                _fact(
                    "identity",
                    row["name"],
                    {**record["metadata_source"], "field": "name"},
                )
            )
            if category == "cards":
                _card(
                    record,
                    row,
                    native[category][id_],
                    bound[id_],
                    [card_audit[(id_, up)] for up in (False, True)],
                    upgrades,
                )
            else:
                observed = native[category][id_]
                record["facts"].append(
                    _fact(
                        "native_registered",
                        True,
                        _source(
                            "engine_registry",
                            category,
                            id_,
                            "id",
                            "原生注册表中存在该实体；不表示所有效果均已实现。",
                            evidence_kind="registry",
                        ),
                    )
                )
                context = _checks(record, simple_audit[id_]["checks"])
                _descriptions(record, row, {"base": context})
                record["metadata"]["runtime_unavailable"] = observed.get("unavailable")
            result.append(record)
    return result


def inventory() -> Record:
    """返回实际计数、逐条排除项、逐变体未取得变量和证据分层汇总。"""
    from datagen.knowledge.full_item_overrides import unresolved

    records = load_records()
    unavailable = {c: [] for c in CATEGORIES}
    evidence: dict[str, Counter[str]] = {c: Counter() for c in CATEGORIES}
    presentation_counts: Counter[str] = Counter()
    resolved_counts: Counter[str] = Counter()
    numeric_resolved_counts: Counter[str] = Counter()
    for record in records:
        category = record["category"]
        presentation_counts[category] += len(record["metadata"]["presentation_fields"])
        resolved_entries = record["metadata"][
            "audit_unavailable_resolved_by_definition"
        ]
        resolved_counts[category] += len(resolved_entries)
        numeric_resolved_counts[category] += sum(
            entry["audit_field_kind"] == "numeric" for entry in resolved_entries
        )
        for item in record["metadata"]["unavailable_variables"]:
            unavailable[category].append({"id": record["id"], **item})
        for fact in record["facts"]:
            evidence[category][fact["source"].get("evidence_kind", "metadata")] += 1
    return {
        "game_version": VERSION,
        "counts": dict(Counter(r["category"] for r in records)),
        "total": len(records),
        "expected_counts": EXPECTED_COUNTS.copy(),
        "ids": {
            c: [r["id"] for r in records if r["category"] == c] for c in CATEGORIES
        },
        "excluded": [dict(e) for e in EXCLUSIONS],
        "unavailable_variables": unavailable,
        "unavailable_counts": {c: len(items) for c, items in unavailable.items()},
        "presentation_counts": {c: presentation_counts[c] for c in CATEGORIES},
        "audit_unavailable_counts_including_presentation": {
            c: len(unavailable[c]) + presentation_counts[c] + resolved_counts[c]
            for c in CATEGORIES
        },
        "production_definition_resolved_counts": {
            c: resolved_counts[c] for c in CATEGORIES
        },
        "production_definition_numeric_resolved_counts": {
            c: numeric_resolved_counts[c] for c in CATEGORIES
        },
        "definition_unresolved": unresolved(),
        "upgradeable_cards": sum(r.get("can_upgrade", False) for r in records),
        "evidence_counts": {c: dict(counts) for c, counts in evidence.items()},
        "evidence_count_unit": "输出facts条目数，包含兼容别名；原始逐字段计数见audit_summary。",
        "audit_summary": _read(DB / "numeric_audit.json")["summary"],
        "source_fingerprint": records[0]["metadata"]["source_fingerprint"],
    }
