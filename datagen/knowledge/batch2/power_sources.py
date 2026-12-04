"""能力样例的生产源码定位与265实体广度扫描；不写出数据文件。"""

from __future__ import annotations

import hashlib
import json
import re
from functools import cache
from pathlib import Path
from typing import Any

from datagen.knowledge import source

Record = dict[str, Any]
VERSION = "v0.111.0"
HOOKS = source.CORE + "hooks.rs"
PINNED = {
    HOOKS: "b27bc11e04b7ff0c0b229c3c037b3e04500d894a6bf89b460ef7a7f5364f53a2",
    source.CORE
    + "card_effects.rs": "a7bbd8068bb0c6d0a40d8ac023eb76a567da82467f4ecd3ca46d5518847d5a19",
    source.CORE
    + "damage.rs": "630112f515ab9401e75921be76b7c54fd909850250906a1a1f6fa2fbcbd96336",
    source.CONTENT
    + "monsters/act2_hive.rs": "8d48184c9406e9a5da4a53b6d5e51b51e1cbb14debd7375d1777b1b6dbc00221",
}


def validate_sources() -> None:
    for path, expected in PINNED.items():
        if hashlib.sha256((source.ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"能力生产源码已漂移，须重新审阅：{path}")


@cache
def _production_file(root: str, path: str) -> tuple[str, str]:
    raw = (Path(root) / path).read_text()
    return source.production_rust(raw), hashlib.sha256(raw.encode()).hexdigest()


def production_file(path: str) -> tuple[str, str]:
    return _production_file(str(source.ROOT), path)


def _fixed_version(code: str) -> str:
    # 公共specialize处理完整if；这里补充匹配守卫与布尔表达式中的纯版本比较。
    pattern = r"(?:state\.game_version|version|game_version)\s*(?:>=|<=|==|!=|>|<)\s*(?:(?:crate|sts2_core)::)?GameVersion::V\d+_\d+_\d+"

    def evaluate(match: re.Match[str]) -> str:
        expr = re.sub(r"\s+", "", match[0])
        value = source._condition_value(expr)
        if value is None:
            raise ValueError(f"不能推演的版本条件：{expr}")
        return str(value).lower()

    return re.sub(pattern, evaluate, code)


# 已逐段审阅的生产片段；保留原始行号，由公共 source._file 的固定摘要阻止漂移。
RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "AFTERIMAGE": ((15250, 15250), (16862, 16878), (16995, 17000)),
    "DEMON_FORM": ((9424, 9457),),
    "NOXIOUS_FUMES": ((9487, 9534),),
    "INFINITE_BLADES": ((15594, 15597), (15672, 15704)),
    "FEEL_NO_PAIN": ((17851, 17864),),
    "DARK_EMBRACE": ((17865, 17880), (18908, 18948)),
    "JUGGERNAUT": ((13493, 13534),),
    "FLAME_BARRIER": ((4787, 4802), (8398, 8413)),
    "VIGOR": ((3693, 3722),),
    "BUFFER": ((5396, 5396),),
    "BARRICADE": ((5261, 5269),),
    "BLUR": ((5270, 5277), (9317, 9337)),
    "RITUAL": ((8509, 8553),),
    "PLATING": ((6636, 6730), (8714, 8748), (9669, 9689)),
    "CURL_UP": ((17633, 17660),),
    "REGEN": ((6759, 6774),),
    "ENRAGE": ((17461, 17485),),
    "THORNS": ((4709, 4757),),
}


@cache
def database() -> dict[str, Record]:
    rows = json.loads((source.ROOT / "gamedb" / VERSION / "powers.json").read_text())
    if len(rows) != 265 or len({r["id"] for r in rows}) != 265:
        raise ValueError("v0.111.0能力清单发生漂移，须复核265实体口径")
    return {r["id"]: r for r in rows}


CANONICAL_BEHAVIOR_VARIANTS = {"SIC_EM": "SicEmPower", "DEVOUR_LIFE": "DevourLifePower"}


def identity_variants(enum_code: str) -> dict[str, Record]:
    """按wire身份归组；同名legacy与实际handler显式区分，不依赖声明顺序。"""
    aliases: dict[str, list[str]] = {}
    for variant, ident in re.findall(r'Self::(\w+)\s*=>\s*"([A-Z_]+)"', enum_code):
        aliases.setdefault(ident, []).append(variant)
    duplicates = {k for k, values in aliases.items() if len(values) > 1}
    if duplicates != set(CANONICAL_BEHAVIOR_VARIANTS):
        raise ValueError(f"能力wire别名发生变化，须重新审阅：{sorted(duplicates)}")
    result = {}
    for ident, values in aliases.items():
        primary = CANONICAL_BEHAVIOR_VARIANTS.get(ident, values[0])
        if primary not in values:
            raise ValueError(f"能力实际handler身份缺失：{ident}/{primary}")
        result[ident] = {
            "variant": primary,
            "variants": sorted(values),
            "legacy_variants": sorted(v for v in values if v != primary),
            "wire_restore_ambiguous": len(values) > 1,
        }
    return result


@cache
def source_mapping() -> dict[str, Record]:
    """映射数据库身份到原生枚举及生产引用；引用存在不等于机制已实现。"""
    enum_path = source.CORE + "power_ids_generated.rs"
    enum_code = source.production_rust((source.ROOT / enum_path).read_text())
    identities = identity_variants(enum_code)
    variants = {ident: row["variant"] for ident, row in identities.items()}
    reverse = {
        variant: ident
        for ident, row in identities.items()
        for variant in row["variants"]
    }
    mapping: dict[str, Record] = {
        ident: {
            **identities[ident],
            "enum_path": enum_path,
            "enum_line": next(
                (
                    i
                    for i, line in enumerate(enum_code.splitlines(), 1)
                    if re.search(rf'Self::{variants.get(ident)}\s*=>\s*"{ident}"', line)
                ),
                None,
            ),
            "locations": [],
        }
        for ident in database()
    }
    # 查所有 core/content 生产文件，而非只查样例状态或数据库描述。
    for base in (source.CORE, source.CONTENT):
        for path in sorted((source.ROOT / base).rglob("*.rs")):
            if path.name == "power_ids_generated.rs":
                continue
            raw = path.read_text()
            if "PowerKind::" not in raw:
                continue
            production = source.production_rust(raw)
            code, _ = source.specialize_v0111(production)
            # 版本裁剪会改变行数，定位使用去注释/去测试但未折叠的原始行号。
            active = set(re.findall(r"PowerKind::(\w+)", code))
            relative = str(path.relative_to(source.ROOT))
            for line, text in enumerate(production.splitlines(), 1):
                for variant in set(re.findall(r"PowerKind::(\w+)", text)) & active:
                    ident = reverse.get(variant)
                    if ident in mapping:
                        mapping[ident]["locations"].append(
                            {"path": relative, "line": line, "variant": variant}
                        )
    return mapping


def sources_for(ident: str) -> list[Record]:
    """样例只收专用执行片段及必要公用函数，不收注释、测试或整个巨型钩子。"""
    validate_sources()
    result: list[Record] = []
    for first, last in RANGES[ident]:
        row = dict(source._source(HOOKS, first, last, "能力触发或结算的原始生产片段。"))
        row["unit_kind"] = "production_fragment"
        result.append(row)
    functions: dict[str, tuple[str, ...]] = {
        "REGEN": ("regen_tick_effects",),
        "DARK_EMBRACE": ("take_dark_embrace_turn_end_draw",),
        "VIGOR": (
            "latch_vigor_at_play_start",
            "end_player_attack_command",
            "release_vigor_latch",
        ),
    }
    for name in functions.get(ident, ()):
        result.append(dict(source._fn(HOOKS, name)))
    if ident == "BUFFER":
        for name in ("decrement_buffer_on_target", "hp_lost_after_osty_buffer"):
            result.append(dict(source._fn(source.CORE + "damage.rs", name)))
    if ident == "CURL_UP":
        for name in ("curl_up_after_damage", "install_curl_up_handlers"):
            result.append(
                dict(source._fn(source.CONTENT + "monsters/act2_hive.rs", name))
            )
    if ident == "RITUAL":
        result.append(
            dict(source._fn(source.CORE + "card_effects.rs", "arm_skip_next_tick"))
        )
        result.append(
            dict(source._fn(source.CORE + "card_effects.rs", "side_gate_arms_skip"))
        )
    if ident == "PLATING":
        result.append(
            dict(source._source(HOOKS, 8793, 8838, "首轮敌人覆甲的开场格挡。"))
        )
    # 同种能力已有实例时的真实叠加入口；明确标成片段。
    row = dict(
        source._source(
            source.CORE + "card_effects.rs",
            1456,
            1509,
            "已有能力实例的叠加与零值移除。",
        )
    )
    row["unit_kind"] = "production_fragment"
    result.append(row)
    for row in result:
        original, _ = production_file(row["path"])
        lines = original.splitlines()
        code = "\n".join(lines[row["start_line"] - 1 : row["end_line"]])
        code, _ = source.specialize_v0111(code)
        row["code"] = _fixed_version(code).strip("\n")
        row["layout"] = "production_indentation_and_line_breaks"
        row["version_note"] += (
            " 所有纯版本比较均以v0.111.0求值，包括匹配守卫与布尔表达式。"
        )
        row["version_status"] = VERSION
        raw = (source.ROOT / row["path"]).read_bytes()
        row["file_sha256"] = hashlib.sha256(raw).hexdigest()
        if not row["code"] or "#[test]" in row["code"] or "#[cfg(test)]" in row["code"]:
            raise ValueError(f"生产源码提取失败：{ident}")
    return result
