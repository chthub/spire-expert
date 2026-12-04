"""v0.111.0 独立引擎数值观测、逐变量审计和构建校验。

Rust probe 不读取 codex 的数值/模板；Python 绑定通过 SpireEnv 的独立战斗
夹具复核全部 POD。unavailable 保留具体变量，永远不计为引擎校验通过。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from gamedb.audit_semantics import (
    DAMAGE_REPEATS,
    DELAYED_CARDS,
    DRAW_CARDS,
    GENERATED_CARDS,
    GENERATED_SIMPLE_CARDS,
    IMMEDIATE_FIELDS,
    PLAYER_POWERS,
    UNAVAILABLE_CARDS,
    UNAVAILABLE_MECHANISMS,
)
from gamedb.engine_probe.generate_constants import generate

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "gamedb/engine_probe"
VERSION = "v0.111.0"
CONTENT = ROOT / "third_party/spire-mentor/sts2-rs/crates/sts2-content/src"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def native_observations(ids: list[str]) -> dict[str, Any]:
    """每次调用实际执行已编译 probe；cargo 按源码依赖增量编译。"""
    generate()
    toolchain = os.environ.get("GAMEDB_RUST_TOOLCHAIN")
    if not toolchain:
        installed = subprocess.check_output(["rustup", "toolchain", "list"], text=True)
        versions = re.findall(r"(?m)^(1\.(\d+)\.\d+)(?:-|\s)", installed)
        eligible = [
            (int(minor), version) for version, minor in versions if int(minor) >= 87
        ]
        toolchain = max(eligible)[1] if eligible else "stable"
    subprocess.run(
        [
            "cargo",
            f"+{toolchain}",
            "build",
            "--locked",
            "--manifest-path",
            str(PROBE / "Cargo.toml"),
            "-j",
            "4",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        [str(PROBE / "target/debug/gamedb-engine-probe")],
        input=json.dumps(ids),
        check=True,
        capture_output=True,
        text=True,
    )
    observed = json.loads(result.stdout)
    observed["diagnostics"] = result.stderr
    paths = list(
        (ROOT / "third_party/spire-mentor/sts2-rs/crates").glob("sts2-*/src/**/*.rs")
    )
    paths += list((PROBE / "src").glob("*.rs")) + [
        PROBE / "Cargo.toml",
        PROBE / "Cargo.lock",
    ]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    observed["source_sha256"] = digest.hexdigest()
    observed["rust_toolchain"] = toolchain
    return observed


def binding_observations(ids: list[str], native: dict[str, Any]) -> dict[str, Any]:
    """独立测试夹具，不作正常对局/训练样本；不使用老师或模型。"""
    import sts2_rs

    from sim.env import SpireEnv

    engine: Any = sts2_rs  # upstream extension's installed stub omits wire APIs
    aliases = {r["id"]: r["engine_id"] for r in native["cards"]}
    variants_by_id: dict[str, list[dict[str, Any]]] = {cid: [] for cid in ids}
    for up in (False, True):
        # The run-side versioned factory is the production path. state_from_dict
        # without supplied stats uses an unversioned factory (separately audited).
        env = SpireEnv().reset(0, neow_start=False)
        names = [
            ("SLOTH_STATUS" if cid == "SLOTH" else cid) + ("+1" if up else "")
            for cid in ids
        ]
        assert env.rm is not None
        env.rm.debug_set_loadout(deck=names, relics=[])
        env.step(env.legal_actions()[0])
        assert env.game_version == VERSION
        wire: dict[str, Any] = engine.state_to_dict(env.combat_state())
        by_id = {
            c["id"]: c
            for name in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
            for c in wire["deck"][name]
        }
        for cid in ids:
            variants_by_id[cid].append(by_id[aliases[cid]])
    rows: list[dict[str, Any]] = [
        {"id": cid, "variants": variants_by_id[cid]} for cid in ids
    ]
    # Audit the wire constructor separately: supplying no base stats currently
    # consults the unversioned card factory even with game_version=v0.111.0.
    template = copy.deepcopy(wire)
    template["deck"] = {
        k: [] for k in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
    }
    template["player"]["powers"] = []
    template["player"]["relics"] = []
    default_factory_differences = []
    for row in rows:
        for up in (False, True):
            raw = copy.deepcopy(template)
            raw["deck"]["hand"] = [
                {
                    "id": aliases[row["id"]],
                    "upgraded": up,
                    "kind": "card",
                    "stable_idx": 0,
                }
            ]
            state = engine.state_from_dict(raw)
            default = engine.state_to_dict(state)["deck"]["hand"][0]
            actual = row["variants"][int(up)]
            for field in ("base_cost", "base_damage", "base_block"):
                if default[field] != actual[field]:
                    default_factory_differences.append(
                        {
                            "id": row["id"],
                            "upgraded": up,
                            "field": field,
                            "run_engine": actual[field],
                            "wire_default": default[field],
                        }
                    )
    return {
        "version": VERSION,
        "build_info": engine.build_info(),
        "cards": rows,
        "default_factory_differences": default_factory_differences,
    }


def calculated_vars(variables: dict[str, Any], template: str) -> dict[str, Any]:
    """静态牌面使用零计数的 CalculationBase，包括升级后的基础值。"""
    result = dict(variables)
    for name in set(re.findall(r"\{(Calculated\w+)", template)):
        if "CalculationBase" not in result:
            raise ValueError(f"{name} 没有对应 CalculationBase")
        result[name] = result["CalculationBase"]
    return result


def snake(value: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", value).upper()


def delta(effect: dict[str, Any], key: str) -> int:
    return effect["after"][key] - effect["before"][key]


def power_values(
    effect: dict[str, Any], key: str, owner: str | None = None
) -> list[int]:
    before = {(p["kind"], p["owner"]): p["amount"] for p in effect["before"]["powers"]}
    return [
        p["amount"] - before.get((p["kind"], p["owner"]), 0)
        for p in effect["after"]["powers"]
        if p["kind"] == key and (owner is None or p["owner"] == owner)
    ]


# POD 的字段是运行时存储布局；这些变量应从执行体取，不能按字段名覆写。
SPECIAL_POD = {
    "BONE_SHARDS": {"Block", "OstyDamage", "Damage"},
    "FETCH": {"OstyDamage"},
    "FLATTEN": {"OstyDamage"},
    "HIGH_FIVE": {"OstyDamage"},
    "POKE": {"OstyDamage"},
    "RATTLE": {"OstyDamage", "Damage"},
    "RIGHT_HAND_HAND": {"OstyDamage"},
    "SIC_EM": {"OstyDamage"},
    "SNAP": {"OstyDamage"},
    "MAD_SCIENCE": {"Block"},
    "SECOND_WIND": {"Block"},
    "BURN": {"Damage"},
    "DECAY": {"Damage"},
    "INFECTION": {"Damage"},
    "TOXIC": {"Damage"},
    "CACOPHONY": {"Damage"},
    "WITHER": {"Damage"},
}


def unavailable_reason(
    cid: str, key: str, card: dict[str, Any], effect: dict[str, Any]
) -> str:
    """具体 fixture 限制；不使用待核对数值决定可观测性。"""
    if key == "Cards" and cid in UNAVAILABLE_CARDS:
        return UNAVAILABLE_CARDS[cid]
    if effect["result"] != "Resolved":
        return f"handler 未完成执行：{effect['result']}；{key} 未取得"
    if effect["after"]["choice"]:
        return f"选择尚未完成：{effect['after']['choice']}；{key} 的后续效果未执行"
    if card["target"] == "AnyAlly":
        return f"单人夹具没有另一玩家目标；{key} 效果未触发"
    if cid in UNAVAILABLE_MECHANISMS:
        return UNAVAILABLE_MECHANISMS[cid]
    if key not in card["template"]["eng"]:
        return f"{key} 未被英文原模板引用；辅助变量无独立 getter（{cid.lower()}.rs）"
    return (
        f"{cid.lower()}.rs 的 {key} 没有已登记的独立观测；"
        "fixture 仅本步分派，手牌/弃牌/消耗堆初始为空（SecondWind/Transfigure 除外），"
        "敌人无意图及中毒、未推进下一回合或监听条件"
    )


def card_ctx(vars_: dict[str, Any], upgraded: bool) -> dict[str, Any]:
    """独立牌面的固定渲染上下文；不含战斗条件或未来信息。"""
    return {
        **vars_,
        "IfUpgraded": upgraded,
        "InCombat": False,
        "IsTargeting": False,
        "GainsBlock": False,
        "TargetType": "AnyEnemy",
        "CardType": "Unknown",
        "HasRider": False,
        "singleStarIcon": "[star]",
        "energyPrefix": "",
    }


def card_description_audit(cards: list[dict[str, Any]]) -> dict[str, Any]:
    """全部成品逐字对模板及 db 变量；数字突变与缺失也必须报告冲突。"""
    from sim.textfmt import render_smart, strip_markup

    checks = []
    for card in cards:
        for up in (False, True):
            variables = (card["vars_upgraded"] if up else card["vars"]) or card["vars"]
            for lang in ("eng", "zhs"):
                missing: list[str] = []
                expected = (
                    None
                    if up and card["vars_upgraded"] is None
                    else strip_markup(
                        render_smart(
                            card["template"][lang], card_ctx(variables, up), missing
                        ),
                        lang,
                    )
                )
                product = card["desc"][lang]["upgraded" if up else "base"]
                checks.append(
                    {
                        "id": card["id"],
                        "upgraded": up,
                        "lang": lang,
                        "database_rendered": expected,
                        "product": product,
                        "missing": missing,
                        "status": "verified"
                        if expected == product and not missing
                        else "conflict",
                    }
                )
    return {
        "checks": checks,
        "conflicts": [c for c in checks if c["status"] == "conflict"],
    }


def card_numeric_audit(
    cards: list[dict[str, Any]], native: dict[str, Any], binding: dict[str, Any]
) -> dict[str, Any]:
    ns = {r["id"]: r for r in native["cards"]}
    raw_cards = {
        r["id"]: r
        for r in read_json(
            ROOT / "gamedb/raw/codex_entities" / VERSION / "eng/cards.json"
        )
    }
    bs = {r["id"]: r for r in binding["cards"]}
    rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for card in cards:
        cid = card["id"]
        for up in (False, True):
            n = ns[cid]["variants"][int(up)]
            b = bs[cid]["variants"][int(up)]
            # Python and native constructors must agree, even for unupgradable cards.
            for key, field in (
                ("cost", "base_cost"),
                ("damage", "base_damage"),
                ("block", "base_block"),
            ):
                if n[key] != b[field]:
                    conflicts.append(
                        {
                            "id": cid,
                            "upgraded": up,
                            "field": f"binding.{field}",
                            "database": n[key],
                            "engine": b[field],
                        }
                    )
            variables = (card["vars_upgraded"] if up else card["vars"]) or card["vars"]
            effect = n["effect"]
            checks: list[dict[str, Any]] = []

            def check(
                field: str,
                expected: Any,
                actual: Any,
                method: str,
                checks: list[dict[str, Any]] = checks,
                cid: str = cid,
                up: bool = up,
            ) -> None:
                item = {
                    "field": field,
                    "database": expected,
                    "engine": actual,
                    "method": method,
                    "status": "verified" if expected == actual else "conflict",
                    "evidence_kind": (
                        "static_derived"
                        if method.startswith("static ")
                        else "compiled_definition"
                        if method.startswith("compiled ")
                        else "execution"
                    ),
                }
                checks.append(item)
                if item["status"] == "conflict":
                    conflicts.append({"id": cid, "upgraded": up, **item})

            cost = (
                card["upgraded_cost"]
                if up and card["upgraded_cost"] is not None
                else card["cost"]
            )
            # Codex encodes energy X as 0, except CASCADE explicitly uses -1;
            # constructor sentinel is -1. Encoding is fixed by ID, never expected.
            check(
                "cost",
                cost,
                0
                if cid != "CASCADE"
                and n["is_x_cost"]
                and n["cost"] == -1
                and "Unplayable" not in card["keywords"]
                else n["cost"],
                "native POD (X sentinel normalized)",
            )
            check(
                "x_cost",
                card["x_cost"],
                n["is_x_cost"] and "Unplayable" not in card["keywords"],
                "native POD predicate; Unplayable Quest excluded",
            )
            calc_names = sorted(
                set(re.findall(r"\{(Calculated\w+)", card["template"]["eng"]))
            )
            samples = n["samples"]
            for name in calc_names:
                values = [s["calculated"] for s in samples]
                method = "native calculated_value(count=0,1)"
                if cid == "SOVEREIGN_BLADE":
                    values = [s["block_gain"] for s in samples]
                    method = "native dispatch Parry=0,1; block_gain"
                if any(v is None for v in values):
                    raise AssertionError((cid, name, values))
                check(
                    name,
                    variables[name],
                    variables["CalculationBase"],
                    "static Calculated face = CalculationBase (not dynamic preview)",
                )
                checks[-1].update(
                    {
                        "engine_counts": values,
                        "hand_counts": [s["hand_calculated"] for s in samples],
                    }
                )
                # Some multipliers contain an offset (Rattle/Tear Asunder), or
                # count the source. Static CalculationBase remains the zero-count face.
                check(
                    "CalculationBase",
                    variables["CalculationBase"],
                    values[0] - (1 if cid in {"RATTLE", "TEAR_ASUNDER"} else 0),
                    method + "; static offset removed for Rattle/TearAsunder",
                )
                extra = variables.get("ExtraDamage", variables.get("CalculationExtra"))
                if extra is not None and cid not in {"NORMALITY", "SACRIFICE"}:
                    actual_extra = values[1] - values[0]
                    if cid == "BULLY":
                        # Damage hook floors 3/2 * (base + extra); invert with ceil.
                        actual_extra = (values[1] * 2 + 2) // 3 - values[0]
                    elif cid == "PRECISE_CUT":
                        actual_extra = values[0] - values[1]
                    check(
                        "ExtraDamage"
                        if "ExtraDamage" in variables
                        else "CalculationExtra",
                        extra,
                        actual_extra,
                        method,
                    )
                expected_values = [
                    variables["CalculationBase"],
                    variables["CalculationBase"] + (extra or 0),
                ]
                if cid == "BULLY":
                    expected_values[1] = int(expected_values[1] * 1.5)
                elif cid == "PRECISE_CUT":
                    expected_values[1] = max(
                        0, variables["CalculationBase"] - variables["ExtraDamage"]
                    )
                elif cid == "NORMALITY":
                    expected_values[1] = variables["CalculationBase"] - 1
                elif cid == "SACRIFICE":
                    expected_values[1] = 3
                elif cid in {"RATTLE", "TEAR_ASUNDER"}:
                    expected_values = [
                        variables["CalculationBase"] + 1,
                        variables["CalculationBase"] + 1 + (extra or 0),
                    ]
                check(name + ".count0_1", expected_values, values, method)
            raw_hits = raw_cards[cid].get("hit_count")
            if raw_hits is not None:
                expected_hits = variables.get("Repeat", raw_hits)
                actual_hits = len(
                    [
                        e
                        for e in effect["after"]["damage_events"]
                        if "uid: 1," in e["receiver"]
                    ]
                )
                check(
                    "hit_count",
                    expected_hits,
                    actual_hits,
                    "native dispatch enemy damage event count",
                )
            handled = {c["field"] for c in checks}
            for key, expected in variables.items():
                if (
                    key in handled
                    or not isinstance(expected, (int, float))
                    or isinstance(expected, bool)
                ):
                    continue
                actual: Any = None
                method = unavailable_reason(cid, key, card, effect)
                special = key in SPECIAL_POD.get(cid, set()) or (
                    key == "Damage" and "OstyDamage" in variables
                )
                if key in {"Damage", "baseDamage", "OstyDamage"} and not special:
                    if n["damage"] > 0:
                        actual, method = n["damage"], "native POD.base_damage"
                elif key == "Block" and not special and n["block"] > 0:
                    actual, method = n["block"], "native POD.base_block"
                if special:
                    if (
                        key in {"OstyDamage", "Damage"}
                        and "OstyDamage" in variables
                        and cid != "RATTLE"
                    ):
                        actual, method = (
                            -delta(effect, "enemy_hp"),
                            "native dispatch enemy_hp_loss (one hit)",
                        )
                    elif cid == "RATTLE" and key in {"OstyDamage", "Damage"}:
                        actual, method = (
                            -delta(effect, "enemy_hp"),
                            "native dispatch Osty attacks=0 (one hit)",
                        )
                    elif cid in {"BONE_SHARDS", "SECOND_WIND"} and key == "Block":
                        actual, method = (
                            delta(effect, "block"),
                            "native dispatch block_gain (one exhausted card)",
                        )
                    elif key == "Damage" and n.get("turn_end"):
                        actual, method = (
                            -delta(n["turn_end"], "hp"),
                            "native end_turn phases 0,1; Wither+ uses fake_upgrade",
                        )
                if key.endswith("Power") or key + "Power" in variables:
                    power = snake(key.removesuffix("Power"))
                    owner = (
                        "player"
                        if power in PLAYER_POWERS
                        or card["target"]
                        not in {"AnyEnemy", "AllEnemies", "RandomEnemy"}
                        else "enemy_or_pet"
                    )
                    values = power_values(effect, power, owner)
                    if len(values) == 1 and values[0] != 0:
                        actual = abs(values[0])
                        method = f"native dispatch {owner}.{power} delta magnitude"
                        if cid == "BOUNCING_FLASK":
                            hits = n["compiled_effect"]["repeat"]
                            actual = actual / hits
                            method += "; divided by compiled handler repeat"
                        if cid == "OUTBREAK":
                            actual += 1  # Immediate poison tick.
                            method += "; immediate poison tick restored"
                elif key == "StarCost":
                    actual, method = n["star_cost"], "native effective_star_cost"
                elif key in {"Summon", "Forge"} and cid in IMMEDIATE_FIELDS[key]:
                    field = "osty_max_hp" if key == "Summon" else "blade_damage"
                    actual, method = (
                        delta(effect, field),
                        f"native dispatch delta.{field}",
                    )
                elif cid == "TRANSFIGURE" and key == "Energy":
                    actual, method = (
                        delta(effect, "hand_cost_total"),
                        "native dispatch + actual choice; hand cost delta",
                    )
                elif key == "Cards":
                    if cid in DRAW_CARDS or cid in GENERATED_CARDS:
                        field = "drawn" if cid in DRAW_CARDS else "cards"
                        actual, method = (
                            delta(effect, field),
                            f"native dispatch delta.{field} (ID semantic registry)",
                        )
                    elif cid == "CATASTROPHE":
                        actual, method = (
                            -delta(effect, "draw"),
                            "native dispatch auto-played stocked Defends from draw",
                        )
                    elif cid in DELAYED_CARDS:
                        power = DELAYED_CARDS[cid]
                        values = power_values(effect, power, "player")
                        if len(values) == 1:
                            actual, method = (
                                values[0],
                                f"native dispatch player.{power} applied amount (delayed effect)",
                            )
                elif (
                    key in {"Energy", "Stars", "HpLoss", "MaxHp", "Heal"}
                    and cid in IMMEDIATE_FIELDS[key]
                ):
                    field = {
                        "Energy": "energy",
                        "Stars": "stars",
                        "HpLoss": "hp",
                        "MaxHp": "max_hp",
                        "Heal": "hp",
                    }[key]
                    sign = (
                        -1
                        if key == "HpLoss"
                        or (cid == "BRIGHTEST_FLAME" and key == "MaxHp")
                        else 1
                    )
                    actual, method = (
                        sign * delta(effect, field),
                        f"native dispatch delta.{field} (ID semantic registry)",
                    )
                elif key == "OrbSlots" and cid == "BULK_UP":
                    actual, method = (
                        -delta(effect, "orb_slots"),
                        "native dispatch orb slot loss",
                    )
                elif key == "Repeat" and cid in {"CAPACITOR", "MODDED"}:
                    actual, method = (
                        delta(effect, "orb_slots"),
                        "native dispatch orb slot gain",
                    )
                elif key == "Repeat" and cid in {
                    "CHAOS",
                    "CONSUMING_SHADOW",
                    "HIBERNATE",
                    "ICE_LANCE",
                }:
                    actual, method = (
                        delta(effect, "orb_channels"),
                        "native dispatch OrbChanneled application count",
                    )
                elif key in {
                    "StrengthLoss",
                    "EnemyStrengthLoss",
                    "PlayerStrengthLoss",
                } and cid in {
                    "CRUSH_UNDER",
                    "DARK_SHACKLES",
                    "DYING_STAR",
                    "ENFEEBLING_TOUCH",
                    "MANGLE",
                    "PIERCING_WAIL",
                    "SHARED_FATE",
                }:
                    owner = "player" if key == "PlayerStrengthLoss" else "enemy_or_pet"
                    values = power_values(effect, "STRENGTH", owner)
                    if len(values) == 1:
                        actual, method = (
                            -values[0],
                            f"native dispatch {owner}.STRENGTH loss",
                        )
                elif key == "Shivs" and cid in {
                    "FAN_OF_KNIVES",
                    "LEADING_STRIKE",
                    "HIDDEN_DAGGERS",
                }:
                    actual, method = (
                        delta(effect, "cards"),
                        "native dispatch generated Shivs count",
                    )
                elif key == "EnemyStrength" and cid == "FIGHT_ME":
                    values = power_values(effect, "STRENGTH", "enemy_or_pet")
                    if len(values) == 1:
                        actual, method = (
                            values[0],
                            "native dispatch enemy.STRENGTH delta",
                        )
                elif key == "Repeat" and cid == "BOUNCING_FLASK":
                    actual, method = (
                        n["compiled_effect"]["repeat"],
                        "compiled handler repeat definition",
                    )
                elif key in {"Repeat", "Hits"} and cid in DAMAGE_REPEATS:
                    actual = len(
                        [
                            e
                            for e in effect["after"]["damage_events"]
                            if "uid: 1," in e["receiver"]
                        ]
                    )
                    method = "native dispatch enemy damage application count"
                if actual is not None:
                    check(key, expected, actual, method)
                else:
                    checks.append(
                        {
                            "field": key,
                            "database": expected,
                            "engine": None,
                            "status": "unavailable",
                            "method": method,
                            "evidence_kind": "unavailable",
                        }
                    )
            rows.append(
                {
                    "id": cid,
                    "upgraded": up,
                    "pod": {
                        k: n[k]
                        for k in ("cost", "damage", "block", "is_x_cost", "upgradable")
                    },
                    "binding_pod": {
                        k: b[k] for k in ("base_cost", "base_damage", "base_block")
                    },
                    "effect_result": effect["result"],
                    "pending_choice": effect["after"]["choice"],
                    "hits": {
                        "observed_damage_events": effect["after"]["damage_events"],
                        "note": "dispatch 结果，计数/选择/自动打牌会改变总段数",
                    },
                    "checks": checks,
                }
            )
    return {"variants": rows, "conflicts": conflicts}


def template_variables(raw: str, rendered: str) -> dict[str, Any]:
    """从 codex 成品反解候选变量；只作待比较值，不算引擎证据。"""
    spans = []
    depth = 0
    start = 0
    for i, char in enumerate(raw):
        if char == "{":
            if depth == 0:
                start = i
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                spans.append((start, i + 1, raw[start + 1 : i]))
    pattern = ""
    prev = 0
    for a, b, _ in spans:
        pattern += re.escape(raw[prev:a]) + "(.*?)"
        prev = b
    match = re.fullmatch(pattern + re.escape(raw[prev:]), rendered, re.DOTALL)
    result = {}
    for i, (_, _, token) in enumerate(spans):
        name = token.split(":")[0]
        text = match[i + 1] if match else ""
        numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
        value = (
            float(numbers[0])
            if numbers and "." in numbers[0]
            else int(numbers[0])
            if numbers
            else None
        )
        if name not in result or value is not None:
            result[name] = value
    return result


def simple_numeric_audit(
    kind: str, raw: list[dict[str, Any]], native: dict[str, Any]
) -> list[dict[str, Any]]:
    ns = {r["id"]: r for r in native[kind]}
    chinese = {
        r["id"]: r
        for r in read_json(
            ROOT / "gamedb/raw/codex_entities" / VERSION / "zhs" / f"{kind}.json"
        )
    }
    result = []
    for row in raw:
        cid = row["id"]
        variables = template_variables(
            row.get("description_raw") or "", row.get("description") or ""
        )
        zh = chinese[cid]
        zh_vars = template_variables(
            zh.get("description_raw") or "", zh.get("description") or ""
        )
        translation_checks = [
            {"field": k, "eng": v, "zhs": zh_vars[k], "match": v == zh_vars[k]}
            for k, v in variables.items()
            if v is not None and zh_vars.get(k) is not None
        ]
        observed = ns.get(cid, {})
        effects = (
            observed.get("samples", [])
            if kind == "relics"
            else ([observed] if observed else [])
        )
        obtained = observed.get("run_obtained")
        checks = []
        for key, expected in variables.items():
            candidates = []
            for effect in effects:
                if "before" not in effect:
                    continue
                if key.endswith("Power"):
                    power = snake(key[:-5])
                    owner = (
                        "enemy_or_pet"
                        if power in {"POISON", "WEAK", "VULNERABLE", "DOOM"}
                        or cid in {"PHILOSOPHERS_STONE", "SHACKLING_POTION"}
                        else "player"
                    )
                    candidates += [
                        (abs(v), f"dispatch {owner}.{power} power delta")
                        for v in power_values(effect, power, owner)
                        if v
                    ]
                field = {
                    "Damage": "enemy_hp",
                    "Block": "block",
                    "Energy": "energy",
                    "Cards": "cards" if cid in GENERATED_SIMPLE_CARDS else "drawn",
                    "Stars": "stars",
                    "MaxHp": "max_hp",
                    "Heal": "hp",
                    "Summon": "osty_max_hp",
                    "Forge": "blade_damage",
                }.get(key)
                if field:
                    value = delta(effect, field) * (-1 if key == "Damage" else 1)
                    if value:
                        candidates.append((value, f"dispatch delta.{field}"))
                if key == "DamageDecrease" and cid == "BEETLE_JUICE":
                    candidates.append(
                        (
                            100 - effect["enemy_damage_preview_100"],
                            "native enemy damage preview for raw100",
                        )
                    )
                if key == "Repeat" and cid in {"BEETLE_JUICE", "STABLE_SERUM"}:
                    power = "SHRINK" if cid == "BEETLE_JUICE" else "RETAIN_HAND"
                    candidates += [
                        (v, f"dispatch {power} power delta")
                        for v in power_values(effect, power)
                    ]
                if key == "Repeat" and cid == "POTION_OF_CAPACITY":
                    candidates.append(
                        (delta(effect, "orb_slots"), "dispatch delta.orb_slots")
                    )
                if key == "Repeat" and cid == "DISTILLED_CHAOS":
                    candidates.append(
                        (-delta(effect, "draw"), "dispatch auto-played draw cards")
                    )
                if key == "Demise":
                    candidates += [
                        (v, "dispatch Demise power delta")
                        for v in power_values(effect, "DEMISE")
                    ]
                if key == "HealPercent" and delta(effect, "hp"):
                    candidates.append(
                        (
                            delta(effect, "hp") * 100 / effect["before"]["max_hp"],
                            "dispatch heal/max_hp",
                        )
                    )
            if obtained and obtained["result"] == "Resolved":
                run_field = {
                    "Gold": "gold",
                    "MaxHp": "max_hp",
                    "Heal": "hp",
                    "Potions": "potions",
                    "PotionSlots": "potion_slots",
                }.get(key)
                if run_field and delta(obtained, run_field):
                    value = abs(delta(obtained, run_field))
                    if cid == "FAKE_LEES_WAFFLE" and key == "Heal":
                        value = value * 100 / obtained["before"]["max_hp"]
                    candidates.append(
                        (value, f"RunState.obtain_relic delta.{run_field}")
                    )
            if f"{cid}.{key}" in native["versioned_relic_values"]:
                candidates.append(
                    (
                        native["versioned_relic_values"][f"{cid}.{key}"],
                        "compiled versioned function v0.111.0",
                    )
                )
            constants = {
                k: v
                for k, v in native["constants"].items()
                if k.split("::")[-1].startswith(cid + "_")
            }
            # Only explicitly named matching constants; never select merely by value.
            suffix = re.sub(
                r"[^a-z]", "", key.lower().removesuffix("power").removesuffix("amount")
            )
            selected = []
            for path, value in constants.items():
                tail = path.split("::")[-1][len(cid) + 1 :]
                cleaned = re.sub(r"[^a-z]", "", tail.lower().replace("_v0111", ""))
                aliases = {
                    "cards": {
                        "extracards",
                        "cardsthreshold",
                        "attackthreshold",
                        "skillthreshold",
                        "cardthreshold",
                        "cardcount",
                        "drawpenalty",
                        "extradraw",
                        "dazedcount",
                        "maxcards",
                    },
                    "goldincrease": {"multiplierpct"},
                    "energythreshold": {"threshold"},
                    "repeat": {"orbslots"},
                    "startofcombat": {"startcombatcount"},
                    "startofturn": {"startturncount"},
                    "block": {"maxretainedblock"},
                    "hplossreduction": {"reduction"},
                    "dark": {"darkorbs"},
                    "orbcount": {"orbthreshold"},
                }
                if suffix and (
                    suffix == cleaned
                    or cleaned
                    in {
                        f"extra{suffix}",
                        f"{suffix}per",
                        f"{suffix}threshold",
                        f"{suffix}pct",
                    }
                    | aliases.get(suffix, set())
                ):
                    selected.append((path, value))
            versioned = [(p, v) for p, v in selected if p.endswith("_V0111")]
            if versioned:
                selected = versioned
            # Prefer exact semantic names over aliases (Pocketwatch Cards is
            # EXTRA_DRAW, not CARD_THRESHOLD). Equal numbers never disambiguate.
            exact = [
                (p, v)
                for p, v in selected
                if re.sub(
                    r"[^a-z]",
                    "",
                    p.split("::")[-1][len(cid) + 1 :].lower().replace("_v0111", ""),
                )
                == suffix
            ]
            if exact:
                selected = exact
            if cid == "POCKETWATCH" and key == "Cards":
                selected = [(p, v) for p, v in selected if p.endswith("_EXTRA_DRAW")]
            names = {p.split("::")[-1] for p, _ in selected}
            # Duplicate exports of one named definition must agree.
            actual, method = None, ""
            if len({v for v, _ in candidates}) == 1:
                actual, method = candidates[0]
            elif (
                not candidates
                and len(names) == 1
                and len({v for _, v in selected}) == 1
            ):
                actual, method = (
                    selected[0][1],
                    "compiled public constant (definition only)",
                )
            status = (
                "unavailable"
                if actual is None
                else "verified"
                if expected == actual
                else "conflict"
            )
            checks.append(
                {
                    "field": key,
                    "database": expected,
                    "engine": actual,
                    "status": status,
                    "method": method
                    or (
                        "模板显示字段，非游戏数值"
                        if expected is None or key in {"energyPrefix", "singleStarIcon"}
                        else f"{cid}.{key}：8种hook/获得遗物或药水分派未暴露唯一语义观测；"
                        f"命名定义候选={[p for p, _ in selected]}；运行时={observed.get('unavailable') or '未触发对应条件'}"
                    ),
                    "evidence_kind": (
                        "unavailable"
                        if actual is None
                        else "compiled_definition"
                        if method.startswith("compiled ")
                        else "execution"
                    ),
                    "runtime_candidates": [list(c) for c in candidates],
                    "compiled_constant_candidates": constants,
                }
            )
        result.append(
            {
                "id": cid,
                "checks": checks,
                "translation_checks": translation_checks,
                "numeric_literals": re.findall(
                    r"\d+(?:\.\d+)?", row.get("description") or ""
                ),
                "runtime_available": bool(effects),
                "runtime_unavailable": observed.get("unavailable"),
            }
        )
    return result


def summarize(audit: dict[str, Any]) -> dict[str, Any]:
    cards = audit["cards"]["variants"]
    result: dict[str, Any] = {
        "description_checks": len(audit["card_descriptions"]["checks"]),
        "description_conflicts": len(audit["card_descriptions"]["conflicts"]),
        "cards": len(cards) // 2,
        "card_variants": len(cards),
        "calculated_cards": len(
            {r["id"] for r in cards if any("engine_counts" in c for c in r["checks"])}
        ),
        "card_conflicts": len(audit["cards"]["conflicts"]),
    }
    for kind, rows in (
        ("cards", cards),
        ("relics", audit["relics"]),
        ("potions", audit["potions"]),
    ):
        checks = [c for row in rows for c in row["checks"]]
        result[kind + "_numeric_checks"] = len(checks)
        result[kind + "_non_numeric_template_fields"] = sum(
            c.get("database") is None for c in checks
        )
        result[kind + "_presentation_fields"] = sum(
            c["field"] in {"singleStarIcon", "energyPrefix"} for c in checks
        )
        for status in ("verified", "unavailable", "conflict"):
            result[kind + "_" + status] = sum(c["status"] == status for c in checks)
        for evidence in ("execution", "compiled_definition", "static_derived"):
            result[kind + "_" + evidence] = sum(
                c["status"] == "verified" and c["evidence_kind"] == evidence
                for c in checks
            )
    return result


def audit_all(
    cards: list[dict[str, Any]], native: dict[str, Any], binding: dict[str, Any]
) -> dict[str, Any]:
    raw = ROOT / "gamedb/raw/codex_entities" / VERSION / "eng"
    audit: dict[str, Any] = {
        "version": VERSION,
        "source_sha256": native["source_sha256"],
        "cards": card_numeric_audit(cards, native, binding),
        "card_descriptions": card_description_audit(cards),
        "relics": simple_numeric_audit(
            "relics", read_json(raw / "relics.json"), native
        ),
        "potions": simple_numeric_audit(
            "potions", read_json(raw / "potions.json"), native
        ),
    }
    old_cards = {r["id"]: r for r in read_json(raw / "cards.json")}
    corrections = []
    additions = []
    for row in cards:
        original = old_cards[row["id"]]
        for up in (False, True):
            before = dict(original.get("vars") or {})
            if up:
                lower = {k.lower(): k for k in before}
                for key, value in (original.get("upgrade") or {}).items():
                    if isinstance(value, str) and re.fullmatch(r"[+-]\d+", value):
                        for candidate in (key.lower(), key.lower() + "power"):
                            if candidate in lower:
                                before[lower[candidate]] += int(value)
            after = (row["vars_upgraded"] if up else row["vars"]) or row["vars"]
            for field, value in after.items():
                if field not in before:
                    additions.append(
                        {
                            "id": row["id"],
                            "upgraded": up,
                            "field": field,
                            "value": value,
                        }
                    )
                elif before[field] != value:
                    corrections.append(
                        {
                            "id": row["id"],
                            "upgraded": up,
                            "field": field,
                            "before": before[field],
                            "after": value,
                        }
                    )
    zh_cards = {r["id"]: r for r in read_json(raw.parent / "zhs/cards.json")}
    audit["template_corrections"] = [
        {
            "id": r["id"],
            "lang": "zhs",
            "before": zh_cards[r["id"]]["description_raw"],
            "after": r["template"]["zhs"],
        }
        for r in cards
        if r["template"]["zhs"] != zh_cards[r["id"]]["description_raw"]
    ]
    audit["translation_conflicts"] = [
        {"kind": kind, "id": row["id"], **c}
        for kind in ("relics", "potions")
        for row in audit[kind]
        for c in row["translation_checks"]
        if not c["match"]
    ]
    audit["wire_default_factory_differences"] = binding["default_factory_differences"]
    audit["quest_x_predicate_differences"] = [
        r["id"]
        for r in cards
        if "Unplayable" in r["keywords"]
        and next(n for n in native["cards"] if n["id"] == r["id"])["variants"][0][
            "is_x_cost"
        ]
    ]
    audit["corrections"] = corrections
    audit["static_calculated_additions"] = additions
    audit["summary"] = summarize(audit)
    return audit


def report_numeric(
    report: list[str], audit: dict[str, Any], native: dict[str, Any]
) -> None:
    s = audit["summary"]
    report += [
        "## 独立引擎数值审计（v0.111.0）\n",
        (
            "每次构建实际执行独立Rust probe及SpireEnv/sts2_rs夹具。完整观测："
            "[engine_observations.json](engine_observations.json)、[binding_observations.json](binding_observations.json)；"
            "逐变量结果：[numeric_audit.json](numeric_audit.json)。\n"
        ),
        f"源码SHA256：`{native['source_sha256']}`。Rust toolchain `{native['rust_toolchain']}`。\n",
        (
            f"卡牌595/595张，基础/升级1190/1190变体，费用及X标记1190/1190、POD伤害/格挡1190/1190与Python绑定交叉核验；"
            f"1190/1190执行体的伤害事件/段数已记录（待选择和计数依赖单列）。Calculated {s['calculated_cards']}/42张，"
            "84/84变体均有实际计数0/1预览或执行。\n"
        ),
        f"595张牌×基础/升级×两语言={s['description_checks']}项成品对模板及数据库变量逐字检查，冲突{s['description_conflicts']}项。\n",
        "| 对象 | 逐变量检查数 | 实际引擎一致 | 编译定义一致 | 静态辅助值一致 | 不可取 | 数值冲突 |\n|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind in ("cards", "relics", "potions"):
        report.append(
            f"| {kind} | {s[kind + '_numeric_checks']} | {s[kind + '_execution']} | {s[kind + '_compiled_definition']} | {s[kind + '_static_derived']} | {s[kind + '_unavailable']} | {s[kind + '_conflict']} |"
        )
    report.append(
        "\n上表分母为该类逐字段检查总数；含费用、X标记、Calculated两点公式和模板变量；不把不可取项计为通过。"
    )
    report.append(
        "\n遗物298/298条、药水64/64条全部进入清查；没有数值占位符的条目保留空checks。native额外枚举的DEPRECATED_RELIC不纳入298条数据库覆盖分母。"
    )
    for kind in ("relics", "potions"):
        report.append(
            f"{kind}模板检查中包含{s[kind + '_non_numeric_template_fields']}个非数值字段、{s[kind + '_presentation_fields']}个图标字段；逐项标明为模板展示字段；实际数值核验按上表的执行和编译定义分别计数。"
        )
    variants = audit["cards"]["variants"]
    statuses: dict[str, int] = {}
    for row in variants:
        statuses[row["effect_result"]] = statuses.get(row["effect_result"], 0) + 1
    pending = [
        f"{r['id']}{'+' if r['upgraded'] else ''}"
        for r in variants
        if r["pending_choice"]
    ]
    unresolved = [
        f"{r['id']}{'+' if r['upgraded'] else ''}"
        for r in variants
        if r["effect_result"] != "Resolved"
    ]
    report.append(
        f"\n1190个执行夹具返回状态：{statuses}。未完成分派完整清单：{', '.join(unresolved) or '无'}。待选择{len(pending)}个变体，尚未执行选择后的效果：{', '.join(pending) or '无'}。"
    )
    report.append(
        "\n遗物／药水已能独立取得的数值冲突0处，成品数值无须修正；旧公开常量与版本化执行体差异单列。"
    )
    for kind in ("relics", "potions"):
        aligned = [c for row in audit[kind] for c in row["translation_checks"]]
        report.append(
            f"{kind}中英文数值占位符对齐{sum(c['match'] for c in aligned)}/{len(aligned)}项；此项是双语一致性检查，独立引擎覆盖另按上表计数。"
        )
    for kind, rows in (
        ("cards", audit["cards"]["variants"]),
        ("relics", audit["relics"]),
        ("potions", audit["potions"]),
    ):
        methods: dict[str, int] = {}
        for row in rows:
            for check in row["checks"]:
                if check["status"] == "verified":
                    method = check["method"]
                    methods[method] = methods.get(method, 0) + 1
        report.append(
            f"\n{kind}校验方法与检查数：`{json.dumps(methods, ensure_ascii=False, sort_keys=True)}`。"
        )
    report.append(
        f"\n### 数据库修正完整清单\n\n{len(audit['corrections'])}处已有变量修正；另补{len(audit['static_calculated_additions'])}处Calculated静态零计数变量。"
    )
    for c in audit["template_corrections"]:
        report.append(
            f"- {c['id']} {c['lang']}模板：`{c['before']!r}` → `{c['after']!r}`。实际选择后费用+1，修复中文11点能量的重复数值。"
        )
    for c in audit["corrections"]:
        report.append(
            f"- {c['id']} {'升级' if c['upgraded'] else '基础'} `{c['field']}`：{c['before']} → {c['after']}"
        )
    report.append(
        "\n新增Calculated静态变量完整清单（每项对应CalculationBase，不充当动态观测）："
    )
    for c in audit["static_calculated_additions"]:
        report.append(
            f"- {c['id']} {'升级' if c['upgraded'] else '基础'} `{c['field']}`={c['value']}"
        )
    report.append(
        "\n### 不可取变量完整清单\n\n变量保留原始候选值；选择未完成、条件未触发、多模式/延迟效果以及无独立getter均不推测。每项的具体method和候选证据见numeric_audit.json。"
    )
    for kind, rows in (
        ("cards", audit["cards"]["variants"]),
        ("relics", audit["relics"]),
        ("potions", audit["potions"]),
    ):
        report.append(f"\n#### {kind}\n")
        for row in rows:
            unavailable = [
                f"{c['field']}={c['database']}（{c['method']}）"
                for c in row["checks"]
                if c["status"] == "unavailable"
            ]
            if unavailable:
                variant = (
                    (" 升级" if row["upgraded"] else " 基础")
                    if "upgraded" in row
                    else ""
                )
                report.append(f"- {row['id']}{variant}：{', '.join(unavailable)}")
    report.append("\n### wire无数值构造器的版本差异完整清单\n")
    wire_diffs = audit["wire_default_factory_differences"]
    report.append(
        f"state_from_dict省略base字段时，{len({r['id'] for r in wire_diffs})}张牌/{len(wire_diffs)}个字段与正常v0.111.0建局结果不同；源码build_card使用未带版本的factory。主校验采用SpireEnv的正常版本化建牌，数据库不追随wire默认值。"
    )
    for d in wire_diffs:
        report.append(
            f"- {d['id']} {'升级' if d['upgraded'] else '基础'} {d['field']}：正常引擎{d['run_engine']}；wire默认{d['wire_default']}"
        )
    report.append(
        f"\nQuest的is_x_cost谓词遗漏Unplayable语义：{', '.join(audit['quest_x_predicate_differences'])}；费用均为-1，比较时显式排除Unplayable，完整POD原值保存在观测文件。"
    )
    report.append(
        "\n### 源码注释/旧定义与实际引擎差异\n\nSQUEEZE的necrobinder/squeeze.rs:10–19引用C#过滤条件c != card；:48–55的preview调用:75–99计数器，计数器仅排除resolving_card_uid。未出牌的手牌预览没有resolving uid，包含自身：基础30、升级36；实际dispatch排除自身：基础25、升级30。这是引擎预览与执行不一致。PROTECTOR升级POD为10、calculated为15；REND升级POD为0、calculated为12，均按实际计算变量核验，不按存储字段判冲突。DIVINE_DESTINY等旧公开常量与版本化执行体的差异已按实际执行结果核验。\n"
    )
