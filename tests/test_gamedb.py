"""文本模板渲染与游戏数据库的测试。"""

import hashlib
import json
import re
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest
import sts2_rs

from gamedb.build import card_ctx, upgraded_vars
from gamedb.numeric_audit import (
    audit_all,
    binding_observations,
    card_description_audit,
    card_numeric_audit,
    native_observations,
    simple_numeric_audit,
)
from sim.descriptions import Descriptions
from sim.env import GAME_VERSION
from sim.textfmt import render_icu, render_smart, strip_markup

DB = Path(__file__).resolve().parent.parent / "gamedb" / GAME_VERSION


def test_render_smart_basic():
    tpl = "Deal {Damage:diff()} damage.\nApply {VulnerablePower:diff()} [gold]Vulnerable[/gold]."
    assert (
        strip_markup(render_smart(tpl, {"Damage": 8, "VulnerablePower": 2}), "eng")
        == "Deal 8 damage.\nApply 2 Vulnerable."
    )


def test_render_smart_plural_show_energy():
    assert (
        render_smart("Draw {Cards:diff()} {Cards:plural:card|cards}.", {"Cards": 1})
        == "Draw 1 card."
    )
    assert (
        render_smart("Draw {Cards:diff()} {Cards:plural:card|cards}.", {"Cards": 3})
        == "Draw 3 cards."
    )
    assert render_smart("X{IfUpgraded:show:+1}", {"IfUpgraded": True}) == "X+1"
    assert render_smart("X{IfUpgraded:show:+1}", {"IfUpgraded": False}) == "X"
    assert (
        strip_markup(render_smart("获得{Energy:energyIcons()}。", {"Energy": 2}), "zhs")
        == "获得2点能量。"
    )
    assert (
        render_smart("a{InCombat:\n(Hits {N:diff()})|}", {"InCombat": False, "N": 3})
        == "a"
    )


def test_render_icu():
    tpl = "{Amount, plural, =1 {第一张} other {前{Amount}张}}"
    assert render_icu(tpl, {"Amount": 1}) == "第一张"
    assert render_icu(tpl, {"Amount": 3}) == "前3张"
    assert (
        render_icu("{Up, select, true {所有牌} other {一张牌}}", {"Up": True})
        == "所有牌"
    )


@pytest.fixture(scope="module")
def cards():
    return json.loads((DB / "cards.json").read_text(encoding="utf-8"))


def test_cards_all_verified_against_engine(cards):
    assert len(cards) == 595
    assert [c["id"] for c in cards if c["text_status"] != "ok"] == []


def test_cards_have_chinese_and_no_unresolved_vars(cards):
    for c in cards:
        assert c["name"]["zhs"], c["id"]
        for lang in ("zhs", "eng"):
            for text in c["desc"][lang].values():
                assert text is None or "{" not in text, (c["id"], lang, text)


def test_known_cards(cards):
    by = {c["id"]: c for c in cards}
    assert by["BASH"]["name"]["zhs"] == "痛击"
    assert by["BASH"]["desc"]["zhs"] == {
        "base": "造成8点伤害。\n给予2层易伤。",
        "upgraded": "造成10点伤害。\n给予3层易伤。",
    }
    # v0.111.0 的迷雾：2 费，附带虚弱（v0.107.1 是 3 费、没有虚弱）——确认数据库是目标版本
    assert by["HAZE"]["cost"] == 2 and "虚弱" in by["HAZE"]["desc"]["zhs"]["base"]


@pytest.mark.parametrize("kind", ["relics", "potions"])
def test_relics_potions_verified(kind):
    rows = json.loads((DB / f"{kind}.json").read_text(encoding="utf-8"))
    assert all(r["text_status"] == "ok" and r["name"]["zhs"] for r in rows)
    for lang in ("eng", "zhs"):
        source = json.loads(
            (
                DB.parent / "raw/codex_entities" / GAME_VERSION / lang / f"{kind}.json"
            ).read_text()
        )
        by = {r["id"]: r for r in source}
        assert all(
            r["desc"][lang] == strip_markup(by[r["id"]]["description"], lang)
            for r in rows
        )


@pytest.fixture(scope="module")
def engine_audit(cards):
    """实际CPU引擎，不拿静态渲染结果当引擎观测。"""
    ids = [c["id"] for c in cards]
    native = native_observations(ids)
    binding = binding_observations(ids, native)
    return native, binding, audit_all(cards, native, binding)


def _registered_patch_base_hash():
    """还原登记补丁序列涉及的源码，保持数据库的上游数值快照及来源校验。"""
    root = DB.parents[1]
    upstream = root / "third_party/spire-mentor"
    patches = root / "sim/patches"
    names = [
        line.strip()
        for line in (patches / "series").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    # 工作区必须恰为登记补丁序列的某个前缀（含全部应用）；检查本身不改动源码。
    check = subprocess.run(
        ["bash", str(patches / "build_sts2_rs.sh"), "--check"],
        cwd=root, capture_output=True, text=True, check=False,
    )
    assert check.returncode == 0, "上游工作区改动必须与登记补丁序列一致：" + check.stdout + check.stderr
    changed = set()
    added = set()
    for name in names:
        for block in (patches / name).read_text().split("diff --git ")[1:]:
            target = next((line.removeprefix("+++ b/") for line in block.splitlines()
                           if line.startswith("+++ b/")), None)
            if target is not None:
                changed.add(target)
                if "\n--- /dev/null\n" in block:
                    added.add(target)
    probe = root / "gamedb/engine_probe"
    paths = list((upstream / "sts2-rs/crates").glob("sts2-*/src/**/*.rs"))
    paths += list((probe / "src").glob("*.rs")) + [probe / "Cargo.toml", probe / "Cargo.lock"]
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = str(path.relative_to(upstream)) if path.is_relative_to(upstream) else None
        if relative in added:
            continue  # 固定上游提交没有此文件，不能计入来源指纹。
        digest.update(str(path.relative_to(root)).encode())
        contents = (
            subprocess.check_output(["git", "-C", str(upstream), "show", f"HEAD:{relative}"])
            if relative in changed else path.read_bytes()
        )
        digest.update(contents)
    return digest.hexdigest()


def test_live_engine_all_595_base_up_numeric(cards, engine_audit):
    native, binding, audit = engine_audit
    assert native["version"] == binding["version"] == GAME_VERSION
    assert len(native["cards"]) == len(binding["cards"]) == 595
    assert len(audit["cards"]["variants"]) == 1190
    assert audit["cards"]["conflicts"] == []
    for kind in ("cards", "relics", "potions"):
        assert audit["summary"][kind + "_conflict"] == 0
    expected_audit = json.loads((DB / "numeric_audit.json").read_text())
    expected_native = json.loads((DB / "engine_observations.json").read_text())
    expected_binding = json.loads((DB / "binding_observations.json").read_text())
    assert _registered_patch_base_hash() == expected_native["source_sha256"]
    assert audit["source_sha256"] == native["source_sha256"]
    expected_audit["source_sha256"] = native["source_sha256"]
    expected_native["source_sha256"] = native["source_sha256"]
    # 登记补丁改变编译源码 hash；实际安装包必须与磁盘源码一致。
    current_hash = sts2_rs.recompute_src_hash(str(DB.parents[1] / "third_party/spire-mentor/sts2-rs"))
    assert binding["build_info"]["src_hash"] == sts2_rs.src_hash() == current_hash
    # 所有数值、build配置及固定commit继续逐字段比较。
    expected_binding["build_info"]["src_hash"] = current_hash
    assert audit == expected_audit
    assert native == expected_native
    assert binding == expected_binding
    # Cost/stat checks really detect a database-side mutation.
    from copy import deepcopy

    wrong = deepcopy(cards)
    wrong[0]["cost"] += 1
    assert audit_all(wrong, native, binding)["cards"]["conflicts"]


def test_all_42_calculated_have_two_actual_samples(engine_audit):
    native, _, audit = engine_audit
    variants = [
        r
        for r in audit["cards"]["variants"]
        if any("engine_counts" in c for c in r["checks"])
    ]
    assert len(variants) == 84
    assert len({r["id"] for r in variants}) == 42
    for row in variants:
        for check in row["checks"]:
            if "engine_counts" in check:
                assert len(check["engine_counts"]) == 2
                assert all(isinstance(n, int) for n in check["engine_counts"])
        assert all(
            c["status"] == "verified"
            for c in row["checks"]
            if c["field"].endswith(".count0_1")
        )
    by = {r["id"]: r for r in native["cards"]}
    assert by["PROTECTOR"]["variants"][1]["damage"] == 10
    assert by["PROTECTOR"]["variants"][1]["samples"][0]["calculated"] == 15
    assert by["REND"]["variants"][1]["damage"] == 0
    assert by["REND"]["variants"][1]["samples"][0]["calculated"] == 12
    squeeze = by["SQUEEZE"]["variants"][1]
    assert squeeze["samples"][0]["calculated"] == 30
    assert squeeze["samples"][0]["hand_calculated"] == 36
    assert (
        squeeze["effect"]["before"]["enemy_hp"] - squeeze["effect"]["after"]["enemy_hp"]
        == 30
    )


CALCULATED_UPGRADES = {
    "MEMENTO_MORI": 11,
    "DEATH_MARCH": 9,
    "PRECISE_CUT": 16,
    "PROTECTOR": 15,
    "REND": 12,
    "SQUEEZE": 30,
    "UNLEASH": 9,
}


@pytest.mark.parametrize("cid,value", CALCULATED_UPGRADES.items())
@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_actual_descriptions_noncombat_seven_upgrades(cards, cid, value, lang):
    by = {c["id"]: c for c in cards}
    assert by[cid]["vars_upgraded"]["CalculatedDamage"] == value
    rendered = Descriptions(lang).card_data(
        {"id": cid, "upgraded": True}, in_combat=False
    )
    effect = rendered["description"]
    assert str(value) in effect
    assert "静态参考" not in effect and "Static reference" not in effect
    assert " ".join(by[cid]["desc"][lang]["upgraded"].split()) in effect
    if cid == "MEMENTO_MORI":
        assert "5" in effect


def test_all_static_products_are_self_rendered(cards):
    assert card_description_audit(cards)["conflicts"] == []
    assert len(card_description_audit(cards)["checks"]) == 595 * 2 * 2
    for row in cards:
        for lang in ("eng", "zhs"):
            for up in (False, True):
                product = row["desc"][lang]["upgraded" if up else "base"]
                if product is None:
                    continue
                variables = (row["vars_upgraded"] if up else row["vars"]) or row["vars"]
                missing = []
                rendered = render_smart(
                    row["template"][lang], card_ctx(variables, up), missing
                )
                assert missing == [], (row["id"], lang, missing)
                assert strip_markup(rendered, lang) == product


def test_transfigure_chinese_cost_is_one_after_real_choice(cards, engine_audit):
    native, _, audit = engine_audit
    card = next(c for c in cards if c["id"] == "TRANSFIGURE")
    observed = next(c for c in native["cards"] if c["id"] == "TRANSFIGURE")
    for variant in observed["variants"]:
        effect = variant["effect"]
        assert effect["resolved_choice"] is not None
        assert (
            effect["after"]["hand_cost_total"] - effect["before"]["hand_cost_total"]
            == 1
        )
    for product in card["desc"]["zhs"].values():
        assert "增加1点能量" in product and "11点能量" not in product
    assert [r["id"] for r in audit["template_corrections"]] == ["TRANSFIGURE"]


def test_upgrade_synchronizes_power_and_osty_aliases():
    assert upgraded_vars(
        {"AccuracyPower": 4, "Accuracy": 4}, {"accuracypower": "+2"}
    ) == {"AccuracyPower": 6, "Accuracy": 6}
    assert upgraded_vars({"StrengthPower": 2, "Strength": 2}, {"strength": "+1"}) == {
        "StrengthPower": 3,
        "Strength": 3,
    }
    assert upgraded_vars({"OstyDamage": 7, "Damage": 7}, {"ostydamage": "+2"}) == {
        "OstyDamage": 9,
        "Damage": 9,
    }


def test_relic_potion_numeric_census_has_no_silent_pass(engine_audit):
    _, _, audit = engine_audit
    assert len(audit["relics"]) == 298
    assert len(audit["potions"]) == 64
    assert audit["translation_conflicts"] == []
    for kind in ("relics", "potions"):
        for row in audit[kind]:
            for check in row["checks"]:
                assert check["status"] in {"verified", "unavailable"}
                assert check["method"]
                if check["status"] == "unavailable":
                    assert check["engine"] is None
    # A known constructor-version problem is separate from the correct run POD.
    assert any(
        r["id"] == "HAZE" and r["field"] == "base_cost"
        for r in audit["wire_default_factory_differences"]
    )


@pytest.mark.parametrize(
    "kind,cid,old,new",
    [("relics", "ANCHOR", "10", "11"), ("potions", "FIRE_POTION", "20", "21")],
)
def test_actual_relic_potion_execution_rejects_wrong_numbers(
    engine_audit, kind, cid, old, new
):
    native, _, _ = engine_audit
    source = json.loads(
        (
            DB.parent / "raw/codex_entities" / GAME_VERSION / "eng" / f"{kind}.json"
        ).read_text()
    )
    row = next(r for r in source if r["id"] == cid)
    row["description"] = row["description"].replace(old, new)
    audit = simple_numeric_audit(kind, [row], native)
    assert any(c["status"] == "conflict" for c in audit[0]["checks"])


def test_each_verified_card_scalar_mutation_keeps_actual_and_conflicts(
    cards, engine_audit, monkeypatch
):
    import gamedb.numeric_audit as module

    native, binding, audit = engine_audit
    by_id = {c["id"]: c for c in cards}
    raw_path = DB.parent / "raw/codex_entities" / GAME_VERSION / "eng/cards.json"
    original_read = module.read_json
    raw = original_read(raw_path)
    raw_by_id = {c["id"]: c for c in raw}
    monkeypatch.setattr(
        module,
        "read_json",
        lambda path: raw if path == raw_path else original_read(path),
    )
    mutations = 0
    for row in audit["cards"]["variants"]:
        cid, up = row["id"], row["upgraded"]
        for baseline in row["checks"]:
            if baseline["status"] != "verified" or not isinstance(
                baseline["database"], (int, float)
            ):
                continue
            field = baseline["field"]
            wrong = deepcopy(by_id[cid])
            variables = (wrong["vars_upgraded"] if up else wrong["vars"]) or wrong[
                "vars"
            ]
            raw_restore = None
            if field == "cost":
                key = (
                    "upgraded_cost"
                    if up and wrong["upgraded_cost"] is not None
                    else "cost"
                )
                wrong[key] += 97
            elif field == "x_cost":
                wrong[field] = not wrong[field]
            elif field == "hit_count" and "Repeat" not in variables:
                raw_restore = raw_by_id[cid]["hit_count"]
                raw_by_id[cid]["hit_count"] += 97
            else:
                key = "Repeat" if field == "hit_count" else field
                assert key in variables, (cid, up, field)
                variables[key] += 97
            try:
                changed = card_numeric_audit([wrong], native, binding)
            finally:
                if raw_restore is not None:
                    raw_by_id[cid]["hit_count"] = raw_restore
            variant = next(r for r in changed["variants"] if r["upgraded"] == up)
            check = next(c for c in variant["checks"] if c["field"] == field)
            assert check["status"] == "conflict", (cid, up, field, check)
            assert check["engine"] == baseline["engine"], (cid, up, field)
            assert any(
                c["id"] == cid and c["upgraded"] == up and c["field"] == field
                for c in changed["conflicts"]
            )
            mutations += 1
    assert mutations >= 3900


@pytest.mark.parametrize("kind", ["relics", "potions"])
def test_each_verified_simple_scalar_mutation_keeps_actual_and_conflicts(
    engine_audit, kind
):
    native, _, audit = engine_audit
    source = json.loads(
        (
            DB.parent / "raw/codex_entities" / GAME_VERSION / "eng" / f"{kind}.json"
        ).read_text()
    )
    by_id = {r["id"]: r for r in source}
    mutations = 0
    for row in audit[kind]:
        for baseline in row["checks"]:
            if baseline["status"] != "verified" or not isinstance(
                baseline["database"], (int, float)
            ):
                continue
            wrong = deepcopy(by_id[row["id"]])
            field = baseline["field"]
            # Change just this top-level template variable's rendered span,
            # preserving repeated literals, neighboring fields and markup.
            raw = wrong["description_raw"]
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
                        spans.append((start, i + 1, raw[start + 1 : i].split(":")[0]))
            pattern = ""
            prev = 0
            for a, b, _ in spans:
                pattern += re.escape(raw[prev:a]) + "(.*?)"
                prev = b
            match = re.fullmatch(
                pattern + re.escape(raw[prev:]), wrong["description"], re.DOTALL
            )
            assert match is not None, row["id"]
            replacements = []
            for i, (_, _, key) in enumerate(spans):
                if key == field:
                    value = re.sub(
                        r"-?\d+(?:\.\d+)?",
                        str(baseline["database"] + 97),
                        match[i + 1],
                        count=1,
                    )
                    replacements.append((match.start(i + 1), match.end(i + 1), value))
            assert replacements, (row["id"], field)
            for a, b, value in reversed(replacements):
                wrong["description"] = (
                    wrong["description"][:a] + value + wrong["description"][b:]
                )
            changed = simple_numeric_audit(kind, [wrong], native)[0]
            check = next(c for c in changed["checks"] if c["field"] == field)
            assert check["status"] == "conflict", (row["id"], field, check)
            assert check["engine"] == baseline["engine"]
            mutations += 1
    assert mutations == audit["summary"][kind + "_verified"]


def test_every_product_numeric_literal_mutation_conflicts(cards):
    mutations = 0
    for card in cards:
        for lang in ("eng", "zhs"):
            for up in (False, True):
                variant = "upgraded" if up else "base"
                product = card["desc"][lang][variant]
                if product is None:
                    continue
                for match in re.finditer(r"\d+(?:\.\d+)?", product):
                    wrong = deepcopy(card)
                    wrong["desc"][lang][variant] = (
                        product[: match.start()] + "99999" + product[match.end() :]
                    )
                    conflicts = card_description_audit([wrong])["conflicts"]
                    assert any(
                        c["id"] == card["id"]
                        and c["lang"] == lang
                        and c["upgraded"] == up
                        for c in conflicts
                    )
                    mutations += 1
    assert mutations > 2000


def test_cards_semantics_do_not_confuse_draw_generated_delay_or_owner(
    cards, engine_audit
):
    native, binding, _ = engine_audit
    by_id = {c["id"]: c for c in cards}
    for cid, field, actual in [
        ("SHRUG_IT_OFF", "Cards", 1),
        ("BLADE_DANCE", "Cards", 3),
        ("CAPTURE_SPIRIT", "Cards", 3),
        ("BULK_UP", "OrbSlots", 1),
        ("CAPACITOR", "Repeat", 2),
        ("MODDED", "Repeat", 1),
        ("CHAOS", "Repeat", 1),
        ("CATASTROPHE", "Cards", 2),
        ("BOUNCING_FLASK", "Repeat", 3),
        ("BOUNCING_FLASK", "PoisonPower", 3),
        ("FIGHT_ME", "StrengthPower", 3),
    ]:
        wrong = deepcopy(by_id[cid])
        wrong["vars"][field] = 99
        result = card_numeric_audit([wrong], native, binding)
        check = next(c for c in result["variants"][0]["checks"] if c["field"] == field)
        assert check["status"] == "conflict" and check["engine"] == actual
    # FightMe also gives enemy Strength=1. Choosing that owner's value because
    # it equals a mutated db value would silently accept the wrong number.
    wrong = deepcopy(by_id["FIGHT_ME"])
    wrong["vars"]["StrengthPower"] = 1
    result = card_numeric_audit([wrong], native, binding)
    check = next(
        c for c in result["variants"][0]["checks"] if c["field"] == "StrengthPower"
    )
    assert check["status"] == "conflict" and check["engine"] == 3
    wrong = deepcopy(by_id["BOUNCING_FLASK"])
    wrong["vars"]["Repeat"] = 99
    checks = card_numeric_audit([wrong], native, binding)["variants"][0]["checks"]
    assert next(c for c in checks if c["field"] == "Repeat")["status"] == "conflict"
    assert next(c for c in checks if c["field"] == "PoisonPower")["engine"] == 3
    assert (
        next(c for c in checks if c["field"] == "PoisonPower")["status"] == "verified"
    )
    for cid in ("JACKPOT", "CHARGE", "SHADOW_STEP", "DEMESNE"):
        result = card_numeric_audit([by_id[cid]], native, binding)
        check = next(
            c for c in result["variants"][0]["checks"] if c["field"] == "Cards"
        )
        assert check["status"] == "unavailable" and check["method"]


def test_calculated_helpers_have_explicit_static_and_runtime_semantics(engine_audit):
    _, _, audit = engine_audit
    for row in audit["cards"]["variants"]:
        checks = {c["field"]: c for c in row["checks"]}
        if row["id"] in {"RATTLE", "TEAR_ASUNDER"}:
            assert checks["CalculationBase"]["engine"] == 0
            assert checks["CalculatedHits"]["engine"] == 0
            assert checks["CalculatedHits"]["engine_counts"] == [1, 2]
            assert checks["CalculatedHits"]["evidence_kind"] == "static_derived"
        if row["id"] == "SACRIFICE":
            assert checks["CalculationExtra"]["status"] == "unavailable"
            assert checks["CalculatedBlock"]["engine_counts"] == [0, 3]
            assert checks["CalculatedBlock"]["engine"] == 0


def test_compiled_constant_conflict_and_ambiguous_candidates(engine_audit):
    native, _, _ = engine_audit
    raw = json.loads(
        (
            DB.parent / "raw/codex_entities" / GAME_VERSION / "eng/relics.json"
        ).read_text()
    )
    row = deepcopy(next(r for r in raw if r["id"] == "ART_OF_WAR"))
    row["description"] = row["description"].replace("1", "99")
    check = simple_numeric_audit("relics", [row], native)[0]["checks"][0]
    assert check["engine"] == 1 and check["status"] == "conflict"
    assert check["evidence_kind"] == "compiled_definition"
    # Two distinct semantically named runtime observations remain ambiguous,
    # even when one happens to equal the expected value.
    altered = deepcopy(native)
    anchor = next(r for r in altered["relics"] if r["id"] == "ANCHOR")
    extra = deepcopy(
        next(
            s for s in anchor["samples"] if s["after"]["block"] != s["before"]["block"]
        )
    )
    extra["after"]["block"] += 7
    anchor["samples"].append(extra)
    row = next(r for r in raw if r["id"] == "ANCHOR")
    check = simple_numeric_audit("relics", [row], altered)[0]["checks"][0]
    assert check["status"] == "unavailable" and check["engine"] is None


def _rows(name):
    return {r["id"]: r for r in json.loads((DB / f"{name}.json").read_text(encoding="utf-8"))}


def test_game_loc_calibration_fixes():
    """数据库按游戏本体本地化（gamedb/raw/game_loc/v0.111.1）修正的 codex 导出错误。"""
    powers = _rows("powers")
    # 能力静态描述取游戏原文，不再是 codex 以任意层数代入的渲染品。
    assert powers["CALAMITY"]["desc"]["eng"] == "Whenever you play an Attack, add a random Attack into your Hand."
    assert "this creature" not in powers["BURROWED"]["desc"]["zhs"]
    assert powers["CRAB_RAGE"]["desc"]["zhs"].startswith("当有盟友死亡时，这个生物获得6点力量")
    # 临时力量类能力显示来源实体名。
    assert powers["SETUP_STRIKE"]["name"] == {"zhs": "预备打击", "eng": "Setup Strike"}
    assert powers["FLEX_POTION"]["origin"] == {"table": "potions", "id": "FLEX_POTION"}
    monsters = _rows("monsters")
    assert monsters["DECIMILLIPEDE_SEGMENT_FRONT"]["name"]["zhs"] == "残杀千足虫"
    assert monsters["TEST_SUBJECT"]["name"]["zhs"] == "实验体"
    assert monsters["TEST_SUBJECT"]["name_template"]["zhs"] == "实验体 #C{Count}"
    assert monsters["TEST_SUBJECT"]["hp"]["min"] == 100 and monsters["TEST_SUBJECT"]["hp"]["min_ascension"] == 111
    queen = {m["id"]: m for m in monsters["QUEEN"]["moves"]}
    assert queen["PUPPET_STRINGS"]["title_kind"] == "无标题" and queen["PUPPET_STRINGS"]["name"]["zhs"] == ""
    assert queen["YOU_ARE_MINE"]["bestiary_visible"] and not queen["EXECUTION"]["bestiary_visible"]
    events = _rows("events")
    lantern = next(p for p in events["THE_LANTERN_KEY"]["zhs"]["pages"] if p["id"] == "DONE")
    assert lantern["options"] is None and lantern["description"]
    assert _rows("encounters")["BATTLEWORN_DUMMY_EVENT_ENCOUNTER"]["zhs"]["name"] == "历战假人"
