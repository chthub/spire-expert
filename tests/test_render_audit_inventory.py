"""开发源码调用点清单：AST 提取、clone 真值分类与无模型 CLI。"""

import ast
import json
import subprocess
import sys
from pathlib import Path

from scripts.audit_render_fallbacks import SOURCE_FILES, inventory

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit_render_fallbacks.py"


def make_sources(root, source):
    for index, relative in enumerate(SOURCE_FILES):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source if index == 0 else "# empty fixture\n", encoding="utf-8")


def test_ast_calls_preserve_literals_and_mark_dynamic_without_execution(tmp_path):
    source = '''from sim.render_audit import note_fallback
# note_fallback("comment_only")
text = "note_fallback('string_only')"
note_fallback("literal", entity="cards:BASH", detail="missing value")
note_fallback("variable", entity=f"cards:{missing_key}", detail=raise_if_executed())
note_fallback(category=missing_category, entity=missing_entity)
note_fallback(category="defaults")
other.note_fallback("unrelated_method")
'''
    make_sources(tmp_path, source)
    report = inventory(tmp_path)
    assert json.loads(json.dumps(report, ensure_ascii=False)) == report
    assert set(report["categories"]) == {"literal", "variable", "动态", "defaults"}
    assert report["summary"] == {
        "category_count": 4, "callsite_count": 4,
        "clone_computed_category_count": 0, "clone_computed_callsite_count": 0,
        "static_or_missing_category_count": 4, "static_or_missing_callsite_count": 4,
    }
    literal = report["categories"]["literal"]["sites"][0]
    assert literal["entity"] == "cards:BASH" and literal["detail"] == "missing value"
    assert "entity_expression" not in literal and "detail_expression" not in literal
    assert literal["source"] == {"path": SOURCE_FILES[0], "line": 4, "column": 1,
                                  "end_line": 4, "end_column": len(source.splitlines()[3]) + 1}
    dynamic = report["categories"]["variable"]["sites"][0]
    assert dynamic["entity"] == dynamic["detail"] == "动态"
    assert "missing_key" in dynamic["entity_expression"]
    assert dynamic["detail_expression"] == "raise_if_executed()"
    category = report["categories"]["动态"]["sites"][0]
    assert category["category_expression"] == "missing_category"
    assert category["entity_expression"] == "missing_entity" and category["detail"] == ""
    defaults = report["categories"]["defaults"]["sites"][0]
    assert defaults["entity"] == defaults["detail"] == ""


def test_import_aliases_and_repeated_category_keep_every_source_location(tmp_path):
    make_sources(tmp_path, '''from sim.render_audit import note_fallback as note
import sim.render_audit as audit
import sim.render_audit
from sim import render_audit as other_audit
note("repeated")
audit.note_fallback("repeated")
sim.render_audit.note_fallback("repeated")
other_audit.note_fallback("repeated")
''')
    report = inventory(tmp_path)
    sites = report["categories"]["repeated"]["sites"]
    assert [site["source"]["line"] for site in sites] == [5, 6, 7, 8]
    assert report["summary"]["category_count"] == 1
    assert report["summary"]["callsite_count"] == 4


def test_clone_real_values_are_separate_from_static_or_missing(tmp_path):
    make_sources(tmp_path, '''note_fallback("rest_heal_clone", entity="heal")
note_fallback("smith_count_clone", entity="smith")
note_fallback("static_description", entity="cards:BASH")
note_fallback("rest_heal_clone", entity="another heal")
''')
    report = inventory(tmp_path)
    for category in ("rest_heal_clone", "smith_count_clone"):
        group = report["categories"][category]
        assert group["classification"] == "clone_computed"
        assert group["classification_label"] == "已由clone求出真实值的来源"
    assert report["categories"]["static_description"]["classification"] == "static_or_missing"
    assert report["summary"]["clone_computed_category_count"] == 2
    assert report["summary"]["clone_computed_callsite_count"] == 3
    assert report["summary"]["static_or_missing_category_count"] == 1
    assert report["summary"]["static_or_missing_callsite_count"] == 1


def test_repository_inventory_sites_point_to_real_ast_calls():
    report = inventory()
    assert report["files"] == list(SOURCE_FILES)
    assert {"static_description", "intent_damage", "upgrade_preview_static", "act_map"} <= report["categories"].keys()
    for group in report["categories"].values():
        for site in group["sites"]:
            source = site["source"]
            tree = ast.parse((ROOT / source["path"]).read_text(encoding="utf-8"))
            matching = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                        and node.lineno == source["line"] and node.col_offset + 1 == source["column"]]
            assert len(matching) == 1
            assert ast.unparse(matching[0].func) == "note_fallback"
    for category in ("rest_heal_clone", "smith_count_clone"):
        assert report["categories"][category]["classification"] == "clone_computed"
    assert report["summary"]["clone_computed_category_count"] == 2
    assert report["summary"]["category_count"] == (report["summary"]["static_or_missing_category_count"] + 2)


def test_cli_output_and_stdout_are_json(tmp_path):
    output = tmp_path / "nested" / "inventory.json"
    result = subprocess.run([sys.executable, str(SCRIPT), "--output", str(output)], cwd=tmp_path,
                            text=True, capture_output=True, check=True)
    assert result.stdout == result.stderr == ""
    assert json.loads(output.read_text(encoding="utf-8")) == inventory()
    stdout = subprocess.run([sys.executable, str(SCRIPT)], cwd=tmp_path,
                            text=True, capture_output=True, check=True)
    assert json.loads(stdout.stdout) == inventory()


def test_inventory_does_not_import_game_or_model_modules():
    code = '''import json, sys
from scripts.audit_render_fallbacks import inventory
inventory()
forbidden = ("sim", "sts2_rs", "torch", "transformers", "vllm", "openai")
print(json.dumps([name for name in sys.modules if name.split(".")[0] in forbidden]))
'''
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                            text=True, capture_output=True, check=True)
    assert json.loads(result.stdout) == []
