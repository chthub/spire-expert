"""发布版 CPU 回归：使用合成输入，不导入游戏引擎。"""

import ast
import json
from pathlib import Path

import pytest

from release_config import path
from release_tools.scan import PATTERNS, normalized_hash

ROOT = Path(__file__).resolve().parents[1]


def test_relative_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("STS2_UNIT_INPUT", str(tmp_path))
    assert path("unit_input", "data/synthetic") == tmp_path


def test_default_path_is_project_relative(monkeypatch):
    monkeypatch.delenv("STS2_UNIT_INPUT", raising=False)
    assert path("unit_input", "data/synthetic") == ROOT / "data/synthetic"


def test_code_hash_ignores_spacing():
    line = "return " + "synthetic_identifier_" * 5 + ";"
    assert normalized_hash(line) == normalized_hash("  " + line + "  ")
    assert normalized_hash("short") is None


@pytest.mark.parametrize("value", ["synthetic text", "http://127.0.0.1:8000/v1", "OPENAI_API_KEY", "data/local.json"])
def test_safe_values(value):
    assert not any(pattern.search(value) for pattern in PATTERNS.values())


def test_source_manifest_has_no_private_roots():
    rows = json.loads((ROOT / "manifests/sources.json").read_text())
    assert rows
    assert all(not row["source_path"].startswith("/") for row in rows)
    assert all(len(row["source_sha256"]) == 64 for row in rows)


def test_published_python_syntax():
    import subprocess

    names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT).decode().splitlines()
    for name in names:
        if name.endswith(".py"):
            ast.parse((ROOT / name).read_text(), filename=name)


def test_strategic_tool_schema():
    from sim.strategic_tools import TOOLS

    assert len(TOOLS) == 8
    names = [item["function"]["name"] for item in TOOLS]
    assert len(set(names)) == 8
    assert json.loads(json.dumps(TOOLS, ensure_ascii=False)) == TOOLS


def test_in_combat_six_tool_names():
    tree = ast.parse((ROOT / "scripts/combat_turn_preview.py").read_text())
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "TOOLS" for target in node.targets))
    assert isinstance(assignment.value, ast.List)
    assert all(isinstance(call, ast.Call) for call in assignment.value.elts)
    names = [ast.literal_eval(call.args[0]) for call in assignment.value.elts if isinstance(call, ast.Call)]
    from harness.tool_schema import TOOLS

    assert names == ["出牌", "药水", "选择", "结束回合", "查看", "百科"]
    assert [schema["function"]["name"] for schema in TOOLS] == names
    assert json.loads(json.dumps(TOOLS, ensure_ascii=False)) == TOOLS
