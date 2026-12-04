"""原生发布工具的合成输入回归；游戏编译与实局验收另记报告。"""

import json
from pathlib import Path

import pytest

from release_tools.native_smoke import play

ROOT = Path(__file__).resolve().parents[1]


class FakeHost:
    def __init__(self, states):
        self.states = iter(states)
        self.requests = []

    def request(self, request):
        self.requests.append(request)
        return b"synthetic"

    def json(self, operation):
        assert operation == "state"
        return next(self.states)


def test_native_smoke_requires_terminal_state():
    host = FakeHost([{"over": False, "choices": [0, 1]}, {"over": True, "won": False, "decision": "GameOver"}])
    result = play(host, "SYNTHETIC", "IRONCLAD", 0, 10)
    assert result == {"complete": True, "steps": 1, "executor": "native-random", "won": False, "decision": "GameOver"}
    assert host.requests[1]["op"] == "step"
    assert 0 <= host.requests[1]["action"] < 2


def test_native_smoke_rejects_missing_actions():
    with pytest.raises(RuntimeError, match="没有合法动作"):
        play(FakeHost([{"over": False, "choices": [], "decision": "Stuck"}]), "SYNTHETIC", "IRONCLAD", 0, 10)


def test_native_smoke_does_not_mark_budget_cut_as_complete():
    with pytest.raises(RuntimeError, match="达到步数上限"):
        play(FakeHost([{"over": False, "choices": [0]}]), "SYNTHETIC", "IRONCLAD", 0, 0)


def test_csharp_parser_covers_method_local_and_expression_property(tmp_path):
    pytest.importorskip("tree_sitter_c_sharp")
    from release_tools.native_audit import parse_file

    source = tmp_path / "Synthetic.cs"
    source.write_text("class Synthetic { int Value => 2; int M(int x) { int Local(int y) => y + 1; return Local(x); } }")
    result = parse_file(("synthetic", tmp_path, source))
    assert not result["parse_error"]
    assert {method["method"] for method in result["methods"]} == {"Synthetic.Value.get", "Synthetic.M", "Synthetic.M.Local"}


def test_similarity_full_search_finds_identical_reference(tmp_path):
    pytest.importorskip("rapidfuzz")
    pytest.importorskip("tree_sitter_c_sharp")
    from release_tools.native_audit import compare, parse_file

    source = tmp_path / "Synthetic.cs"
    source.write_text("class Synthetic { int M(int x) { return x + 2; } }")
    method = parse_file(("synthetic", tmp_path, source))["methods"][0]
    result = compare([method], [method])[0]
    assert result["identifiers"]["score"] == 100
    assert result["statements"]["score"] == 100
    assert result["normalized_statements"]["score"] == 100
    assert result["normalized_statements"]["query_tokens"] == 1
    assert result["identifiers"]["exact_body"]


def test_interpolation_retains_code_identifiers(tmp_path):
    pytest.importorskip("tree_sitter_c_sharp")
    from release_tools.native_audit import parse_file

    source = tmp_path / "Synthetic.cs"
    source.write_text('class Synthetic { string Label(int x) { return $"hello{x}"; } }')
    method = parse_file(("synthetic", tmp_path, source))["methods"][0]
    assert "x" in method["identifiers"]
    assert len(method["normalized_statements"]) == 1


def test_migrated_native_files_exist_and_codex_is_excluded():
    files = json.loads((ROOT / "manifests/native-files.json").read_text())
    assert all((ROOT / row["path"]).is_file() for row in files)
    assert not (ROOT / "gamedb/fetch_codex_entities.py").exists()
    assert not (ROOT / "gamedb/fetch_codex_loc.py").exists()


def test_upstream_patch_is_small_and_contains_no_map_algorithm():
    config = json.loads((ROOT / "configs/native-upstream.json").read_text())
    assert config["commit"] == "800db3039162647bf0ad13ed379f155cc5806f5f"
    patch = (ROOT / config["patch"]).read_text()
    assert "MapGenPatch.cs" not in patch
    assert "OverlappingSegment" not in patch
    assert len(config["patched_files"]) == 5
