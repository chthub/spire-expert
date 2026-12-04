"""自动绘图与命令行必须使用编码器的同一公开地图和标签。"""
from __future__ import annotations

import copy
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

from sim.map_candidates import generate_route_candidates
from sim.map_preview import main
from sim.map_view import load_public_map
from sim.mapdraw import map_dot, write_map_diagram
from sim.mapfmt import PublicMap, PublicNode, encode_map, map_from_snapshot, room_label

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "log/JSON预览/03_密林地图.json"
RAW_SOURCE = SOURCE.with_suffix(".map.json")


@pytest.fixture
def graph():
    # 人工结构测试，不是游戏生成器快照，不用于训练。
    positions = [(3, 0), (2, 1), (4, 1), (3, 2)]
    children = [(positions[1], positions[2]), (positions[3],), (positions[3],), ()]
    kinds = ["Ancient", "Treasure", "Treasure", "Boss"]
    nodes = {p: PublicNode(p, k, cs, visited=i == 0, current=i == 0)
             for i, (p, k, cs) in enumerate(zip(positions, kinds, children))}
    return PublicMap(nodes, current=(3, 0), name="结构测试", boss_names={(3, 2): "公开首领"})


def test_dot_keeps_positions_edges_and_common_labels(graph):
    dot = map_dot(graph, aliases={(3, 0): "当前", (3, 2): "AD"},
                  chests={(2, 1): "宝1", (4, 1): "宝2"})
    assert len(re.findall(r"^n_\d+_\d+ \[", dot, re.MULTILINE)) == 4
    assert len(re.findall(r"^n_\d+_\d+ -> n_\d+_\d+;", dot, re.MULTILINE)) == 4
    assert 'pos="200,78!"' in dot
    assert 'label="宝(2,1)"' in dot
    assert 'label="AD\\n首领(3,2)\\n公开首领"' in dot
    assert 'label="当前\\n先古(3,0)"' in dot
    assert not re.search(r"[宝火]\d+", dot)
    assert "separator_left -> separator_right" in dot
    assert 'shape=plaintext, style=""' in dot
    assert dot == map_dot(graph, aliases={(3, 0): "当前", (3, 2): "AD"},
                          chests={(2, 1): "宝1", (4, 1): "宝2"})


def test_final_campfire_coordinates_are_shared_with_the_text(graph):
    for p in ((2, 1), (4, 1)):
        old = graph.nodes[p]
        graph.nodes[p] = PublicNode(p, "RestSite", old.children)
    dot = map_dot(graph, aliases={(2, 1): "火1", (4, 1): "火2"},
                  final_campfires={(2, 1): "火1", (4, 1): "火2"})
    encoded = encode_map(graph)
    for p in ((2, 1), (4, 1)):
        label = room_label("RestSite", p)
        assert f'label="{label}"' in dot
        assert label in encoded.text
    assert not re.search(r"火\d+", dot)
    assert "separator_left -> separator_right" not in dot


def test_dot_escapes_text_and_does_not_expand_unknown(graph):
    graph.name = '地图"; injected -> node; "'
    graph.boss_names[(3, 2)] = '首领"<>&\\名称'
    dot = map_dot(graph)
    assert '地图\\"; injected -> node; \\"' in dot
    assert 'label="首领(3,2)\\n首领\\"<>&\\\\名称"' in dot
    assert "未知事件结果" not in dot


def test_flight_budget_is_explicit_and_not_drawn_as_unlimited_edges(graph):
    graph.flight_charges_left = 2
    dot = map_dot(graph)
    assert "飞鞋剩余2次，仅可飞到下一层" in dot
    assert len(re.findall(r"^n_\d+_\d+ -> n_\d+_\d+;", dot, re.MULTILINE)) == 4


def test_dot_rejects_dangling_edges_and_labels(graph):
    with pytest.raises(ValueError, match="不存在"):
        map_dot(graph, aliases={(6, 6): "不存在"})
    graph.nodes[(3, 2)] = PublicNode((3, 2), "Boss", ((3, 3),))
    with pytest.raises(ValueError, match="悬空"):
        map_dot(graph)
    with pytest.raises(ValueError, match="空地图"):
        map_dot(PublicMap({}))


def test_dot_without_images_does_not_require_graphviz(graph, tmp_path, monkeypatch):
    monkeypatch.setattr("sim.mapdraw.shutil.which", lambda _: None)
    result = write_map_diagram(graph, tmp_path / "含 空格/测试", formats=())
    assert result.dot.is_file()
    assert result.png is result.svg is None
    with pytest.raises(RuntimeError, match="Graphviz"):
        write_map_diagram(graph, tmp_path / "图片")
    with pytest.raises(ValueError, match="只支持"):
        write_map_diagram(graph, tmp_path / "图片", formats=("pdf",))


def test_graphviz_failure_is_not_silenced(graph, tmp_path, monkeypatch):
    monkeypatch.setattr("sim.mapdraw.shutil.which", lambda _: "/mock/neato")
    calls = []

    def failed(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=1, stderr="测试排版失败")

    monkeypatch.setattr("sim.mapdraw.subprocess.run", failed)
    with pytest.raises(RuntimeError, match="测试排版失败"):
        write_map_diagram(graph, tmp_path / "含 空格", formats=("svg",))
    assert calls[0][0][0:3] == ["/mock/neato", "-n2", "-Tsvg"]
    assert "shell" not in calls[0][1]


@pytest.mark.skipif(shutil.which("neato") is None, reason="系统未安装 Graphviz")
def test_real_graphviz_outputs_svg_and_png(graph, tmp_path):
    result = write_map_diagram(graph, tmp_path / "自动地图", chests={(2, 1): "宝1", (4, 1): "宝2"})
    assert result.png is not None and result.svg is not None
    assert result.png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    root = ET.parse(result.svg).getroot()
    ns = {"s": "http://www.w3.org/2000/svg"}
    ids = [title.text or "" for g in root.findall('.//s:g[@class="node"]', ns)
           if (title := g.find("s:title", ns)) is not None]
    assert len([n for n in ids if re.fullmatch(r"n_\d+_\d+", n)]) == 4
    edges = [title.text or "" for g in root.findall('.//s:g[@class="edge"]', ns)
             if (title := g.find("s:title", ns)) is not None]
    assert len([e for e in edges if re.fullmatch(r"n_\d+_\d+->n_\d+_\d+", e)]) == 4


def test_preview_and_diagram_share_whitelisted_input_without_mutation():
    snapshot = json.loads(RAW_SOURCE.read_text())
    snapshot["种子"] = "隐藏种子哨兵"
    snapshot["随机数游标"] = "隐藏游标哨兵"
    raw = snapshot["地图"]["可达路线"]
    next(n for n in raw if n["类型"] == "未知")["真实房间"] = "隐藏事件哨兵"
    original = copy.deepcopy(snapshot)
    public = map_from_snapshot(snapshot)
    encoded = encode_map(public)
    dot = map_dot(public, aliases=encoded.aliases, chests=encoded.chests)
    candidates = generate_route_candidates(public, aliases=encoded.aliases, chests=encoded.chests,
                                           final_campfires=encoded.final_campfires)
    assert snapshot == original
    for sentinel in ("隐藏种子哨兵", "隐藏游标哨兵", "隐藏事件哨兵"):
        assert sentinel not in encoded.text and sentinel not in dot
        assert sentinel not in candidates.text and sentinel not in candidates.bindings_text
    assert len(re.findall(r"^n_\d+_\d+ -> n_\d+_\d+;", dot, re.MULTILINE)) == 72
    for p, node in public.nodes.items():
        label = room_label(node.kind, p)
        assert label in encoded.text and label in dot
    assert not re.search(r"[宝火]\d+", encoded.text + dot)


def test_cli_existing_snapshot_has_reusable_outputs(tmp_path, capsys):
    prefix = tmp_path / "含 空格/真实地图"
    assert main(["--input", str(SOURCE), "--output-prefix", str(prefix), "--no-images"]) == 0
    text = prefix.with_suffix(".txt").read_text()
    assert "前半程" in text and "后半程" in text
    assert "宝(0,9)" in text and "宝(6,9)" in text
    # 候选头部的“篝火4”是统计数，只有裸露的宝/火序号属于旧房间标识。
    assert not re.search(r"(?<!篝)[宝火]\d+", text)
    assert "种子" not in text and str(SOURCE) not in text
    assert "坐标映射" not in text and "别名坐标" not in text
    bindings = prefix.with_suffix(".bindings.txt").read_text()
    assert "仅审计，不作为模型输入" in bindings and "坐标映射" in bindings
    assert prefix.with_suffix(".dot").is_file()
    routes = prefix.with_suffix(".routes.txt").read_text()
    assert text.endswith(routes)
    assert "候选" in routes
    original = encode_map(load_public_map(SOURCE))
    assert text.startswith(original.text.rstrip() + "\n")
    assert original.text.strip() not in routes
    output = capsys.readouterr().out
    assert "括号深度" in output and "篝火路线候选：7组" in output
    assert "飞行0至0次" not in text and "飞鞋剩余0" not in text


def test_cli_candidate_limit_and_disable_removes_stale_sidecar(tmp_path, capsys):
    prefix = tmp_path / "候选数量"
    common = ["--input", str(SOURCE), "--output-prefix", str(prefix), "--no-images"]
    assert main([*common, "--route-candidates", "3"]) == 0
    assert "篝火路线候选：3组" in capsys.readouterr().out
    assert prefix.with_suffix(".routes.txt").is_file()
    assert main([*common, "--route-candidates", "0"]) == 0
    assert not prefix.with_suffix(".routes.txt").exists()
    native = encode_map(load_public_map(SOURCE))
    assert prefix.with_suffix(".txt").read_text() == native.text
    for k in ("-1", "11"):
        with pytest.raises(SystemExit) as exc:
            main([*common, "--route-candidates", k])
        assert exc.value.code == 2


def test_cli_true_neow_start(tmp_path, capsys):
    prefix = tmp_path / "真实开局"
    assert main(["--seed", "0", "--output-prefix", str(prefix), "--no-images"]) == 0
    assert "密林" in prefix.with_suffix(".txt").read_text()
    assert "先古开局未跳过" in capsys.readouterr().out


def test_cli_rejects_combat_only_map_and_wrong_version(tmp_path):
    snapshot = json.loads(RAW_SOURCE.read_text())
    snapshot["地图"].pop("可达路线")
    source = tmp_path / "无图.json"
    source.write_text(json.dumps(snapshot, ensure_ascii=False))
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(source), "--no-images", "--output-prefix", str(tmp_path / "不应输出")])
    assert exc.value.code == 2
    snapshot["游戏版本"] = "v0.107.1"
    source.write_text(json.dumps(snapshot))
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(source), "--no-images"])
    assert exc.value.code == 2
