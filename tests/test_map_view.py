"""公开适配器、模型投影及侧车校验；不根据 seed 或紧凑表达式猜坐标。"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from sim.descriptions import Descriptions
from sim.env import SpireEnv
from sim.json_render import JsonRenderer
from sim.json_samples import finish_neow
from sim.map_candidates import generate_route_candidates
from sim.map_view import (
    load_public_map,
    map_presentation,
    public_map_from_env,
    public_map_from_visible,
    public_map_snapshot,
)
from sim.mapfmt import PublicMap, PublicNode, encode_map, map_from_snapshot
from sim.visible_context import visible_context


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def numbers(value):
    if isinstance(value, dict):
        return [n for child in value.values() for n in numbers(child)]
    if isinstance(value, list):
        return [n for child in value for n in numbers(child)]
    return [value] if type(value) in (int, float, bool) else []


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_raw_roundtrip_and_compact_sidecar_loading(tmp_path, lang):
    env = finish_neow(SpireEnv().reset(23))
    graph = public_map_from_env(env, Descriptions(lang))
    raw = public_map_snapshot(graph, lang=lang)
    assert map_from_snapshot(raw) == graph
    path = tmp_path / "map.json"
    write_json(path, raw)
    assert load_public_map(path) == graph
    compact = JsonRenderer(lang).observe(env)
    write_json(path, compact)
    with pytest.raises(ValueError, match="缺少公开地图侧车"):
        load_public_map(path)
    write_json(path.with_suffix(".map.json"), raw)
    assert load_public_map(path) == graph
    with pytest.raises(ValueError, match="完整非战斗可达节点"):
        map_from_snapshot(compact)


@pytest.mark.parametrize(
    "field",
    ["coordinate", "name", "expression", "flights", "version", "boss", "boss_position", "room_kind", "boss_kind"],
)
def test_stale_sidecar_is_rejected(tmp_path, field):
    env = SpireEnv().reset(0)
    graph = public_map_from_env(env)
    snapshot = JsonRenderer().observe(env)
    path = tmp_path / "sample.json"
    source = public_map_snapshot(graph)
    if field == "coordinate":
        snapshot["当前房间"]["位置"] = "先古(4,0)"
    elif field == "name":
        snapshot["地图"]["地图名称"] = "其他地图"
    elif field == "expression":
        snapshot["地图"]["原生路线"][0]["表达式行"][0] += "→?"
    elif field == "flights":
        source["地图"]["飞鞋剩余次数"] = 1
    elif field == "version":
        source["游戏版本"] = "v0.107.1"
    elif field == "boss":
        source["地图"]["本幕最终Boss"][0]["名称"] = "其他首领"
    elif field == "boss_position":
        snapshot["地图"]["本幕最终Boss"][0]["位置"] = "首领(4,16)"
    elif field == "room_kind":
        snapshot["当前房间"]["位置"] = "战(3,0)"
    elif field == "boss_kind":
        snapshot["地图"]["本幕最终Boss"][0]["位置"] = "战(3,16)"
    write_json(path, snapshot)
    write_json(path.with_suffix(".map.json"), source)
    with pytest.raises(ValueError, match="不一致|版本"):
        load_public_map(path)


@pytest.mark.parametrize(
    "filename",
    ["03_密林地图.json", "04_选牌奖励.json", "07_复杂地图_种子23.json"],
)
@pytest.mark.parametrize("tamper", [None, "expression", "room_kind", "edge", "flights"])
def test_stored_legacy_preview_reads_only_with_matching_sidecar(
    tmp_path, filename, tamper
):
    directory = Path(__file__).resolve().parents[1] / "log/JSON预览"
    original = directory / filename
    state = json.loads(original.read_text(encoding="utf-8"))
    source = json.loads(original.with_suffix(".map.json").read_text(encoding="utf-8"))
    expected = map_from_snapshot(source)
    # 使用已存旧表达式作独立真值；只写临时副本，不改历史产物。
    assert load_public_map(original) == expected
    if tamper == "expression":
        state["地图"]["原生路线"][0]["表达式行"][0] += "→?"
    elif tamper == "room_kind":
        node = next(n for n in source["地图"]["可达路线"] if n["类型"] == "普通战斗")
        node["类型"] = "未知"
    elif tamper == "edge":
        node = next(n for n in source["地图"]["可达路线"] if len(n["后续节点"]) > 1)
        node["后续节点"].pop()
    elif tamper == "flights":
        source["地图"]["飞鞋剩余次数"] += 1
    path = tmp_path / filename
    write_json(path, state)
    write_json(path.with_suffix(".map.json"), source)
    if tamper is None:
        assert load_public_map(path) == expected
    else:
        with pytest.raises(ValueError, match="不一致"):
            load_public_map(path)


@pytest.mark.parametrize("kind", ["UnsupportedRoom", None, 0, {"secret": "kind"}])
def test_unknown_engine_kind_is_rejected_without_turning_into_question_mark(kind):
    visible = {"rows": [[{"col": 0, "row": 0, "type": kind, "children": []}]]}
    with pytest.raises(ValueError, match="未知地图房型"):
        public_map_from_visible(visible, {"act_name": "测试"})


def test_public_adapter_is_readonly_and_ignores_unrelated_state():
    env = SpireEnv().reset(0)
    assert env.rm is not None
    before = (
        env.visible_map(),
        env.legal_actions(),
        env.route_plan,
        env.rm.rng_counters(),
    )
    descriptions = Descriptions("zhs")
    visible = env.visible_map()
    assert visible is not None
    context = visible_context(env, descriptions)
    visible["secret"] = "SECRET_RNG"
    for row in visible["rows"]:
        for node in row:
            node["secret"] = "SECRET_ENCOUNTER"
    graph = public_map_from_visible(visible, context)
    assert graph == public_map_from_env(env)
    raw_text = json.dumps(public_map_snapshot(graph), ensure_ascii=False)
    assert "SECRET" not in raw_text
    assert "seed" not in raw_text and "rng" not in raw_text and "牌堆" not in raw_text
    assert before == (
        env.visible_map(),
        env.legal_actions(),
        env.route_plan,
        env.rm.rng_counters(),
    )


def test_battle_adapter_available_without_showing_graph_or_candidates():
    env = finish_neow(SpireEnv().reset(0))
    env.step(env.legal_actions()[0])
    assert env.in_combat and env.rm is not None
    graph = public_map_from_env(env)
    assert graph.current == tuple(env.rm.map_coord())
    assert graph.nodes and encode_map(graph).validate()
    state = JsonRenderer().observe(env)
    for key in ("原生路线", "路线候选", "可达路线", "路线语法"):
        assert key not in state["地图"]


@pytest.mark.parametrize("combat", [False, True])
def test_observer_reads_public_map_once_and_preserves_bound_group(monkeypatch, combat):
    from sim import observation

    env = finish_neow(SpireEnv().reset(0))
    assert env.rm is not None
    env.set_route_group("候选1")
    if combat:
        env.step_route_group()
        assert env.in_combat
    group = copy.deepcopy(env.route_group)
    rng = env.rm.rng_counters()
    raw = env.visible_map()
    counts = {"map": 0, "context": 0}
    original_map, original_context = env.visible_map, observation.visible_context

    def counted_map():
        counts["map"] += 1
        return original_map()

    def counted_context(*args):
        counts["context"] += 1
        return original_context(*args)

    monkeypatch.setattr(env, "visible_map", counted_map)
    monkeypatch.setattr(observation, "visible_context", counted_context)
    state = JsonRenderer().observe(env)
    assert counts == {"map": 1, "context": 1}
    assert env.route_group == group
    assert env.rm.rng_counters() == rng
    assert original_map() == raw
    assert "已选路线组" in state["当前计划路线"]


def test_stale_group_is_only_invalidated_in_display_copy():
    env = finish_neow(SpireEnv().reset(0))
    assert env.rm is not None
    env.set_route_group("候选1")
    # 人工改变公开位置，模拟已绑定计划与当前图失配；渲染不得改回原计划。
    env.rm.debug_place_on_map(
        act=1, col=0, row=1, visited=[(0, 1)], act_floor=1, total_floor=1
    )
    before = copy.deepcopy(env.route_group)
    assert before is not None and before.status == "active"
    result = JsonRenderer().observe(env)
    assert "需重新规划" in result["当前计划路线"]
    assert env.route_group == before


def test_projection_numbers_equal_across_languages_and_names_follow_descriptions():
    env = finish_neow(SpireEnv().reset(23))
    zh = JsonRenderer().observe(env)
    en = JsonRenderer("eng").observe(env)
    assert numbers(zh) == numbers(en)
    assert len(zh["地图"]["路线候选"]) == len(en["map"]["route_candidates"]) == 10
    for a, b in zip(zh["地图"]["路线候选"], en["map"]["route_candidates"], strict=True):
        assert a["表达式"] == b["expression"]
        assert len(a["房间计数"]) == 5
        for count in a["房间计数"].values():
            assert type(count) is int or (
                type(count) is list
                and len(count) == 2
                and all(type(x) is int for x in count)
                and count[0] < count[1]
            )
    renamed = JsonRenderer(
        names={"OVERGROWTH": "甲地图", "VANTOM_BOSS": "甲首领"}
    ).observe(SpireEnv().reset(0))
    assert renamed["地图"]["地图名称"] == "甲地图"
    assert renamed["地图"]["本幕最终Boss"][0]["名称"] == "甲首领"
    assert "可达路线" not in zh["地图"]
    assert "绑定" not in json.dumps(zh["地图"], ensure_ascii=False)


def test_default_ten_and_fewer_real_groups_without_zero_flight_noise():
    env = SpireEnv().reset(0)
    graph = public_map_from_env(env)
    candidate_set = generate_route_candidates(graph)
    assert len(candidate_set.routes) == 7
    assert "飞鞋" not in candidate_set.text and "飞行" not in candidate_set.text
    assert "飞鞋" not in encode_map(graph).text
    presentation = map_presentation(graph)
    assert len(presentation["route_candidates"]) == 7
    assert all(
        "flight_range" not in route for route in presentation["route_candidates"]
    )
    assert "0至0" not in json.dumps(presentation, ensure_ascii=False)


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_candidate_coordinates_are_embedded_without_extra_snapshot_fields(lang):
    graph = public_map_from_env(SpireEnv().reset(23))
    candidates = generate_route_candidates(graph)
    presentation = map_presentation(graph, lang=lang)
    assert len(presentation["route_candidates"]) == len(candidates.routes)
    for projected, route in zip(
        presentation["route_candidates"], candidates.routes, strict=True
    ):
        assert set(projected) == {"index", "expression", "room_counts", "path_count"}
        assert projected["expression"] == route.expression
        for col, row in route.first_steps:
            assert f"({col},{row})" in projected["expression"]
        assert re.search(r"宝\d+|火\d+", projected["expression"]) is None
    native_text = "\n".join(
        line for section in presentation["native_routes"] for line in section["lines"]
    )
    assert re.search(r"宝\d+|火\d+", native_text) is None
    assert "宝(3,9)" in native_text
    syntax = presentation["route_syntax"]
    assert "宝N" not in syntax and "火N" not in syntax
    if lang == "zhs":
        assert "房型(列,行)" in syntax and "全部首步" in syntax
        assert len(syntax) <= 185
    else:
        assert "Room(column,row)" in syntax and "every first step" in syntax


def test_positive_flights_include_real_finite_ranges_but_exhaustion_omits_them():
    env = SpireEnv().reset(0)
    assert env.rm is not None
    env.rm.force_add_relic("WINGED_BOOTS")
    graph = public_map_from_env(env)
    result = map_presentation(graph)
    assert all("flight_range" in route for route in result["route_candidates"])
    assert all(
        0 <= route["flight_range"][0] <= route["flight_range"][1] <= 3
        for route in result["route_candidates"]
    )
    assert "飞鞋剩余3次" in generate_route_candidates(graph).text
    graph.flight_charges_left = 0
    assert all(
        "flight_range" not in route
        for route in map_presentation(graph)["route_candidates"]
    )


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_empty_map_currentless_map_and_final_boss_do_not_invent_candidates(lang):
    empty = public_map_from_visible({}, {"act_name": "未知", "bosses": []})
    assert empty == PublicMap({}, name="未知")
    assert map_presentation(empty, lang=lang)["route_candidates"] == []
    env = SpireEnv().reset(0, neow_start=False)  # 明确独立无先古的当前位置缺失夹具。
    assert (
        map_presentation(public_map_from_env(env), lang=lang)["route_candidates"] == []
    )
    here = (0, 1)
    boss = PublicMap(
        {here: PublicNode(here, "Boss", (), True, True)},
        here,
        "终点",
        {here: "公开首领"},
    )
    result = map_presentation(boss, lang=lang)
    assert result["native_routes"] and result["route_candidates"] == []
    assert "route_note" in result
    no_boss = PublicMap({here: PublicNode(here, "Monster", (), True, True)}, here)
    assert "route_note" in map_presentation(no_boss, lang=lang)
    assert map_presentation(no_boss, lang=lang)["route_candidates"] == []


def test_missing_map_observation_does_not_guess_hidden_graph(monkeypatch):
    env = SpireEnv().reset(0)
    monkeypatch.setattr(env, "visible_map", lambda: None)
    # context 仍有公开 Boss，但无法制造它的坐标连线或候选。
    result = JsonRenderer().observe(env)
    assert result["地图"]["原生路线"] == []
    assert result["地图"]["路线候选"] == []
    assert "不可用" in result["地图"]["路线说明"]


@pytest.mark.parametrize("lang", ["zhs", "eng"])
def test_stable_full_native_map_does_not_change_with_current_or_visited(lang):
    env = SpireEnv().reset(23)
    assert env.rm is not None
    env.rm.debug_clear_pending_choices()
    renderer = JsonRenderer(lang)
    map_key, native_key = ("地图", "原生路线") if lang == "zhs" else ("map", "native_routes")
    changes_key, candidates_key = ("地图变化", "路线候选") if lang == "zhs" else ("map_changes", "route_candidates")
    full = public_map_from_env(env, full=True)
    before = renderer.observe(env, stable_order=True, stable_map=True)
    assert len(before[changes_key][candidates_key]) == 10
    states = [before]
    for row in (1, 5, 10):
        p = min(p for p in full.nodes if p[1] == row)
        env.rm.debug_place_on_map(act=1, col=p[0], row=p[1], visited=[(3, 0), p], act_floor=row, total_floor=row)
        state = renderer.observe(env, stable_order=True, stable_map=True)
        states.append(state)
        assert state[map_key] == before[map_key]
        assert "当前：" not in str(state[map_key][native_key])
        actual, complete = public_map_from_env(env), public_map_from_env(env, full=True)
        assert actual.current == complete.current == p
        assert set(actual.nodes) < set(complete.nodes)
        assert complete.nodes[p].current and complete.nodes[p].visited
        projected = map_presentation(actual, lang=lang)
        candidate_fields = renderer.observe(env)[map_key][candidates_key]
        assert candidate_fields == state[changes_key][candidates_key]
        assert len(projected["route_candidates"]) == len(candidate_fields)
    room_key = "当前房间" if lang == "zhs" else "current_room"
    assert states[0][room_key] != states[-1][room_key]
    assert states[0][changes_key][candidates_key] != states[-1][changes_key][candidates_key]


def test_stable_map_is_readonly_and_updates_when_public_topology_changes(monkeypatch):
    env = SpireEnv().reset(23)
    raw = env.visible_map()
    assert raw is not None and env.rm is not None
    old = copy.deepcopy(raw)
    rng = env.rm.rng_counters()
    renderer = JsonRenderer()
    first = renderer.observe(env, stable_order=True, stable_map=True)
    assert env.visible_map() == old and env.rm.rng_counters() == rng
    changed = copy.deepcopy(raw)
    node = next(n for row in changed["rows"] for n in row if n["type"] == "Unknown" and n["row"] > 1)
    node["type"] = "Shop"
    monkeypatch.setattr(env, "visible_map", lambda: changed)
    second = renderer.observe(env, stable_order=True, stable_map=True)
    assert second["地图"]["原生路线"] != first["地图"]["原生路线"]
    assert "?(" in json.dumps(first["地图"]["原生路线"], ensure_ascii=False)
    assert changed["rows"] != old["rows"]
    assert "secret" not in json.dumps(second).lower()


@pytest.mark.parametrize("lang", ["zhs", "eng"])
@pytest.mark.parametrize("stable_order", [False, True])
@pytest.mark.parametrize("stable_map", [False, True])
def test_new_full_and_legacy_pruned_snapshots_validate_matching_sidecars(tmp_path, lang, stable_order, stable_map):
    env = SpireEnv().reset(23)
    assert env.rm is not None
    env.rm.debug_clear_pending_choices()
    env.rm.force_add_relic("WINGED_BOOTS")
    env.rm.debug_place_on_map(act=1, col=4, row=1, visited=[(3, 0), (4, 1)], act_floor=1, total_floor=1)
    graph = public_map_from_env(env, Descriptions(lang), full=stable_map)
    state = JsonRenderer(lang).observe(env, stable_order=stable_order, stable_map=stable_map)
    path = tmp_path / "snapshot.json"
    write_json(path, state)
    write_json(path.with_suffix(".map.json"), public_map_snapshot(graph, lang=lang))
    assert load_public_map(path) == graph
    source = public_map_snapshot(graph, lang=lang)
    mapping = source["地图" if lang == "zhs" else "map"]
    mapping["飞鞋剩余次数" if lang == "zhs" else "flight_charges_left"] = 0
    write_json(path.with_suffix(".map.json"), source)
    with pytest.raises(ValueError, match="不一致"):
        load_public_map(path)


def test_full_map_opt_in_does_not_change_default_execution_graph_or_old_projection():
    env = SpireEnv().reset(23)
    assert env.rm is not None
    env.rm.debug_clear_pending_choices()
    env.rm.debug_place_on_map(act=1, col=4, row=1, visited=[(3, 0), (4, 1)], act_floor=1, total_floor=1)
    graph = public_map_from_env(env)
    assert graph == public_map_from_env(env, full=False)
    complete = public_map_from_env(env, full=True)
    assert (3, 0) not in graph.nodes and (3, 0) in complete.nodes
    renderer = JsonRenderer("eng")
    state = renderer.observe(env, stable_order=False, stable_map=False)
    from sim.route_text import normalize_route_scalars

    projection = normalize_route_scalars({"map": map_presentation(graph, lang="eng")})["map"]
    assert all(state["map"][key] == value for key, value in projection.items())
    assert "map_scope" not in state["map"]
    assert graph.current is not None
    assert all(p[1] >= graph.current[1] for p in graph.nodes)


def test_sidecar_does_not_modify_model_json(tmp_path):
    env = SpireEnv().reset(0)
    state = JsonRenderer().observe(env)
    before = copy.deepcopy(state)
    path = Path(tmp_path) / "sample.json"
    write_json(path, state)
    write_json(
        path.with_suffix(".map.json"), public_map_snapshot(public_map_from_env(env))
    )
    load_public_map(path)
    assert json.loads(path.read_text()) == state == before
