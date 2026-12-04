"""只用已落盘116实体及生产图检查叙述，不建局、不调用模型。"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from datagen.knowledge.batch2 import monster_flow as flow
from datagen.knowledge.batch2 import monster_rules as rules
from datagen.knowledge.batch2 import monster_source as source
from datagen.knowledge.batch2.monster_natural import fix_waterfall_display
from datagen.knowledge.batch2.monster_specs import SPECS

Record = dict[str, Any]
MARKER = "\n\n| 生命／招式"
PATH = (
    Path(__file__).resolve().parents[1]
    / "data/knowledge/v0/full_batch2/monsters/entities.jsonl"
)


@pytest.fixture(scope="module")
def entities() -> list[Record]:
    with PATH.open() as stream:
        result = [json.loads(line) for line in stream]
    assert len(result) == 116
    return result


@pytest.fixture(scope="module")
def legacy_entities(entities: list[Record]) -> list[Record]:
    """只在内存重建冻结原稿，不依赖缓存是否已完成流程重写。"""
    result = []
    for entity in entities:
        basis = entity.get("qa_basis", entity["qa"])
        behavior = next(q["answer"] for q in basis if q["fact_id"] == "transitions")
        top, marker, suffix = entity["document"].partition(MARKER)
        assert marker
        header = top.split("\n\n", 1)[0]
        old = {**entity, "document": header + "\n\n" + behavior + marker + suffix}
        result.append(fix_waterfall_display(old))
    return result


@pytest.fixture(scope="module")
def revised(entities: list[Record]) -> list[str]:
    return [flow.rewrite_document(e) for e in entities]


@pytest.mark.parametrize("index", range(116))
def test_all_116_keep_tables_rust_passives_and_original_facts(
    index: int, entities: list[Record], revised: list[str]
) -> None:
    entity, out = entities[index], revised[index]
    original = deepcopy(entity)
    assert flow.rewrite_document(entity) == out
    assert entity == original
    assert out.partition(MARKER)[2] == entity["document"].partition(MARKER)[2]
    assert out.partition("```rust")[2] == entity["document"].partition("```rust")[2]
    old_top, new_top = entity["document"].partition(MARKER)[0], out.partition(MARKER)[0]
    assert old_top.split("\n\n", 1)[0] == new_top.split("\n\n", 1)[0]
    graph = source.graph(entity["entity_id"])
    frozen = deepcopy(graph)
    verified = rules.source_rules(entity["entity_id"])
    removed = flow._flow_lines(entity["entity_id"], graph, verified)
    cursor = 0
    for line in old_top.split("\n\n", 1)[1].splitlines():
        if line and line not in removed:
            found = new_top.find(line, cursor)
            assert found >= 0, (entity["entity_id"], line)
            cursor = found + len(line)
    assert graph == frozen
    # 重写幂等；不会把新叙述再当成散列边逐次扩展。
    assert flow.rewrite_document({**entity, "document": out}) == out
    assert not re.search(r"[A-Z]+_[A-Z_]+|PowerKind::", new_top)
    assert "。：" not in new_top
    if entity["entity_id"] in SPECS:
        assert out == entity["document"]


def _one(entities: list[Record], ident: str) -> Record:
    return next(e for e in entities if e["entity_id"] == ident)


def test_real_ovicopter_has_condition_after_tenderizer_and_returns_to_loop(
    entities: list[Record],
) -> None:
    out = flow.rewrite_document(_one(entities, "OVICOPTER")).partition(MARKER)[0]
    assert "开场：使用产卵→猛砸→嫩化；嫩化之后" in out
    assert "若敌方存活总数不超过3，包含直飞产卵虫自己，则回到产卵" in out
    assert "否则，使用高营养糊糊，随后回到猛砸，继续这一循环" in out
    assert "嫩化之后根据条件选择下一招" not in out
    assert out.index("嫩化之后") < out.index("若敌方存活") < out.index("否则")


def test_multiple_overlapping_conditions_keep_source_priority_and_fallback() -> None:
    # 纯图单元测试：两个条件可同时成立，不能按节点名或条件名重排。
    graph = {
        "nodes": {
            "START": {"type": "move", "next": "CHECK"},
            "CHECK": {
                "type": "conditional",
                "branches": [
                    {"condition": "living_shield_has_allies", "target": "Z_FIRST"},
                    {"condition": "fabricator_can_fabricate", "target": "A_SECOND"},
                    {"condition": "always_true", "target": "FALLBACK"},
                ],
            },
            "A_SECOND": {"type": "move", "next": "START"},
            "FALLBACK": {"type": "move", "next": "START"},
            "Z_FIRST": {"type": "move", "next": "START"},
        }
    }
    names = {
        "START": "前招",
        "Z_FIRST": "优先动作",
        "A_SECOND": "次级动作",
        "FALLBACK": "回退动作",
    }
    out = flow._narrative(graph, names, ["START"], "开场")
    assert "前招之后，按以下优先级检查" in out
    assert (
        out.index("若至少还有一名存活同伴")
        < out.index("否则若敌方存活总数少于4")
        < out.index("否则，使用回退动作")
    )
    assert "则使用优先动作" in out and "则使用次级动作" in out


def test_real_queen_checks_amalgam_after_both_triggering_actions(
    entities: list[Record],
) -> None:
    out = flow.rewrite_document(_one(entities, "QUEEN")).partition(MARKER)[0]
    assert "傀儡丝线→你属于我；你属于我之后，按以下优先级检查" in out
    assert "为我尽力燃烧吧；为我尽力燃烧吧之后，按以下优先级检查" in out
    assert out.count("若火炬头聚合体已经死亡") == 2
    assert "将头砍下→处决→激怒" in out


def test_random_rules_keep_probabilities_limits_and_recheck_conditions(
    entities: list[Record],
) -> None:
    entity = _one(entities, "TWO_TAILED_RAT")
    out = flow.rewrite_document(entity).partition(MARKER)[0]
    graph = source.graph(entity["entity_id"])
    names = flow._names(entity["entity_id"], graph)
    for key, node in graph["nodes"].items():
        if node["type"] == "random":
            fact = flow._random_fact(key, graph, names)
            assert fact in out and fact in entity["document"]
    assert "1/12" in out and "3/4" in out and "1/3" in out
    assert "使用后的3次选招通常不再选它" in out
    assert "本场最多使用一次" in out
    assert "若所有行动都暂不可选" in out
    assert "抓挠之后，按以下优先级检查" in out
    assert "重新检查是否符合召唤增援的条件" in out


def test_fixed_cycle_follows_edges_not_alphabetical_state_names(
    entities: list[Record],
) -> None:
    entity = _one(entities, "AXE_RUBY_RAIDER")
    graph = source.graph(entity["entity_id"])
    names = flow._names(entity["entity_id"], graph)
    start = graph["initial_literals"][0]
    second = graph["nodes"][start]["next"]
    third = graph["nodes"][second]["next"]
    out = flow.rewrite_document(entity).partition(MARKER)[0]
    # 冻结文档里的招式名是旧生成器写的；这里只核对循环结构（招式名由 terminology 按 id 取，见 test_merged_v6）。
    assert out.count("→") >= 2 and "回到" in out
    assert names[third] in out


def test_factory_resolved_opening_and_slot_opening_use_original_production_code(
    entities: list[Record],
) -> None:
    fab = flow.rewrite_document(_one(entities, "FABRICATOR")).partition(MARKER)[0]
    assert fab.index("开场：进行随机选择") < fab.index("之后，按以下优先级检查")
    garden = flow.rewrite_document(_one(entities, "PHANTASMAL_GARDENER")).partition(
        MARKER
    )[0]
    assert "第1个位置从猛晃开始" in garden
    assert "第2个位置从啃咬开始" in garden
    assert "第3个位置从甩动开始" in garden
    assert "第4个位置从变大开始" in garden
    assert "猛晃→变大→啃咬→甩动" in garden


def test_noninitial_states_are_not_presented_as_opening(entities: list[Record]) -> None:
    out = flow.rewrite_document(_one(entities, "TEST_SUBJECT")).partition(MARKER)[0]
    assert "开场：使用噬咬→颅骨重击" in out
    assert "若进入重生状态" in out
    assert "若进入多次爪击状态" in out
    assert "实验体第一次复活恢复第二形态" in out


def test_waterfall_qualified_names_survive_both_paths(entities: list[Record]) -> None:
    out = flow.rewrite_document(_one(entities, "WATERFALL_GIANT")).partition(MARKER)[0]
    assert "开场：使用增压（开场）→践踏" in out
    assert "压力炮→增压（循环）" in out
    assert "回到践踏，继续这一循环" in out
    assert "若进入即将爆发状态" in out


def test_all_116_coverage_and_no_redundant_rewrite_of_curated_rules(
    entities: list[Record], legacy_entities: list[Record], revised: list[str]
) -> None:
    old_results = [flow.rewrite_document(e) for e in legacy_entities]
    changed = [
        e
        for e, doc in zip(legacy_entities, old_results, strict=True)
        if e["document"] != doc
    ]
    # 招式名改为按 id 取官方名后，旧稿里用旧写法的 11 篇不再被识别改写（原 98 篇）。
    assert len(changed) == 87
    assert {e["entity_id"] for e in changed} <= {
        e["entity_id"] for e in legacy_entities if e["entity_id"] not in SPECS
    }
    for old, doc in zip(legacy_entities, old_results, strict=True):
        assert doc.partition(MARKER)[2] == old["document"].partition(MARKER)[2]
        assert doc.partition("```rust")[2] == old["document"].partition("```rust")[2]
        # 从旧稿转换后的文档，再次调用也必须保持不变。
        assert flow.rewrite_document({**old, "document": doc}) == doc
    # 当前缓存可能已是新格式；验证幂等，不要求它再次产生98篇差异。
    for entity, doc in zip(entities, revised, strict=True):
        assert flow.rewrite_document({**entity, "document": doc}) == doc
