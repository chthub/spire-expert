"""可复现的公开地图表达式深度审计；JSON 报告不能作为模型 snapshot/训练样本。

uv run python -m sim.map_depth_audit --seeds 1000 --ascension 0 --output report.json
每个种子正常从先古开局，通过 public_map_from_env 读取公开图，不构造模型投影或计算候选。
采样只报告本批地图，不把观察到的不限深度最大值当作所有地图的硬保证。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sim.env import GAME_VERSION, SpireEnv
from sim.map_view import public_map_from_env
from sim.mapfmt import (
    MapEncoding,
    Reference,
    Room,
    encode_map,
)


def _reference_count(encoding: MapEncoding) -> int:
    def count(expr) -> int:
        if isinstance(expr, Reference):
            return 1
        if isinstance(expr, Room):
            return 0
        return sum(count(item) for item in expr.items)

    return sum(
        count(line.expression)
        for section in encoding.sections
        for line in section.lines
    )


def _histogram(values: list[int]) -> dict[str, int]:
    return {str(value): count for value, count in sorted(Counter(values).items())}


def audit_depths(
    *, seeds: int = 1000, start_seed: int = 0, ascension: int = 0
) -> dict[str, Any]:
    """审计连续种子，含每个样本的深度/引用成本与坐标拓扑校验结果。"""
    if (
        type(seeds) is not int
        or seeds < 1
        or type(start_seed) is not int
        or start_seed < 0
    ):
        raise ValueError("seeds 必须为正整数，start_seed 必须为非负整数")
    if type(ascension) is not int or not 0 <= ascension <= 10:
        raise ValueError("ascension 必须是 0 至 10 的整数")
    samples = []
    for seed in range(start_seed, start_seed + seeds):
        env = SpireEnv().reset(seed, ascension=ascension)
        graph = public_map_from_env(env)
        unlimited = encode_map(graph, max_depth=None)
        limited = encode_map(graph, max_depth=2)
        # decode 不读取原图边；dataclass 比较包括全部坐标、类型、共享关系和元数据。
        exact = unlimited.decode() == limited.decode() == graph
        if not exact or limited.max_depth > 2:
            raise ValueError(f"种子 {seed} 的限深/拓扑校验失败")
        samples.append(
            {
                "seed": seed,
                "map_name": graph.name,
                "nodes": len(graph.nodes),
                "edges": sum(len(node.children) for node in graph.nodes.values()),
                "unbounded_depth": unlimited.unbounded_depth,
                "limited_depth": limited.max_depth,
                "aliases_unbounded": len(unlimited.aliases),
                "aliases_limited": len(limited.aliases),
                "extra_aliases": len(limited.aliases) - len(unlimited.aliases),
                "references_unbounded": _reference_count(unlimited),
                "references_limited": _reference_count(limited),
                "text_characters_unbounded": len(unlimited.text),
                "text_characters_limited": len(limited.text),
                "topology_exact": exact,
            }
        )
    unbounded = [sample["unbounded_depth"] for sample in samples]
    limited_depths = [sample["limited_depth"] for sample in samples]
    maximum = max(unbounded)
    over_limit = [sample for sample in samples if sample["unbounded_depth"] > 2]
    examples = [sample for sample in samples if sample["unbounded_depth"] == maximum][
        :5
    ]
    examples += [sample for sample in over_limit if sample not in examples][:5]
    return {
        "schema_version": 1,
        "purpose": "地图表达式深度审计，禁止作为训练样本或模型 snapshot",
        "game_version": GAME_VERSION,
        "character": "Ironclad",
        "ascension": ascension,
        "sample_count": seeds,
        "start_seed": start_seed,
        "end_seed_inclusive": start_seed + seeds - 1,
        "snapshot_source": "SpireEnv 正常先古开局，public_map_from_env；仅本幕公开普通拓扑",
        "depth_definition": "最终表达式分支圆/方括号的实际最大嵌套深度；不含房型(列,行)的坐标括号、头部或坐标映射",
        "unbounded_depth_distribution": _histogram(unbounded),
        "unbounded_depth_max": maximum,
        "unbounded_depth_over_two_count": len(over_limit),
        "limited_depth_distribution": _histogram(limited_depths),
        "limited_depth_max": max(limited_depths),
        "extra_alias_distribution": _histogram(
            [sample["extra_aliases"] for sample in samples]
        ),
        "extra_reference_distribution": _histogram(
            [
                sample["references_limited"] - sample["references_unbounded"]
                for sample in samples
            ]
        ),
        "aliases_unbounded_total": sum(
            sample["aliases_unbounded"] for sample in samples
        ),
        "aliases_limited_total": sum(sample["aliases_limited"] for sample in samples),
        "references_unbounded_total": sum(
            sample["references_unbounded"] for sample in samples
        ),
        "references_limited_total": sum(
            sample["references_limited"] for sample in samples
        ),
        "topology_exact_count": sum(sample["topology_exact"] for sample in samples),
        "examples": examples,
        "samples": samples,
        "limitation": "连续种子采样只覆盖报告列出的角色、进阶和第一幕；不限深度最大值不是全地图硬保证。限深 2 由编码器的实际入口引用实现。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=1000, help="连续种子数量")
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit_depths(
            seeds=args.seeds, start_seed=args.start_seed, ascension=args.ascension
        )
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"已审计 {report['sample_count']} 个种子，输出：{args.output}")


if __name__ == "__main__":
    main()
