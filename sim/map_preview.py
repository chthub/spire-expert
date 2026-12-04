"""可复用的地图表达式／人类可读图生成入口。

示例：
    uv run python -m sim.map_preview --input log/JSON预览/03_密林地图.json
    uv run python -m sim.map_preview --seed 0 --output-prefix log/地图预览/种子0
"""
from __future__ import annotations

import argparse
from pathlib import Path

from sim.env import CHARACTERS, GAME_VERSION, SpireEnv
from sim.map_candidates import generate_route_candidates
from sim.map_view import load_public_map, public_map_from_env
from sim.mapdraw import write_map_diagram
from sim.mapfmt import encode_map


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="由同一公开地图自动生成宝箱分界表达式和人类可读图")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="中文／英文 JSON 局面；紧凑新版读取同名 .map.json 公开地图审计源")
    source.add_argument("--seed", type=int, help="通过 SpireEnv 生成真实先古开局；仅作为人工预览来源")
    parser.add_argument("--character", choices=CHARACTERS, default="Ironclad", help="生成开局的角色")
    parser.add_argument("--ascension", type=int, choices=range(11), default=0, help="生成开局的进阶等级")
    parser.add_argument("--output-prefix", type=Path, default=Path("log/地图预览/自动地图"), help="输出路径前缀，不含扩展名")
    parser.add_argument("--max-depth", type=int, default=2, help="分支括号深度上限，默认2；不计坐标括号，更深结构保留命名引用")
    parser.add_argument("--unlimited-depth", action="store_true", help="不限制原生地图括号深度，供审计对照")
    parser.add_argument("--route-candidates", type=int, choices=range(11), default=10,
                        help="附加最多几组按后续已知篝火数排序的简并路线，默认10；0关闭")
    parser.add_argument("--no-images", action="store_true", help="只生成文本和 DOT，不调用 Graphviz")
    parser.add_argument("--font", default="Noto Sans CJK SC", help="Graphviz 中文字体名称")
    args = parser.parse_args(argv)
    if args.max_depth < 1:
        parser.error("--max-depth 必须至少为1")
    try:
        if args.input is not None:
            graph = load_public_map(args.input)
        else:
            env = SpireEnv().reset(args.seed, args.character, args.ascension)
            graph = public_map_from_env(env)
        encoded = encode_map(graph, max_depth=None if args.unlimited_depth else args.max_depth)
        candidates = (
            generate_route_candidates(graph, k=args.route_candidates,
                                      aliases=encoded.aliases, chests=encoded.chests,
                                      final_campfires=encoded.final_campfires)
            if args.route_candidates else None
        )
        args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
        target = args.output_prefix.with_name(args.output_prefix.name + ".txt")
        # 来源种子、输入路径等只写控制台，不混入模型地图文本。
        combined_text = encoded.text.rstrip() + "\n"
        bindings_text = encoded.bindings_text.rstrip() + "\n"
        routes_target = None
        if candidates is not None:
            combined_text += "\n" + candidates.text.rstrip() + "\n"
            bindings_text += "\n# 路线候选坐标绑定\n" + candidates.bindings_text.rstrip() + "\n"
            routes_target = args.output_prefix.with_name(args.output_prefix.name + ".routes.txt")
            routes_target.write_text(candidates.text.rstrip() + "\n", encoding="utf-8")
        if routes_target is None:
            stale_routes = args.output_prefix.with_name(args.output_prefix.name + ".routes.txt")
            stale_routes.unlink(missing_ok=True)
        target.write_text(combined_text, encoding="utf-8")
        bindings_target = args.output_prefix.with_name(args.output_prefix.name + ".bindings.txt")
        bindings_target.write_text(
            "# 地图坐标绑定（仅审计，不作为模型输入）\n\n" + bindings_text,
            encoding="utf-8",
        )
        files = write_map_diagram(
            graph, args.output_prefix, aliases=encoded.aliases, chests=encoded.chests,
            final_campfires=encoded.final_campfires, formats=() if args.no_images else ("svg", "png"), font=args.font,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    source_label = str(args.input) if args.input is not None else f"种子{args.seed}，{args.character}，A{args.ascension}，{GAME_VERSION}，先古开局未跳过"
    print(f"来源（人工审阅，不作为训练样本）：{source_label}")
    print(f"原生地图括号深度：输出{encoded.max_depth}；不限深度时{encoded.unbounded_depth}")
    if candidates is not None:
        print(f"篝火路线候选：{len(candidates.routes)}组；同补给主干的分叉已简并，末火保留实际坐标")
    for path in (target, routes_target, bindings_target, files.dot, files.svg, files.png):
        if path is not None:
            print(f"已生成：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
