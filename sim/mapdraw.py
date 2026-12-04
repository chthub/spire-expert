"""将同一份公开地图画成人类可读的图，不读取模拟器隐藏状态。

Graphviz 只负责排版输出；节点位置使用游戏公开的列／行，所有普通连线原样保留。
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from sim.mapfmt import KINDS, room_label

if TYPE_CHECKING:
    from collections.abc import Mapping

    from sim.mapfmt import Coord, PublicMap


_COLORS = {
    "Monster": "#EDF1F5", "Elite": "#FFD8D5", "RestSite": "#D5EFDB",
    "Shop": "#D8E9FA", "Treasure": "#FFF0B8", "Unknown": "#ECE1F5",
    "Boss": "#D7C5F4", "Ancient": "#FFE5AD",
}

def _quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def map_dot(
    graph: PublicMap, *, aliases: Mapping[Coord, str] | None = None,
    chests: Mapping[Coord, str] | None = None,
    final_campfires: Mapping[Coord, str] | None = None, title: str | None = None,
    font: str = "Noto Sans CJK SC",
) -> str:
    """生成固定坐标 DOT；共用表达式的房型(列,行)，保留字母命名入口。"""
    if not graph.nodes:
        raise ValueError("空地图无法绘图")
    aliases, chests = dict(aliases or {}), dict(chests or {})
    final_campfires = dict(final_campfires or {})
    if (set(aliases) | set(chests) | set(final_campfires)) - graph.nodes.keys():
        raise ValueError("图示标签引用了地图中不存在的房间")
    for p, node in graph.nodes.items():
        if p != node.position or node.kind not in KINDS:
            raise ValueError("地图节点坐标或类型无效")
        if any(c not in graph.nodes for c in node.children):
            raise ValueError("地图含有悬空连线，未生成不完整的图")
    lo = min(p[1] for p in graph.nodes)
    hi = max(p[1] for p in graph.nodes)
    columns = max(7, max(p[0] for p in graph.nodes) + 1)
    heading = (title if title is not None else f"{graph.name or '地图'}｜公开地图")
    heading += "\n从下向上推进；标号与表达式入口一致；虚线为宝箱分界"
    if graph.flight_charges_left > 0:
        heading += f"\n飞鞋剩余{graph.flight_charges_left}次，仅可飞到下一层；图中只画普通连线"
    lines = [
        "digraph map {",
        (
            "graph [layout=neato, overlap=true, splines=line, outputorder=edgesfirst, "
            f"bgcolor=white, pad=0.35, dpi=110, fontname={_quote(font)}, fontsize=20, "
            f"labelloc=t, label={_quote(heading)}];"
        ),
        (
            'node [shape=box, style="rounded,filled", '
            f'fontname={_quote(font)}, fontsize=15, color="#576779", penwidth=1.2, '
            'width=0.83, height=0.48, margin="0.08,0.06"];'
        ),
        'edge [color="#718096", penwidth=1.6, arrowsize=0.65];',
    ]
    for row in range(lo, hi + 1):
        lines.append(
            f'row_{row} [shape=plaintext, style="", label={_quote(str(row) + "层")}, '
            f'fontcolor="#65758B", fontsize=13, pos="-95,{(row-lo)*78}!", width=0.5];'
        )
    for col in range(columns):
        lines.append(
            f'col_{col} [shape=plaintext, style="", label={_quote("列" + str(col))}, '
            f'fontcolor="#65758B", fontsize=12, pos="{col*100},-60!", width=0.5];'
        )
    for p, node in sorted(graph.nodes.items(), key=lambda item: (item[0][1], item[0][0])):
        kind = node.kind
        room = room_label(kind, p)
        alias = aliases.get(p, "")
        tags = [alias] if alias and not (
            alias[:1] in ("宝", "火") and alias[1:].isdecimal()
        ) else []
        current = p == graph.current or node.current
        if current and "当前" not in tags:
            tags.insert(0, "当前")
        details = [room]
        if kind == "Boss" and p in graph.boss_names:
            details.append(graph.boss_names[p])
        label = "\n".join(tags + details)
        border = "#1D4ED8" if tags else "#758292"
        width = 1.18 if kind == "Boss" else 0.83
        extra = ", peripheries=2" if current else ""
        lines.append(
            f'n_{p[0]}_{p[1]} [label={_quote(label)}, '
            f'pos="{p[0]*100},{(p[1]-lo)*78}!", fillcolor={_quote(_COLORS[kind])}, '
            f'color="{border}", penwidth={2.2 if tags else 1.2}, width={width}{extra}];'
        )
    for p, node in sorted(graph.nodes.items(), key=lambda item: (item[0][1], item[0][0])):
        for c in sorted(node.children, key=lambda c: (c[1], c[0])):
            lines.append(f"n_{p[0]}_{p[1]} -> n_{c[0]}_{c[1]};")
    chest_rows = {p[1] for p in chests}
    if len(chest_rows) == 1:
        row = next(iter(chest_rows))
        if all(n.kind == "Treasure" for p, n in graph.nodes.items() if p[1] == row):
            y = (row - lo) * 78
            lines.extend([
                f'separator_left [shape=point, style=invis, label="", width=0, height=0, pos="-45,{y}!"];',
                f'separator_right [shape=point, style=invis, label="", width=0, height=0, pos="{(columns-1)*100+45},{y}!"];',
                'separator_left -> separator_right [dir=none, style=dashed, color="#D97706", penwidth=2.2];',
            ])
    lines.append("}")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class DiagramFiles:
    """实际写出的图文件；未请求的格式为 None。"""

    dot: Path
    svg: Path | None = None
    png: Path | None = None


def write_map_diagram(
    graph: PublicMap, output_prefix: str | Path, *,
    aliases: Mapping[Coord, str] | None = None,
    chests: Mapping[Coord, str] | None = None,
    final_campfires: Mapping[Coord, str] | None = None,
    formats: tuple[str, ...] = ("svg", "png"),
    title: str | None = None, font: str = "Noto Sans CJK SC",
) -> DiagramFiles:
    """写 DOT 和可选 SVG／PNG。无图片需求时不依赖 Graphviz，不执行 shell。"""
    if any(fmt not in ("svg", "png") for fmt in formats):
        raise ValueError("只支持 svg、png 图像格式")
    executable = shutil.which("neato") if formats else None
    if formats and executable is None:
        raise RuntimeError("绘图需要系统 Graphviz 的 neato；可先只生成文本与 DOT（--no-images）")
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    dot_path = prefix.with_name(prefix.name + ".dot")
    dot_path.write_text(map_dot(graph, aliases=aliases, chests=chests,
                               final_campfires=final_campfires, title=title, font=font), encoding="utf-8")
    outputs: dict[str, Path] = {}
    for fmt in dict.fromkeys(formats):
        target = prefix.with_name(prefix.name + "." + fmt)
        result = subprocess.run(
            [str(executable), "-n2", "-T" + fmt, str(dot_path), "-o", str(target)],
            capture_output=True, text=True, check=False,
        )
        if result.returncode:
            raise RuntimeError(f"Graphviz 绘图失败：{result.stderr.strip()}")
        outputs[fmt] = target
    return DiagramFiles(dot_path, svg=outputs.get("svg"), png=outputs.get("png"))
