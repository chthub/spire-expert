"""统计普通地图连线的完整候选覆盖；可另生成三组选路输入对照。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.token_count import load_local_tokenizer
from sim.compact_route_variants import all_segments, expand_two_room, merge_two_rooms
from sim.compact_routes import (
    BACK,
    FRONT,
    WHOLE,
    Segments,
    _merge_diamonds,
    candidate_rows,
    candidate_segments,
    covered_paths,
    route_text,
)
from sim.compact_routes import (
    Path as RoutePath,
)
from sim.compact_view import format_compact_text
from sim.env import CHARACTERS, GAME_VERSION, SpireEnv
from sim.map_preview import main as map_preview
from sim.map_view import public_map_from_env, public_map_snapshot
from sim.mapfmt import Coord, PublicMap, _chest_cut

DATA = ROOT / "data/eval/compact_route_coverage"
DOC = ROOT / "log/提示词预览/紧凑候选列全统计.md"
TOKENIZER = ROOT / "models/Qwen3.8-27B"
CAPS = (10, 12, 14, 16, 20, 24, 30, 40)
PERCENTILES = (0, 25, 50, 75, 90, 99, 100)
ACTS = (1, 2, 3)
VIEWS = ("制定页", "第3行", "第6行", "宝箱后第2行")
ZH = dict(zip(CHARACTERS, ("铁甲战士", "静默猎手", "故障机器人", "储君", "亡灵契约师"), strict=True))


def act_graph(env: SpireEnv, act: int) -> PublicMap:
    """从同一开局取三幕真实地图，不执行房间及其奖励。"""
    assert env.rm is not None
    env.rm.debug_place_on_map(act=act, col=3, row=0, visited=[], act_floor=0, total_floor=0)
    return public_map_from_env(env, full=True)


def reachable_from(full: PublicMap, position: Coord) -> PublicMap:
    seen = {position}
    pending = [position]
    while pending:
        for child in full.nodes[pending.pop()].children:
            if child not in seen:
                pending.append(child)
                seen.add(child)
    return replace(full, current=position, nodes={p: replace(n, visited=p == position, current=p == position)
                                                  for p, n in full.nodes.items() if p in seen})


def counts(rows: dict[str, Any]) -> dict[str, int]:
    return {"front": len(rows.get(FRONT, ())), "back": len(rows.get(BACK, ())),
            "whole": len(rows.get(WHOLE, ())), "total": sum(map(len, rows.values()))}


def candidate_text(graph: PublicMap, full: PublicMap, segments: Segments) -> str:
    rendered = format_compact_text({"公开局面": {"路线候选": candidate_rows(graph, segments, full_graph=full)}})
    return rendered.removeprefix("公开局面:\n")


def topology_id(graph: PublicMap) -> str:
    key = [(p, node.kind, sorted(node.children)) for p, node in sorted(graph.nodes.items())]
    return hashlib.sha256(repr(key).encode()).hexdigest()[:16]


def analyse_page(graph: PublicMap, full: PublicMap, *, entry: bool) -> dict[str, Any]:
    assert graph.current is not None
    columns = frozenset(p[0] for p in graph.nodes[graph.current].children)
    raw, complete = all_segments(graph, full, columns=columns)
    compressed = {part: _merge_diamonds(graph, rows) for part, rows in raw.items()}
    two_rooms = merge_two_rooms(compressed)
    for part, routes in raw.items():
        expected = {tuple(p[0] for p in route) for route in routes}
        if {p for route in compressed[part] for p in product(*route)} != expected:
            raise RuntimeError("单房压缩改变了物理路径")
        if expand_two_room(two_rooms[part]) != expected:
            raise RuntimeError("两房压缩改变了物理路径")
    tokenizer = load_local_tokenizer(str(TOKENIZER))
    tokenize = lambda rows: len(tokenizer.encode(candidate_text(graph, full, rows), add_special_tokens=False))
    result = {"position": list(graph.current), "moves": len(columns), "paths": complete,
              "raw": counts(raw), "compressed": counts(compressed), "two_rooms": counts(two_rooms),
              "tokens_raw": tokenize(raw), "tokens": tokenize(compressed)}
    if entry:
        current = candidate_segments(graph, full, columns)
        result["default_rows"] = counts(current)
        result["default_covered"] = len(covered_paths(current, graph))
    return result


def analyse_seed(seed: int) -> list[dict[str, Any]]:
    # 仍按每个配置实际生成地图；同种子同拓扑只计算一次，不把重复视为独立拓扑。
    memo = {}
    samples = []
    for ascension, character in product((0, 10), CHARACTERS):
        env = SpireEnv().reset(seed, character, ascension, mode="agent")
        for act in ACTS:
            full = act_graph(env, act)
            identity = topology_id(full)
            if identity not in memo:
                cut = _chest_cut(full)
                if cut is None:
                    raise ValueError(f"标准生成地图没有唯一宝箱层：{seed} {character} A{ascension} 第{act}幕")
                assert full.current is not None
                entry = reachable_from(full, full.current)
                pages = {VIEWS[0]: [analyse_page(entry, full, entry=True)]}
                for label, row in zip(VIEWS[1:], (3, 6, cut + 2), strict=True):
                    pages[label] = [analyse_page(reachable_from(full, p), full, entry=False)
                                    for p in sorted(entry.nodes) if p[1] == row]
                memo[identity] = cut, pages
            cut, pages = memo[identity]
            samples.append({"seed": seed, "ascension": ascension, "character": character, "act": act,
                            "topology": identity, "treasure_row": cut, "pages": pages})
    return samples


def dump_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def distributions(values: list[int]) -> list[int]:
    ordered = sorted(values)
    return [ordered[max(0, ceil(len(ordered) * p / 100) - 1)] for p in PERCENTILES]


def page_samples(samples, act, view, *, forks_only=False):
    return [p for m in samples if m["act"] == act for p in m["pages"][view]
            if not forks_only or p["moves"] > 1]


def cap_hits(values: list[int]) -> list[int]:
    return [sum(n <= cap for n in values) for cap in CAPS]


def write_cap_curve(samples, path: Path) -> None:
    """绘出两种页面的整页上限曲线；点值可在报告表格核对。"""
    colors = ("#b44732", "#1d6a88", "#288362")
    chart = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 275" role="img">',
             '<title>候选行数上限与列全比例</title>', '<rect width="820" height="275" fill="white"/>',
             '<g font-family="Noto Sans CJK SC, sans-serif" font-size="13" fill="#242b35">']
    for panel, title in enumerate(("制定页（按地图）", "中途岔路页（按节点）")):
        x0 = 56 + panel * 406
        x = lambda n, origin=x0: origin + (n - CAPS[0]) * 10
        y = lambda fraction: 201 - fraction * 160
        chart.append(f'<text x="{x0 + 150}" y="27" text-anchor="middle">{title}</text>')
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            chart.extend([f'<line x1="{x0}" x2="{x(40)}" y1="{y(fraction)}" y2="{y(fraction)}" stroke="#dce2e8"/>',
                          f'<text x="{x0 - 7}" y="{y(fraction) + 4}" text-anchor="end">{fraction:.0%}</text>'])
        for n in CAPS:
            chart.append(f'<text x="{x(n)}" y="220" text-anchor="middle">{n}</text>')
        for act, color in zip(ACTS, colors, strict=True):
            selected = [p["compressed"]["total"] for view in (VIEWS[1:] if panel else VIEWS[:1])
                        for p in page_samples(samples, act, view, forks_only=bool(panel))]
            if not selected:
                continue
            points = [(x(n), y(hit / len(selected))) for n, hit in zip(CAPS, cap_hits(selected), strict=True)]
            coords = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in points)
            chart.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
            chart.extend(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="{color}"/>' for cx, cy in points)
    for i, color in enumerate(colors, 1):
        chart.append(f'<text x="{270 + i * 70}" y="252" fill="{color}">第{i}幕</text>')
    path.write_text("\n".join([*chart, "</g></svg>"]) + "\n", encoding="utf-8")


def select_extremes(samples):
    """按限额候选遗漏路线数排序；同幕同拓扑只展示一次。"""
    ranked = sorted(samples, key=lambda m: (
        -(m["pages"][VIEWS[0]][0]["paths"] - m["pages"][VIEWS[0]][0]["default_covered"]),
        m["seed"], m["ascension"], m["act"], CHARACTERS.index(m["character"])))
    seen = set()
    results = []
    for sample in ranked:
        page = sample["pages"][VIEWS[0]][0]
        if page["paths"] > page["default_covered"] and sample["topology"] not in seen:
            seen.add(sample["topology"])
            results.append(sample)
            if len(results) == 3:
                break
    return results


def extreme_example(sample, directory: Path, number: int) -> dict[str, Any]:
    env = SpireEnv().reset(sample["seed"], sample["character"], sample["ascension"], mode="agent")
    full = act_graph(env, sample["act"])
    assert full.current is not None
    graph = reachable_from(full, full.current)
    columns = frozenset(p[0] for p in graph.nodes[full.current].children)
    sections, total = all_segments(graph, full, columns=columns)
    represented = covered_paths(sections, graph)
    kept = covered_paths(candidate_segments(graph, full, columns), graph)
    assert len(represented) == total and kept <= represented
    omitted = represented - kept

    def profile(path: RoutePath) -> dict[str, int]:
        kinds = Counter(graph.nodes[p].kind for p in path[1:])
        return dict(zip("火精店问怪", (kinds[k] for k in ("RestSite", "Elite", "Shop", "Unknown", "Monster")), strict=True))

    # 找一条被遗漏但篝火最多的路线；并按实际宝箱统计遗漏，展示截断的具体形状。
    example = min(omitted, key=lambda p: (-profile(p)["火"], p))
    prefix = directory / f"极端{number}"
    source = prefix.with_suffix(".map.json")
    dump_json(source, public_map_snapshot(full))
    map_preview(["--input", str(source), "--output-prefix", str(prefix), "--route-candidates", "0"])
    cut = sample["treasure_row"]
    by_chest = Counter(route[cut] for route in omitted)
    data = {"sample": {k: v for k, v in sample.items() if k != "pages"}, "total": total, "default_covered": len(kept),
            "omitted": len(omitted), "omitted_by_chest": [[list(p), n] for p, n in sorted(by_chest.items())],
            "example": route_text(graph, example), "example_counts": profile(example),
            "example_max_fires": max(profile(p)["火"] for p in represented), "png": str(prefix.with_suffix(".png"))}
    dump_json(prefix.with_suffix(".missing.json"), {**data, "routes": sorted(omitted)})
    return data


def collect_preview() -> list[dict[str, Any]]:
    """在隔离目录按原对照口径生成预览，不修改当前源码或重建引擎。"""
    with TemporaryDirectory(prefix="sts2-compact-coverage-") as tmp:
        archive = subprocess.check_output(
            ["git", "archive", "2679b4f", "sim", "eval", "scripts/compact_input_preview.py",
             "scripts/compact_route_coverage_stats.py", "strategic_prompt.py", "public_menu.py"], cwd=ROOT)
        subprocess.run(["tar", "-xf", "-", "-C", tmp], input=archive, check=True)
        for name in ("gamedb", "third_party", "models"):
            (Path(tmp) / name).symlink_to(ROOT / name, target_is_directory=True)
        command = ("import json; from scripts.compact_route_coverage_stats import collect_preview;"
                   " print(json.dumps(collect_preview(), ensure_ascii=False))")
        return json.loads(subprocess.check_output([sys.executable, "-c", command], cwd=tmp,
                                                  env={**os.environ, "PYTHONPATH": tmp}))


def report(samples, examples, preview, data_dir: Path = DATA) -> str:
    n_seeds = len({m["seed"] for m in samples})
    n_graphs = len({m["topology"] for m in samples})
    seed_bounds = min(m["seed"] for m in samples), max(m["seed"] for m in samples)
    lines = [
        "# 紧凑候选列全统计", "",
        (f"统计 {len(samples):,} 张 {GAME_VERSION} 地图：五角色 × A0／A10 × {n_seeds} 个种子"
         f"（{seed_bounds[0]}–{seed_bounds[1]}）× 三幕，共 {n_graphs:,} 种不同的房型与连线图。"
         "按配置计数；同图重复保留其配置权重。范围仅含本幕公开普通连线，未计遗物改图与飞鞋；A10 终幕接到第二个首领。"), "",
        ("制定页从本幕入口出发；中途在第 3、6 行及过宝箱后第 2 行取从入口可达的所有节点，每个节点计一次。"
         "单出口也纳入这三组样本；实际会显示岔路页的多出口节点另列。过宝箱后无前半程，记 0 行。"), "",
        ("按实际坐标去重，在同一宝箱拼接。候选行沿用当前单房菱形压缩、汇合点坐标和末火抽象；"
         "无上限、不做战略筛选。两房合并在单房压缩结果上合并沿两房后立即汇合的路线，保留两房配对。"
         "行数只计候选条目；区块 token 用 Qwen3.8-27B，仅计「路线候选」标题、分段和候选正文，不含聊天模板。"), "",
        "分位数用最近秩。以下各格依次为 **最小／P25／中位数／P75／P90／P99／最大**。", "",
    ]

    def dist(values):
        return " / ".join(f"{n:,}" for n in distributions(values))

    def table(title, views, fields, *, forks_only=False):
        header = ["幕", "位置", "样本数", *(label for label, _ in fields)]
        lines.extend([f"## {title}", "", "| " + " | ".join(header) + " |",
                      "|" + "|".join(["---", "---", *(["---:"] * (len(header) - 2))]) + "|"])
        for act in ACTS:
            for view in views:
                rows = page_samples(samples, act, view, forks_only=forks_only)
                if not rows:
                    continue
                cells = [dist([func(p) for p in rows]) for _, func in fields]
                lines.append(f"| {act} | {view} | {len(rows):,} | " + " | ".join(cells) + " |")
        lines.append("")

    base = [(f"{label}行数", lambda p, key=key: p["compressed"][key])
            for label, key in (("前半程", "front"), ("后半程", "back"), ("合计", "total"))]
    table("列全所需行数与 token", VIEWS, [*base, ("区块 token", lambda p: p["tokens"]), ("完整路径数", lambda p: p["paths"])])
    table("中途实际岔路页（只计普通出口 ≥ 2）", VIEWS[1:],
          [*base, ("区块 token", lambda p: p["tokens"])], forks_only=True)
    raw = [(f"{label}行数", lambda p, key=key: p["raw"][key])
           for label, key in (("前半程", "front"), ("后半程", "back"), ("合计", "total"))]
    table("不压缩的对照", VIEWS, [*raw, ("区块 token", lambda p: p["tokens_raw"])])
    table("进一步合并两房的统计估计", VIEWS, [
        ("单房合计", lambda p: p["compressed"]["total"]), ("两房合计", lambda p: p["two_rooms"]["total"]),
        ("同页少列行数", lambda p: p["compressed"]["total"] - p["two_rooms"]["total"])])
    lines.extend(["## 上限与列全比例", "",
                  "第一张表的 N 是整页候选行数上限。制定页分母是地图数；中途分母是该行实际岔路节点数。",
                  "第二张表的 N 是每段上限。两张表均用于估计容量；正常紧凑选路页不截断候选。", "",
                  f"![整页候选上限与列全比例]({os.path.relpath(data_dir / '列全比例.svg', DOC.parent)})", ""])
    for per_section in (False, True):
        lines.extend([f"### {'每段' if per_section else '整页'}上限", "",
                      "| 幕 | 位置 | 分母 | " + " | ".join(str(n) for n in CAPS) + " |",
                      "|---|---|---:|" + "---:|" * len(CAPS)])
        for act in ACTS:
            for view in VIEWS:
                selected = page_samples(samples, act, view, forks_only=view != VIEWS[0])
                if not selected:
                    continue
                values = [max(p["compressed"][k] for k in ("front", "back", "whole")) if per_section
                          else p["compressed"]["total"] for p in selected]
                proportions = " | ".join(f"{hit / len(values):.1%}" for hit in cap_hits(values))
                lines.append(f"| {act} | {view} | {len(values):,} | {proportions} |")
        lines.append("")

    lines.extend(["## 限额候选对照：遗漏最多的三张图", "",
                  "以每段 10 行且使用排序窗口的候选作对照，按制定页遗漏的完整物理路径数排序；相同地图只列一次。每例展示一条遗漏路线中篝火数最多的路线。", ""])
    for i, entry in enumerate(examples, 1):
        m = entry["sample"]
        png = Path(entry["png"])
        relative = os.path.relpath(png, DOC.parent)
        details = relative.removesuffix(".png") + ".missing.json"
        by_chest = "、".join(f"宝({p[0]},{p[1]})：{n:,}" for p, n in entry["omitted_by_chest"])
        lines.extend([f"### 例 {i}：{ZH[m['character']]} A{m['ascension']}、种子 {m['seed']}、第 {m['act']} 幕", "",
                      f"限额候选覆盖 **{entry['default_covered']:,}/{entry['total']:,}** 条，遗漏 {entry['omitted']:,} 条。按宝箱分布：{by_chest}。",
                      "这条路线：" + "、".join(f"{k}{v}" for k, v in entry["example_counts"].items())
                      + f"；全图单条路线最多 {entry['example_max_fires']} 个火。", "",
                      "```text", entry["example"], "```", "",
                      f"![例 {i} 的公开地图]({relative})", "", f"[全部遗漏路线坐标]({details})", ""])

    lines.extend(coverage_summary(samples))
    if preview:
        lines.extend(["## 容量对照样例：原生图加限额候选与单房列全", "",
                      ("铁甲战士 A0、种子 1。同一局真实请求与实验排版配对：实验版去掉「原生路线」，替换为列全候选，"
                       "保留其余局面和动作，按实验版候选刷新本步规则。范例不发模型，也不改变实际对局。"
                       "下列 token 含 Qwen3.8-27B 聊天模板、system 和 user。"), "",
                      "| 页 | 层数 | 限额对照 token | 列全 token | 限额 → 列全行数 |", "|---|---:|---:|---:|---:|"])
        names = ("制定计划", "第一个岔路口", "后段岔路口")
        for name, p in zip(names, preview, strict=True):
            lines.append(f"| {name} | {p['floor']} | {p['default']['tokens']:,} | {p['variant']['tokens']:,} | "
                         f"{p['default_rows']} → {p['variant_rows']} |")
        for name, p in zip(names, preview, strict=True):
            lines.extend(["", f"### {name}（第 {p['floor']} 层）", ""])
            for mode, label in (("default", "对照：原生路线＋限额候选"), ("variant", "实验：去掉原生路线、候选列全")):
                version = p[mode]
                lines.extend([f"#### {label}（{version['tokens']:,} token）", ""])
                for message in version["messages"]:
                    lines.extend([f"**{message['role']}**", "", "```text", message["content"].removesuffix("\n"), "```", ""])
    lines.extend(["## 复现", "", "```sh",
                  "uv run --no-sync python scripts/compact_route_coverage_stats.py --workers 16",
                  "uv run --no-sync python scripts/compact_route_coverage_stats.py --preview", "```", ""])
    return "\n".join(lines)


def coverage_summary(samples) -> list[str]:
    front = [m["pages"][VIEWS[0]][0] for m in samples]
    saved = sum(p["compressed"]["total"] - p["two_rooms"]["total"] for p in front)
    baseline = sum(p["compressed"]["total"] for p in front)
    return ["## 默认排版", "",
            ("紧凑选路页默认在宝箱处分两段，合并单房及两房分岔，列全候选，不设行数上限。"
             "无有效宝箱截面时用全程单段；飞鞋候选按需单独展开，共用分段、压缩与计数规则。"), "",
            f"样本中，两房合并在制定页节省 {saved:,}/{baseline:,} 行（{saved / baseline:.1%}）。", ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    parser.add_argument("--start-seed", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--preview", action="store_true", help="读取已生成统计，再生成三页对照及报告")
    args = parser.parse_args()
    if args.seeds < 1 or args.start_seed < 0:
        parser.error("种子数须为正，起始种子不能为负")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args.data.mkdir(parents=True, exist_ok=True)
    if args.preview:
        samples = [json.loads(line) for line in (args.data / "samples.jsonl").read_text().splitlines()]
        examples = json.loads((args.data / "extremes.json").read_text())
        preview = collect_preview()
        dump_json(args.data / "preview.json", preview)
        DOC.write_text(report(samples, examples, preview, args.data), encoding="utf-8")
        print(DOC)
        return
    samples = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, (args.data / "samples.jsonl").open("w", encoding="utf-8") as stream:
        work = pool.map(analyse_seed, range(args.start_seed, args.start_seed + args.seeds))
        for i, rows in enumerate(work, 1):
            samples.extend(rows)
            stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            if i % 20 == 0 or i == args.seeds:
                stream.flush()
                print(f"{i}/{args.seeds} 种子；{len(samples)} 张地图", flush=True)
    examples = [extreme_example(row, args.data, i) for i, row in enumerate(select_extremes(samples), 1)]
    dump_json(args.data / "extremes.json", examples)
    write_cap_curve(samples, args.data / "列全比例.svg")
    DOC.write_text(report(samples, examples, [], args.data), encoding="utf-8")
    print(DOC)


if __name__ == "__main__":
    main()
