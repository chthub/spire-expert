"""静态列出展示层的开发审计调用；不运行游戏、不导入模型或游戏模块。

这是源码调用点清单，不代表某局已触发这些回退。实际触发记录由
sim.render_audit.capture_fallbacks 收集，再按 category 与本清单关联。
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

SOURCE_FILES = (
    "sim/descriptions.py",
    "sim/display_context.py",
    "sim/strategic.py",
    "sim/observation.py",
    "sim/visible_context.py",
    "sim/decision_view.py",
)
CLONE_COMPUTED_CATEGORIES = frozenset({"rest_heal_clone", "smith_count_clone"})


def _call_names(tree: ast.Module) -> set[str]:
    """只识别直接函数调用及从审计模块导入的别名，不匹配任意同名方法。"""
    names = {"note_fallback"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "sim.render_audit":
            names.update(alias.asname or alias.name for alias in node.names if alias.name == "note_fallback")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "sim.render_audit":
                    names.add((alias.asname or alias.name) + ".note_fallback")
        elif isinstance(node, ast.ImportFrom) and node.module == "sim":
            names.update((alias.asname or alias.name) + ".note_fallback"
                         for alias in node.names if alias.name == "render_audit")
    return names


def _argument(call: ast.Call, name: str) -> ast.expr | None:
    if name == "category" and call.args:
        return call.args[0]
    return next((keyword.value for keyword in call.keywords if keyword.arg == name), None)


def _value(node: ast.expr | None, *, default: str) -> tuple[str, str | None]:
    if node is None:
        return default, None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, None
    return "动态", ast.unparse(node)


def inventory(root: str | Path | None = None) -> dict[str, Any]:
    """读取固定展示层源文件，返回可 JSON 序列化的按 category 分组清单。

    动态参数以“动态”标记，并另存对应 AST 表达式；不求值、不猜运行结果。
    root 默认是仓库根目录，可显式指定以扫描测试夹具或另一个工作副本。
    """
    base = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    categories: dict[str, Any] = {}
    for relative in SOURCE_FILES:
        tree = ast.parse((base / relative).read_text(encoding="utf-8"), filename=relative)
        names = _call_names(tree)
        calls = sorted((node for node in ast.walk(tree) if isinstance(node, ast.Call)
                        and isinstance(node.func, (ast.Name, ast.Attribute))
                        and ast.unparse(node.func) in names), key=lambda node: (node.lineno, node.col_offset))
        for call in calls:
            site: dict[str, Any] = {}
            for field in ("category", "entity", "detail"):
                value, expression = _value(_argument(call, field), default="动态" if field == "category" else "")
                site[field] = value
                if expression is not None:
                    site[field + "_expression"] = expression
            site["source"] = {"path": relative, "line": call.lineno, "column": call.col_offset + 1,
                              "end_line": call.end_lineno, "end_column": call.end_col_offset + 1 if call.end_col_offset is not None else None}
            category = site["category"]
            computed = category in CLONE_COMPUTED_CATEGORIES
            group = categories.setdefault(category, {
                "classification": "clone_computed" if computed else "static_or_missing",
                "classification_label": "已由clone求出真实值的来源" if computed else "静态回退/缺失来源",
                "sites": [],
            })
            group["sites"].append(site)
    categories = dict(sorted(categories.items()))
    summary: dict[str, int] = {"category_count": len(categories),
                               "callsite_count": sum(len(group["sites"]) for group in categories.values())}
    for classification in ("clone_computed", "static_or_missing"):
        groups = [group for group in categories.values() if group["classification"] == classification]
        summary[classification + "_category_count"] = len(groups)
        summary[classification + "_callsite_count"] = sum(len(group["sites"]) for group in groups)
    return {"files": list(SOURCE_FILES), "summary": summary, "categories": categories}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="开发侧 JSON 清单路径；省略时输出到 stdout")
    args = parser.parse_args()
    report = json.dumps(inventory(), ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(report, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
