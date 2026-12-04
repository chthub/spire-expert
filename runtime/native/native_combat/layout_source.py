"""直接复用原回合排版定义，加载选定的纯函数，不导入模拟器与重放入口。"""

from __future__ import annotations

import ast
import hashlib
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from os import environ
from pathlib import Path
from types import ModuleType
from typing import Any

PARTS = {
    "sim/combat_preview_faces.py": (
        "DAMAGE",
        "BLOCK",
        "DEV_TEXT",
        "AFFIX",
        "ENERGY",
        "DUP_PUNCT",
        "PLACEHOLDER",
        "audit_public_text",
        "clean_face",
        "put_value",
    ),
    "scripts/combat_decision_trace.py": ("card_name",),
    "scripts/combat_turn_preview.py": (
        "pack",
        "effects",
        "face",
        "Page",
        "page_round",
        "Board",
    ),
}


def names(node: ast.stmt) -> set[str]:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {target.id for target in node.targets if isinstance(target, ast.Name)}
    return set()


def load(source: Path) -> ModuleType:
    """源目录显式传入；所有排版函数与常量都来自同源文件，保留文件SHA。"""
    selected = []
    provenance = {}
    for relative, required in PARTS.items():
        path = source / relative
        raw = path.read_bytes()
        tree = ast.parse(raw, filename=str(path))
        body = [node for node in tree.body if names(node).intersection(required)]
        found = set().union(*(names(node) for node in body))
        if found != set(required):
            raise ValueError(f"纯排版定义变化：{relative}: {found ^ set(required)}")
        provenance[relative] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "names": list(required),
        }
        selected.append((path, body))
    digest = hashlib.sha256(repr(provenance).encode()).hexdigest()[:16]
    name = "native_combat_layout_" + digest
    if name in sys.modules:
        return sys.modules[name]
    module = ModuleType(name)
    module.__file__ = __file__
    module.__dict__.update(
        Counter=Counter,
        dataclass=dataclass,
        field=field,
        re=re,
        environ=environ,
        Any=Any,
        SOURCE_MANIFEST=provenance,
    )
    sys.modules[name] = module
    try:
        for path, body in selected:
            unit = ast.Module(
                body=[*ast.parse("from __future__ import annotations").body, *body],
                type_ignores=[],
            )
            exec(compile(unit, str(path), "exec"), module.__dict__)  # noqa: S102 — 仅编译受控项目源中已列名的排版定义
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module
