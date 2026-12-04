"""补齐小型公共依赖及交叉引用实体名称；不生成讲解，不请求模型。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from datagen.knowledge import source

ROOT = Path(__file__).resolve().parents[2]


def names_and_dependencies(material: dict[str, Any]) -> None:
    names = {}
    for category in ("cards", "relics", "potions", "monsters", "powers"):
        for row in json.loads((ROOT / f"gamedb/v0.111.0/{category}.json").read_text()):
            names[row["id"]] = row["name"]
    code = "\n".join(e["code"] for e in material["evidence"])
    referenced = set()
    for token in re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", code):
        canonical = re.sub(r"(?<!^)(?=[A-Z][a-z])", "_", token).upper()
        if canonical in names:
            referenced.add(canonical)
    material["referenced_names"] = {key: names[key] for key in sorted(referenced)}
    if re.search(r"RandomBranch|random_branch", code):
        shared = source._fn(source.CORE + "monster_ai.rs", "resolve_random_branch")
        identity = (shared["path"], shared["start_line"], shared["end_line"])
        if not any(
            (e["path"], e["start_line"], e["end_line"]) == identity
            for e in material["evidence"]
        ):
            material["evidence"].append({"id": "shared_weighted_picker", **shared})
