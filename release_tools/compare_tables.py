"""比较内容数据库，仅输出键与字段计数，不输出文本正文。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from release_tools.steam_tables import write_json


def differences(left: Any, right: Any, path: str = "$") -> Counter[str]:
    result: Counter[str] = Counter()
    if isinstance(left, dict) and isinstance(right, dict):
        for key in left.keys() | right.keys():
            field = f"{path}.{key}"
            if key not in left:
                result[field + " [added]"] += 1
            elif key not in right:
                result[field + " [missing]"] += 1
            else:
                result.update(differences(left[key], right[key], field))
    elif left != right:
        result[path] += 1
    return result


def compare(reference: Path, rebuilt: Path) -> dict[str, Any]:
    report = {}
    for table in ("cards", "relics", "potions", "powers", "monsters", "events", "encounters", "misc", "terms"):
        left = json.loads((reference / f"{table}.json").read_text())
        right = json.loads((rebuilt / f"{table}.json").read_text())
        groups = {table: (left, right)}
        if table == "misc":
            groups = {f"misc.{key}": (left.get(key, []), right.get(key, [])) for key in left.keys() | right.keys()}
        elif table == "terms":
            groups = {"terms": (left["terms"], right["terms"])}
        for group, (a, b) in groups.items():
            def index(rows):
                return {(r.get("category", "") + ":" if table == "terms" else "") + r["id"]: r for r in rows}
            aa, bb = index(a), index(b)
            shared = aa.keys() & bb.keys()
            fields: Counter[str] = Counter()
            equal = 0
            for key in shared:
                delta = differences(aa[key], bb[key])
                equal += not delta
                fields.update(delta)
            report[group] = {"reference": len(aa), "rebuilt": len(bb), "shared": len(shared), "equal_rows": equal, "missing_keys": sorted(aa.keys() - bb.keys()), "added_keys": sorted(bb.keys() - aa.keys()), "field_differences": dict(sorted(fields.items()))}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, compare(args.reference, args.rebuilt))


if __name__ == "__main__":
    main()
