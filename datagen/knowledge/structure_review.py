"""准备完整的独审材料；短分页避开read工具的单次输出截断，不调用模型。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datagen.knowledge import structure as s


def write_transport(packet: dict[str, Any], directory: Path) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(packet, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (directory / "packet.json").write_text(raw + "\n")
    parts = []
    for start in range(0, len(raw), 4096):
        path = directory / f"part_{len(parts):03d}.txt"
        path.write_text(raw[start : start + 4096])
        parts.append(str(path))
    manifest = {
        "parts": parts,
        "characters": len(raw),
        "utf8_bytes": len(raw.encode()),
        "records": len(packet.get("records", packet.get("items", []))),
    }
    s.save(directory / "transport.json", manifest)
    return manifest


def prepare() -> dict[str, Any]:
    records = s.load(s.OUTPUT / "records.json")
    results = {}
    groups = {
        "characters_terms": {"character_basics", "terms"},
        "world": {"enemy_locations", "map_contents", "encounter_rules"},
    }
    for label, categories in groups.items():
        refs: dict[tuple[str, int, int], dict[str, Any]] = {}
        rows = []
        for record in records:
            if record["category"] not in categories:
                continue
            ids = []
            for evidence in record["metadata"]["sources"]:
                key = evidence["path"], evidence["start_line"], evidence["end_line"]
                if key not in refs:
                    refs[key] = {"source_id": f"s{len(refs) + 1}", **evidence}
                ids.append(refs[key]["source_id"])
            rows.append(
                {k: record[k] for k in ("id", "title", "text", "qa", "exam")}
                | {
                    "source_ids": ids,
                    "engine_checks": record["metadata"].get("engine_checks"),
                }
            )
        prose = json.dumps(rows, ensure_ascii=False)
        names = []
        for category in ("cards", "relics", "potions", "monsters"):
            for entity in s.load(s.ROOT / f"gamedb/v0.111.0/{category}.json"):
                zh = entity["name"].get("zhs")
                if zh and zh in prose:
                    names.append({"id": entity["id"], **entity["name"]})
        packet: dict[str, Any] = {
            "version": "v0.111.0",
            "system_prompt": s.SYSTEM,
            "records": rows,
            "sources": list(refs.values()),
            "name_mappings_only": names,
        }
        if label == "world":
            world = s.load(s.OUTPUT / "world.json")
            packet["production_inventory"] = {
                k: world["inventory"][k]
                for k in ("combat_origin_graph", "event_locations")
            }
            for edge in world["inventory"]["combat_origin_graph"]["edges"]:
                for evidence in s.checked_sources(edge["sources"]):
                    key = evidence["path"], evidence["start_line"], evidence["end_line"]
                    if key not in refs:
                        refs[key] = {"source_id": f"s{len(refs) + 1}", **evidence}
            packet["sources"] = list(refs.values())
            packet["combat_origin_execution_checks"] = world["verification"][
                "combat_origin_checks"
            ]
        results[label] = write_transport(packet, s.OUTPUT / "review_packets" / label)
    s.save(s.OUTPUT / "review_packets" / "manifest.json", results)
    return results


if __name__ == "__main__":
    print(json.dumps(prepare(), ensure_ascii=False, indent=2))
