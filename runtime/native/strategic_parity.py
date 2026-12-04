"""30个独立Rust建局与原生公开页逐字对拍；固定每角色来源前10局。"""

from __future__ import annotations

import argparse
import difflib
import gzip
import json
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

W = Path(__file__).resolve().parents[1]
S = W.parent / "native-strategy"
sys.path[:0] = [str(S), os.environ.get("AD_STRATEGIC_RUST_PYTHON", str(W / "out/combat-runtime/python"))]
sts2_rs: Any = import_module("sts2_rs")
from sim.actions import prepare_actions
from sim.compact_view import format_compact_text, parse_compact_text
from sim.descriptions import _id
from sim.env import SpireEnv
from sim.map_view import public_map_from_env
from sim.native_strategic import NativeStrategicAdapter
from sim.strategic import _cards
from sim.strategic_presentation import visible_snapshot


def canonical_graph(graph):
    return {
        "name": graph.name,
        "boss_names": sorted((list(p), v) for p, v in graph.boss_names.items()),
        "current": list(graph.current) if graph.current else None,
        "nodes": sorted(
            (list(p), n.kind, sorted(list(q) for q in n.children))
            for p, n in graph.nodes.items()
        ),
        "flight_charges_left": graph.flight_charges_left,
    }


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def reason(a, b):
    text = "\n".join(a + b)
    if "层数" in text:
        return "层数基准：原生从1记，封装从0记；适配器必须减1"
    if any("→" in line or "路线候选" in line for line in a + b):
        return "公开地图或路线候选排序／合并差异（原始图另存供核对）"
    if any("当前决策" in line for line in a + b):
        return "页面标题／决策字段排序差异"
    return "中文描述／牌面／选项文字差异；两侧原文和原生公开变量均已保留"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-character", type=int, default=10)
    p.add_argument("--only-key")
    args = p.parse_args()
    base = Path(os.environ.get("AD_STRATEGIC_BASE", str(W / "out/strategic-pages")))
    jobs = json.loads((base / "source150-panel.json").read_text())
    selected = []
    for role in ("DEFECT", "REGENT", "SILENT"):
        selected.extend(
            [j for j in jobs if j["character"] == role][: args.per_character]
        )
    if args.only_key:
        selected = [j for j in jobs if j["key"] == args.only_key]
    adapter = NativeStrategicAdapter(
        W / "out/game/res/localization/zhs",
        vocabulary=tuple(
            (W / "upstream/game-v0.111.0/engine/catalog/vocab.txt")
            .read_text()
            .splitlines()
        ),
    )
    results = []
    for job in selected:
        path = base / "raw" / job["key"] / "decisions.jsonl.gz"
        with gzip.open(path, "rt") as f:
            row = json.loads(next(f))
        assert row["decision"] == "EVENT" and row["public_details"]["context"] == "NEOW"
        role = {"DEFECT": "Defect", "REGENT": "Regent", "SILENT": "Silent"}[
            row["character"]
        ]
        # 两侧分别由各自引擎的正常初始化创建；从未把Native dict交给Rust渲染器。
        tool_mode=bool(os.environ.get('AD_STRATEGIC_TOOL_PARITY'))
        if tool_mode:
            from strategic_json_host import JsonHost
            host=JsonHost(job['key']+'-parity-start')
            try:
                host.obs({'op':'reset','mode':'run','character':job['character'],'seed':job['seed'],
                          'ascension':job['ascension'],'obs_format':{'DEFECT':19,'REGENT':20,'SILENT':23}[job['character']],
                          'labels':True,'snapshots':True,'route_summary':True,'loop_cut':False,'stall_turns':0})
                host.json('strategic_tools_enable')
                current=host.public_row(job['key'],job['character'],job['ascension'],job['seed'],0)
                if current['state']['run']!=row['state']['run']:
                    raise RuntimeError('独立原生开局与来源初始状态不同')
                row={**current,'tool_mode':True}
            finally:
                host.close()
        env = SpireEnv().reset(0, role, row["ascension"], mode="agent",player_choices=tool_mode)
        env.rm = sts2_rs.RunManager(
            string_seed=row["seed"],
            character=role,
            ascension_level=row["ascension"],
            neow_start=True,
            player_choices=tool_mode,
            mode="agent",
            game_version="v0.111.0",
        )
        env._ancient_entries = {}
        env._remember_ancient_entry()
        rm = env.rm
        assert rm is not None
        native_graph = canonical_graph(adapter.graph(row, set()))
        rust_graph = canonical_graph(public_map_from_env(env, full=True))
        run = row["state"]["run"]
        native_state = {
            "hp": run["hp"],
            "max_hp": run["max_hp"],
            "gold": run["gold"],
            "deck": [(c["id"], bool(c["up"])) for c in run["deck"]],
            "neow_offers": [
                c[1].rsplit(".", 1)[-1]
                for c in row["state"]["choices"]
                if c[0] == "event"
            ],
            "map": native_graph,
        }
        rust_cards = _cards(rm.master_deck_detailed(), rm.master_deck_enchantments())
        rust_state = {
            "hp": rm.current_hp,
            "max_hp": rm.max_hp,
            "gold": rm.gold,
            "deck": [(_id(c["id"]), bool(c["upgraded"])) for c in rust_cards],
            "neow_offers": list(rm.neow_offers()),
            "map": rust_graph,
        }
        fields = {k: native_state[k] == rust_state[k] for k in native_state}
        if tool_mode:
            from sim.native_strategic_game import NativeStrategicGame
            from sim.strategic_rust_game import RustStrategicGame
            native_game=NativeStrategicGame(None,adapter,lambda _step,row=row:row)
            native_snapshot=visible_snapshot(native_game.surface().snapshot)
            native_text=format_compact_text({'公开局面':native_snapshot})
            assert parse_compact_text(native_text)=={'公开局面':native_snapshot}
            rust_snapshot=visible_snapshot(RustStrategicGame(env).surface().snapshot)
            rust_text=format_compact_text({'公开局面':rust_snapshot})
            assert parse_compact_text(rust_text)=={'公开局面':rust_snapshot}
        else:
            menu = prepare_actions(env, map_layout="compact", full_plan_map=True)
            native_text = adapter.render(row).text
            rust_text = format_compact_text({"公开局面": menu.snapshot})
        diff = "".join(
            difflib.unified_diff(
                rust_text.splitlines(True),
                native_text.splitlines(True),
                fromfile="Rust",
                tofile="native",
            )
        )
        changes = []
        a, b = rust_text.splitlines(), native_text.splitlines()
        for tag, i, j, u, v in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
            if tag != "equal":
                changes.append(
                    {
                        "rust_lines": [i + 1, j],
                        "native_lines": [u + 1, v],
                        "rust": a[i:j],
                        "native": b[u:v],
                        "reason": reason(a[i:j], b[u:v]),
                    }
                )
        out = base / "parity30" / job["key"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "rust.txt").write_text(rust_text)
        (out / "native.txt").write_text(native_text)
        (out / "diff.txt").write_text(diff)
        save(
            out / "states.json",
            {"native": native_state, "rust": rust_state, "matching_fields": fields},
        )
        save(out / "native-public-details.json", row["public_details"])
        comparison = {
            "key": job["key"],
            "character": row["character"],
            "seed": row["seed"],
            "same_scene": all(fields.values()),
            "matching_fields": fields,
            "text_equal": not diff,
            "changes": changes,
            "rust_src_hash": sts2_rs.src_hash(),
        }
        save(out / "comparison.json", comparison)
        results.append(comparison)
        print(
            json.dumps({k: comparison[k] for k in ("key", "same_scene", "text_equal")}),
            flush=True,
        )
    save(
        base / "parity30-summary.json",
        {
            "selection": "正式来源每角色前10局的初始涅奥；按公开状态判同局面，不按文本是否一致筛选",
            "count": len(results),
            "same_scene": sum(r["same_scene"] for r in results),
            "text_equal": sum(r["text_equal"] for r in results),
            "rows": results,
        },
    )


if __name__ == "__main__":
    main()
