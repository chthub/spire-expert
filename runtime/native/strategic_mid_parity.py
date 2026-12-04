"""真实导入Rust的中段战略页对拍；导入失败与文字差异分别落盘。"""

from __future__ import annotations

import argparse
import difflib
import gzip
import json
import os
import shutil
import sys
from functools import cache
from pathlib import Path
from typing import Any, cast

W = Path(__file__).resolve().parents[1]
S = W.parent / "native-strategy"
sys.path[:0] = [os.environ.get("AD_STRATEGIC_RUST_PYTHON", str(W / "out/strategic-rust/python")), str(S)]
import sts2_rs
from sim.actions import prepare_actions
from sim.compact_view import format_compact_text, parse_compact_text
from sim.descriptions import _id
from sim.native_checkpoint import with_public_second_boss
from sim.native_run_import import NativeRunImportError, import_native_run
from sim.native_strategic import NativeStrategicAdapter
from sim.strategic import _cards
from sim.strategic_presentation import visible_snapshot
from strategic_mid_eligibility import QUOTAS, unsupported_reason

# 隔离的PyO3诊断扩展没有完整stub；运行时仍调用真实扩展。
RS_API = cast(Any, sts2_rs)

BASE = Path(
    os.environ.get("AD_STRATEGIC_BASE", str(W / "out/strategic-pages/revision3"))
)


@cache
def canonical_card_id(identifier):
    # 使用引擎卡牌解析器统一内部别名，卡牌身份不按中文同名近似比较。
    registry = RS_API.RunManager(
        string_seed="VR0JD11AVL",
        character="Defect",
        neow_start=False,
        mode="agent",
        game_version="v0.111.0",
    )
    missing = registry.debug_set_master_deck([{"id": identifier, "upgraded": False}])
    if missing:
        raise ValueError("卡牌ID无法被Rust解析:" + identifier)
    card = _cards(registry.master_deck_detailed(), registry.master_deck_enchantments())[
        0
    ]
    return _id(card["id"])


@cache
def battle_context(key):
    from strategic_pages import public_battles
    raw=BASE/'raw'/key
    with gzip.open(raw/'decisions.jsonl.gz','rt') as stream:
        records=[json.loads(line) for line in stream]
    return public_battles(raw,records,json.loads((raw/'result.json').read_text()))[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument('--extra-rewards',type=int,default=0)
    args = parser.parse_args()
    quotas={**QUOTAS,'REWARDS':QUOTAS['REWARDS']+args.extra_rewards}
    adapter = NativeStrategicAdapter(
        W / "out/game/res/localization/zhs",
        vocabulary=tuple(
            (W / "upstream/game-v0.111.0/engine/catalog/vocab.txt")
            .read_text()
            .splitlines()
        ),
    )
    jobs = json.loads((BASE / "source150-panel.json").read_text())
    out = Path(os.environ.get("AD_STRATEGIC_MID_LOCAL", "local/local-strategic-mid"))
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    excluded = []
    for role in ("DEFECT", "REGENT", "SILENT"):
        selected = {}
        for job in jobs:
            if job["character"] != role:
                continue
            with gzip.open(BASE / "raw" / job["key"] / "decisions.jsonl.gz", "rt") as f:
                rows = [json.loads(line) for line in f]
            checkpoint_path = (
                BASE / "raw" / job["key"] / "pre-room-checkpoints.jsonl.gz"
            )
            with gzip.open(checkpoint_path, "rt") as f:
                checkpoints = {
                    checkpoint["before_step"]: checkpoint
                    for checkpoint in map(json.loads, f)
                }
            rows = [
                with_public_second_boss(
                    row, checkpoints.get(row.get("pre_room_checkpoint_step"))
                )
                for row in rows
            ]
            for row in rows:
                row["_pre_room_checkpoint"] = checkpoints.get(
                    row.get("pre_room_checkpoint_step")
                )
            for row in rows:
                if row["state"]["run"]["floor"] < 5:
                    continue
                category = row["decision"]
                if category == "CARD_SELECT":
                    method = (
                        (row["public_details"].get("select_info") or {}).get("method")
                        or ""
                    ).lower()
                    category = next(
                        (
                            category
                            for key, category in (
                                ("upgrade", "UPGRADE"),
                                ("removal", "REMOVE"),
                                ("transform", "TRANSFORM"),
                                ("enchant", "ENCHANT"),
                            )
                            if key in method
                        ),
                        "OTHER_SELECT",
                    )
                if category not in {
                    "MAP",
                    "CARD_REWARD",
                    "REWARDS",
                    "SHOP",
                    "REST_SITE",
                    "UPGRADE",
                    "REMOVE",
                    "TRANSFORM",
                    "ENCHANT",
                    "EVENT",
                }:
                    continue
                if reason := unsupported_reason(row):
                    excluded.append(
                        {
                            "key": row["key"],
                            "step": row["step"],
                            "character": role,
                            "category": category,
                            "status": "unimportable",
                            "reason": reason,
                        }
                    )
                    continue
                if len(selected.setdefault(category, [])) < quotas.get(category, 0):
                    selected[category].append((job, row))
            if all(
                len(selected.get(category, [])) == quota
                for category, quota in quotas.items()
            ):
                break
        for category, group in selected.items():
            for job, row in group:
                cases.append((job, category, row))
    (out / "selection-plan.json").write_text(
        json.dumps(
            {
                "quotas_per_character": quotas,
                "eligible_cases": len(cases),
                "excluded": excluded,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    if export_path:=os.environ.get('AD_STRATEGIC_MID_EXPORT_CASES'):
        with gzip.open(export_path,'wt') as stream:
            for job,category,row in cases[:args.limit]:
                stream.write(json.dumps({'job':job,'category':category,'row':row},ensure_ascii=False)+'\n')
        return
    live_rows={}
    if live_path:=os.environ.get('AD_STRATEGIC_LIVE_ROWS'):
        with gzip.open(live_path,'rt') as stream:
            live_rows={(record['key'],record['step']):record for record in map(json.loads,stream)}
    results = []
    for job, category, row in cases[: args.limit]:
        if live_rows:
            checkpoint=row.get('_pre_room_checkpoint')
            original=row
            row=live_rows[(row['key'],row['step'])]
            row['_pre_room_checkpoint']=checkpoint
            if row.get('capture_error'):
                row=original
                row['_capture_error']=live_rows[(row['key'],row['step'])]['capture_error']
        name = job["key"] + "-" + str(row["step"])
        result = {
            "key": job["key"],
            "step": row["step"],
            "character": row["character"],
            "category": category,
            "rust_hash": RS_API.src_hash(),
        }
        try:
            if row.get('_capture_error'):
                raise RuntimeError(row['_capture_error'])
            tool_mode=bool(os.environ.get('AD_STRATEGIC_TOOL_PARITY'))
            if tool_mode:
                row={**row,'tool_mode':True}
            checkpoint = row.get("_pre_room_checkpoint")
            if checkpoint is None:
                raise ValueError("中段缺少进房前存档")
            result["checkpoint_step"] = checkpoint["before_step"]
            env = import_native_run(row, adapter, pre_room_checkpoint=checkpoint)
            rm = env.rm
            assert rm is not None
            run = row["state"]["run"]
            checks = {
                "hp": rm.current_hp == run["hp"],
                "max_hp": rm.max_hp == run["max_hp"],
                "gold": rm.gold == run["gold"],
                "deck_ids": [
                    (_id(c["id"]), bool(c["upgraded"]))
                    for c in _cards(
                        rm.master_deck_detailed(), rm.master_deck_enchantments()
                    )
                ]
                == [(canonical_card_id(c["id"]), bool(c["up"])) for c in run["deck"]],
            }
            if not all(checks.values()):
                result.update(
                    status="unimportable", reason="入场字段恢复不一致", checks=checks
                )
            else:
                if tool_mode:
                    from sim.native_strategic_game import NativeStrategicGame
                    from sim.strategic_rust_game import RustStrategicGame
                    summaries=battle_context(job['key'])
                    battle=summaries.get((row['map']['act'],row['state']['run']['floor']))
                    env.compact_finished_battle=lambda battle=battle:battle
                    rust=RustStrategicGame(env).surface()
                    native_game=NativeStrategicGame(None,adapter,lambda _step,row=row:row)
                    native_game.battle_summaries=summaries
                    result['public_battle_context']=battle is not None
                    native_snapshot=visible_snapshot(native_game.surface().snapshot)
                    native_text=format_compact_text({'公开局面':native_snapshot})
                    assert parse_compact_text(native_text)=={'公开局面':native_snapshot}
                    rust_snapshot=visible_snapshot(rust.snapshot)
                    rust_text=format_compact_text({'公开局面':rust_snapshot})
                    assert parse_compact_text(rust_text)=={'公开局面':rust_snapshot}
                else:
                    menu = prepare_actions(env, map_layout="compact", full_plan_map=False)
                    native_text = adapter.render(row).text
                    rust_text = format_compact_text({"公开局面": menu.snapshot})
                equal = native_text == rust_text
                result.update(status="equal" if equal else "different", checks=checks)
                (out / (name + ".rust.txt")).write_text(rust_text)
                (out / (name + ".native.txt")).write_text(native_text)
                (out / (name + ".diff.txt")).write_text(
                    "".join(
                        difflib.unified_diff(
                            rust_text.splitlines(True),
                            native_text.splitlines(True),
                            fromfile="Rust",
                            tofile="Native",
                        )
                    )
                )
        except NativeRunImportError as exc:
            result.update(status="unimportable", reason=f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001 -- 未知错误单列，不能算作无法导入。
            result.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        (out / "audit.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n"
        )
    if not os.environ.get("AD_STRATEGIC_MID_KEEP_LOCAL"):
        shutil.copytree(out, BASE / "mid-parity", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
