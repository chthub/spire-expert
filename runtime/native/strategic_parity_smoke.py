"""先验证独立 Rust 建局与原生公开输入的同局面比较入口。"""

import difflib
import gzip
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

W = Path(__file__).resolve().parents[1]
S = W.parent / "native-strategy"
sys.path[:0] = [str(S), str(W / "out/combat-runtime/python")]
sts2_rs: Any = import_module("sts2_rs")
from sim.actions import prepare_actions
from sim.compact_view import format_compact_text
from sim.env import SpireEnv
from sim.native_strategic import NativeStrategicAdapter

path = W / "out/strategic-pages/raw/custom-DEFECT-A10-VR0JD11AVL/decisions.jsonl.gz"
with gzip.open(path, "rt") as f:
    row = json.loads(next(f))
role = {"DEFECT": "Defect", "REGENT": "Regent", "SILENT": "Silent"}[row["character"]]
e = SpireEnv().reset(0, role, row["ascension"], mode="agent")
e.rm = sts2_rs.RunManager(
    string_seed=row["seed"],
    character=role,
    ascension_level=row["ascension"],
    neow_start=True,
    mode="agent",
    game_version="v0.111.0",
)
e._ancient_entries = {}
e._remember_ancient_entry()
menu = prepare_actions(e, map_layout="compact", full_plan_map=True)
native = NativeStrategicAdapter(W / "out/game/res/localization/zhs", vocabulary=tuple((W / "upstream/game-v0.111.0/engine/catalog/vocab.txt").read_text().splitlines())).render(row)
rust_text = format_compact_text({"公开局面": menu.snapshot})
out = W / "out/strategic-pages/parity-smoke"
out.mkdir(exist_ok=True)
(out / "rust.txt").write_text(rust_text)
(out / "native.txt").write_text(native.text)
(out / "diff.txt").write_text(
    "".join(
        difflib.unified_diff(
            rust_text.splitlines(True),
            native.text.splitlines(True),
            fromfile="Rust",
            tofile="native",
        )
    )
)
(out / "rust-snapshot.json").write_text(
    json.dumps(menu.snapshot, ensure_ascii=False, indent=2)
)
print(rust_text[:1800])
print("--DIFF--")
print((out / "diff.txt").read_text()[:4000])
