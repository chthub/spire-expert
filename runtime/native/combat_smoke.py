"""Native snapshot / frozen honest MCTS integration smoke check."""

import copy
import json
import os
import sys
import time

from combat_host import Host, W

sys.path.insert(0, str(W / "out/combat-runtime/python"))
for key in list(os.environ):
    if key.startswith(("STS2_RUNAI_", "STS2_ROLLOUT_", "STS2_MCTS_")):
        os.environ.pop(key)
os.environ.update(
    STS2_RUNAI_HONEST="belief",
    STS2_RUNAI_MCTS_OVERRIDES="c_puct=1.0,leaf_playouts=4",
    RAYON_NUM_THREADS="1",
)
import sts2_rs as engine
from native_wire import wire

assert engine.src_hash() == "f79571bdc1e03746"
print("engine", engine.__file__, engine.src_hash(), flush=True)
rows = [
    json.loads(line)
    for line in (W / "out/combat-vs-mcts/selected-entries.jsonl")
    .read_text()
    .splitlines()
]
row = rows[0]
with Host("smoke-full-save", timeout=240) as host:
    begin = time.monotonic()
    obs = host.obs(
        {
            "op": "reset",
            "mode": "combat",
            "spec": row["spec"] | {"seed": row["world_seeds"][0]},
            "labels": True,
        }
    )
    print(
        "opening",
        row["key"],
        obs.header.tolist(),
        "seconds",
        time.monotonic() - begin,
        flush=True,
    )
    board = host.json("native_board")
    (W / "out/combat-vs-mcts/smoke-native.json").write_text(
        json.dumps(board, ensure_ascii=False, indent=2)
    )
    print("exported", list(board), flush=True)
    safe = copy.deepcopy(board)
    safe.pop("rng", None)
    safe["draw_pile"].sort(
        key=lambda c: json.dumps(
            {k: v for k, v in c.items() if k != "index"}, sort_keys=True
        )
    )
    safe["context"]["total_floor"] = row["floor"]
    payload, drops = wire(
        safe, {"role": row["character"].capitalize(), "ascension": 10}
    )
    print("drops", drops, flush=True)
    assert not drops
    (W / "out/combat-vs-mcts/smoke-wire.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2)
    )
    cs = engine.state_from_dict(payload)
    print("reconstructed", engine.state_to_dict(cs), flush=True)
    rm = engine.RunManager(
        seed=0,
        character=row["character"].capitalize(),
        ascension_level=10,
        game_version="v0.111.0",
        player_choices=True,
    )
    rm.debug_enter_combat(
        cs.belief_view(0), "monster" if row["room"] == "event" else row["room"]
    )
    agent = engine.MctsCombatAgent(seed=0, sims=1000, boss_sims=4000)
    started = time.monotonic()
    record = agent.step(rm)
    (W / "out/combat-vs-mcts/smoke-search.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2)
    )
    print("step", record, "seconds", time.monotonic() - started, flush=True)
    print("status", host.json("native_status"), flush=True)
