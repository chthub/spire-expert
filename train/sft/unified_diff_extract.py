"""只读提取原生决策；用已记录的后继快照解释工具，不推进游戏。"""

from release_config import path as release_path

import gzip
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("STS2_DIFF_ROOT", str(release_path('UNIFIED_DIFF_EXTRACT__LOCAL_SHARE_STS2_TRAIN_UNIFIED_V1_BALANCED', 'local/sts2-train/unified-v1-balanced'))))
LIVE = Path(os.environ.get("STS2_DIFF_LIVE", str(ROOT / "live")))
OUT = Path(os.environ.get("STS2_DIFF_OUT", "outputs/training-27b/unified-v1-balanced/decision-diff")).resolve()
WORKERS = min(3, int(os.environ.get("STS2_DIFF_WORKERS", "3")))
TEACHER = release_path('UNIFIED_DIFF_EXTRACT_DATA_STRATEGIC_TEACHER_V1', 'data/strategic_teacher_v1')


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except FileNotFoundError:
        with gzip.open(str(p) + '.gz', 'rt') as stream:
            return json.load(stream)


def lines(p):
    with gzip.open(p, "rt") if str(p).endswith(".gz") else Path(p).open() as f:
        yield from (json.loads(line) for line in f)


def setup():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path[:0] = [str(LIVE / "project"), str(LIVE / "deps"), str(LIVE / "ours")]
    NativeStrategicAdapter = importlib.import_module(
        "sim.native_strategic"
    ).NativeStrategicAdapter
    NativeStrategicGame = importlib.import_module(
        "sim.native_strategic_game"
    ).NativeStrategicGame
    dispatch = importlib.import_module("sim.strategic_tools").dispatch

    global ADAPTER, GAME, DISPATCH
    ADAPTER = NativeStrategicAdapter(LIVE / "out/game/res/localization/zhs")
    GAME, DISPATCH = NativeStrategicGame, dispatch


def decode(before, successors, call, indices=None):
    actions = []

    class Recorded(GAME):
        def __init__(self):
            self.current = before
            super().__init__(None, ADAPTER, lambda _: self.current)
            self.native_step = before["step"]

        def _advance(self, index):
            step = self.native_step
            actions.append((step, self.row["state"]["choices"][index]))
            if indices is not None:
                indices.append((step, index))
            self.native_step += 1
            if self.native_step not in successors:
                raise ValueError("后继快照缺失")
            self.current = successors[self.native_step]
            self.refresh()
            return step

    game = Recorded()
    error = None
    try:
        result = DISPATCH(game, call["name"], call["arguments"])
        error = (
            result.result if isinstance(getattr(result, "result", None), str) else None
        )
    except (
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OSError,
    ) as exc:
        error = type(exc).__name__ + ":" + str(exc)
    return actions, error


def slim(row, action, native_action=None):
    s = row["state"]
    run = s.get("run")
    if not run:
        return None
    return {
        "step": row["step"],
        "page": row["decision"],
        "run": run,
        "choices": s["choices"],
        "action": action,
        "native_action": native_action,
        "details": {
            k: v
            for k, v in row["public_details"].items()
            if k
            in (
                "context",
                "choices",
                "reward_items",
                "reward_active_slot",
                "select_info",
                "pending_potions",
            )
        },
        "map": row["map"],
        "extra": row["observation"].get("extra", {}),
    }


def extract(job):
    key = job["key"]
    out: dict[str, Any] = {"job": job, "sides": {}, "decode_errors": []}
    for side, base, filename in [
        ("teacher", LIVE / "out/baseline" / key, "decisions.jsonl.gz"),
        ("model", ROOT / "eval/final/live" / key, "native.jsonl.gz"),
    ]:
        raw = list(lines(base / filename))
        chosen = {}
        native_indices = {}
        if side == "teacher":
            chosen = {r["step"]: r["state"]["choices"][r["action"]] for r in raw}
            native_indices = {r["step"]: r["action"] for r in raw}
        else:
            successors = {}
            previous = -1
            for r in raw:
                step = r.get("step", previous + 1)
                successors[step] = r
                previous = step
            for event in lines(base / "events.jsonl"):
                if event["kind"] != "tool":
                    continue
                steps = event["result"].get("native_steps", [])
                if not steps:
                    continue
                before = successors[steps[0]]
                indices = []
                actions, error = decode(before, successors, event, indices)
                chosen.update(actions)
                native_indices.update(indices)
                if error:
                    out["decode_errors"].append(
                        {"step": steps[0], "error": error, "name": event["name"]}
                    )
            # 已走到的下一坐标直接确定原生地图动作，不把未走的未来计划当实际选择。
            for i, r in enumerate(raw):
                if r.get("decision") != "MAP" or r["step"] in chosen:
                    continue
                run = r["state"]["run"]
                after = next(
                    (
                        t["state"]["run"]
                        for t in raw[i + 1 :]
                        if t["state"].get("run")
                        and t["state"]["run"]["act"] == run["act"]
                        and t["state"]["run"]["coord"] != run["coord"]
                    ),
                    None,
                )
                if after:
                    matches = [
                        c
                        for c in r["state"]["choices"]
                        if c[0] == "map" and c[1:] == after["coord"]
                    ]
                    if len(matches) == 1:
                        chosen[r["step"]] = matches[0]
            # 自动步只认当前唯一非药水动作；剩余多选保留为未解析，不猜动作。
            for r in raw:
                if "step" not in r or r["step"] in chosen:
                    continue
                cs = [
                    c
                    for c in r["state"].get("choices", [])
                    if c[0] not in ("discard_potion", "use_potion")
                ]
                if len(cs) == 1:
                    chosen[r["step"]] = cs[0]
        decisions = [
            x
            for r in raw
            if "step" in r
            and (
                x := slim(
                    r,
                    chosen.get(r["step"]),
                    native_indices.get(
                        r["step"],
                        r["state"]["choices"].index(chosen[r["step"]])
                        if r["step"] in chosen
                        else None,
                    ),
                )
            )
            is not None
        ]
        result = load(base / "result.json")
        terminal = load(base / "terminal-public.json")
        out["sides"][side] = {
            "terminal": {k: terminal[k] for k in ("deck", "relics", "potions")},
            "decisions": decisions,
            "battles": [
                {k: v for k, v in b.items() if k not in ("full_player_save",)}
                for b in lines(base / "battles.jsonl")
            ],
            "result": result,
        }
        if side == "model":
            out["sides"][side]["plans"] = [
                e
                for e in lines(base / "events.jsonl")
                if e["kind"] == "tool" and e["name"] == "前往"
            ]
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor

    OUT.mkdir(parents=True, exist_ok=True)
    jobs = load(ROOT / "live-jobs.json")
    pending = [j for j in jobs if not any((OUT / (j['key'] + suffix)).exists() for suffix in ('.json', '.json.gz'))]
    with ProcessPoolExecutor(WORKERS, initializer=setup) as pool:
        for i, row in enumerate(pool.map(extract, pending)):
            target = OUT / (row['job']['key'] + '.json.gz')
            temporary = target.with_suffix('.partial')
            with gzip.open(temporary, 'wt', compresslevel=1) as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            temporary.replace(target)
            if i % 25 == 0:
                print("提取", i + 1, flush=True)
    print(f"完成{len(jobs)}对", flush=True)


if __name__ == "__main__":
    main()
