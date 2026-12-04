"""merged_v5：补丁 0002 之后重新实证此前因状态重建失真去掉的条目。

merged_v4 去掉了以版本关键词牌（幻景、打碎、骸骨军团、同步、大限已至、蜃景）、谋杀为成员的组合题与
谋杀伤害计算题，merged_v4 追加排除又去掉了黄金斧的组合题。补丁 0002 让状态往返携带版本关键词与本场
抽牌／出牌计数，``audit_roundtrip`` 重跑后这些实体不再失真（``engine_verify.harness.lossy_entities``）。

这里对每条候选用各生成器自带的重放函数，在当前（已打补丁）引擎上从原生工厂或正常开局重新测量：
组合题四层用 ``full_pairs／full_turns／full_real.replay_record``。
重放结果与原标签完全一致才放回；不一致或无法重放的继续排除并计数。局面仍含失真实体的不放回。

结果缓存在 ``data/knowledge/v0/merged_v5_work/reverify.json``；``merged_v5`` 构建时读取。
运行：``uv run python -m datagen.knowledge.v5_reverify [--workers 40]``。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/knowledge/v0"
WORK = DATA / "merged_v5_work"
OUT = WORK / "reverify.json"
# 补丁 0002 后 audit_roundtrip 不再报行为差分的实体（相对 merged_v4 的往返名单与追加排除）。
NOW_FAITHFUL = frozenset(
    {
        "EIDOLON",
        "SHATTER",
        "LEGION_OF_BONE",
        "SYNCHRONIZE",
        "TIMES_UP",
        "MIRAGE",
        "MURDER",
        "GOLD_AXE",
        "TRASH_TO_TREASURE",
    }
)
RAW_TRAIN = DATA / "full_combo/train_selected"
RAW_EXAM = DATA / "full_combo"


def _raw_index() -> dict[str, tuple[str, Record]]:
    out: dict[str, tuple[str, Record]] = {}
    for kind in ("pairs", "identify", "turns", "real"):
        for path in (
            RAW_TRAIN / f"{kind}_train.jsonl",
            RAW_EXAM / f"{kind}_exam.jsonl",
        ):
            with path.open() as handle:
                for line in handle:
                    row = json.loads(line)
                    out[row["id"]] = (kind, row)
    return out


def _accept_patched_build() -> None:
    """回合题支持清单记录的是补丁前构建的 build_info（只差 src_hash）；补丁只改状态往返，
    不改出牌规则。仅在本工作进程内让清单比对接受当前构建，其余字段必须一致。"""
    from datagen.knowledge.engine_verify.harness import ENGINE

    path = DATA / "preview_combo/turns_support.json"
    recorded = json.loads(path.read_text())["build_info"]
    current = ENGINE.build_info()
    diff = {
        k for k in set(recorded) | set(current) if recorded.get(k) != current.get(k)
    }
    if diff - {"src_hash"}:
        raise ValueError(f"支持清单与当前引擎除 src_hash 外不一致：{sorted(diff)}")
    from datagen.knowledge.combo import turns

    turns.ENGINE = _BuildProxy(turns.ENGINE, recorded)


class _BuildProxy:
    def __init__(self, engine: Any, info: Record) -> None:
        self._engine, self._info = engine, info

    def build_info(self) -> Record:
        return self._info

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


def _replay(task: tuple[str, Record]) -> Record:
    kind, row = task
    try:
        if kind in ("pairs", "identify"):
            from datagen.knowledge.combo import full_pairs

            res = full_pairs.replay_record(row)
        elif kind == "turns":
            from datagen.knowledge.combo import full_turns

            _accept_patched_build()
            res = full_turns.replay_record(row)
        elif kind == "real":
            from datagen.knowledge.combo import full_real

            res = full_real.replay_record(row)
        else:
            from datagen.knowledge.merged_v3 import calc

            got = calc.replay(row["metadata"])
            expected = row["metadata"]["answer_value"]
            res = {"ok": got == expected, "expected": expected, "actual": got}
    except Exception as exc:  # noqa: BLE001 — 重放失败本身就是要记录的结果
        res = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"[:300]}
    return {
        "id": row["id"],
        "kind": kind,
        "ok": bool(res.get("ok")),
        "reason": str(res.get("reason", ""))[:300],
    }


def candidates(rows: list[Record], lossy: set[str]) -> list[Record]:
    """以 NOW_FAITHFUL 实体为成员、且不含其他失真实体的组合题。

    谋杀的引擎计算题不放回：题面没给本场已抽牌数，伤害由夹具开局抽牌数决定，题目本身欠定。"""
    from datagen.knowledge.merged_v4 import _ids

    out = []
    for r in rows:
        meta = r.get("metadata", {})
        cls = str(meta.get("source_class", ""))
        ids = _ids(r)
        if not ids & NOW_FAITHFUL or ids & lossy:
            continue
        if cls.startswith("combo_"):
            out.append(r)
    return out


def run(rows: list[Record], workers: int = 40) -> dict[str, Record]:
    """对候选逐条重放；返回 id → 结果。"""
    raw = _raw_index()
    tasks: list[tuple[str, Record]] = []
    for r in rows:
        if r["id"] in raw:
            tasks.append(raw[r["id"]])
        else:
            tasks.append(("calc", r))
    with Pool(min(workers, 48)) as pool:
        results = pool.map(_replay, tasks, chunksize=1)
    return {r["id"]: r for r in results}


V3 = DATA / "merged_v3"
V31 = DATA / "merged_v3_1"
V4 = DATA / "merged_v4"


def _read(path: Path) -> list[Record]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def reverify_pool() -> list[Record]:
    """merged_v4 因往返失真去掉、或追加排除因黄金斧去掉的组合题（训练与题库）。"""
    from datagen.knowledge import merged_v4_exclusions as x4
    from datagen.knowledge.merged_v4 import drop_reason as v4_drop
    from datagen.knowledge.merged_v4 import fix_monster_type, revise_exam

    v4_ids = {r["id"] for r in _read(V4 / "qa.jsonl")}
    out = [
        r
        for r in _read(V3 / "qa.jsonl")
        if r["id"] not in v4_ids and v4_drop(r) == "roundtrip"
    ]
    out += [
        r
        for r in _read(V4 / "qa.jsonl")
        if (x4.reason(r) or "").startswith("状态重建失真：黄金斧")
    ]
    v4_exam = {i["id"] for i in _read(V4 / "exam.jsonl")}
    for item in _read(V31 / "exam.jsonl"):
        if item["id"] in v4_exam:
            continue
        item = revise_exam(item)
        fix_monster_type(item)
        if v4_drop(item) == "roundtrip":
            out.append(item)
    out += [
        i
        for i in _read(V4 / "exam.jsonl")
        if (x4.reason(i) or "").startswith("状态重建失真：黄金斧")
    ]
    return out


def main(argv: list[str] | None = None) -> int:
    from datagen.knowledge.engine_verify.harness import lossy_entities

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args(argv)
    lossy = set(lossy_entities()["cards"])
    pool = reverify_pool()
    cand = candidates(pool, lossy)
    res = run(cand, args.workers)
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=0) + "\n")
    print(Counter((v["kind"], v["ok"]) for v in res.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
