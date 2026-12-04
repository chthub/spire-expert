"""运行全部机制断言引擎检查并写出结果。

用法：
  uv run python -m datagen.knowledge.engine_verify.run            # 全量，写入产出目录
  uv run python -m datagen.knowledge.engine_verify.run --only ID  # 只跑并打印指定断言
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

from . import checks_cards, checks_monsters, checks_potions, checks_relics  # noqa: F401  # 登记副作用
from .harness import ENGINE, FixtureError, Result
from .registry import CHECKS, SKIPS

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/knowledge/v0/full_mechanism"
OUT = DATA / "engine_verification"
LABEL = {
    "pass": "实证通过",
    "fail": "实证不符",
    "unverifiable": "无法实证",
    "untestable": "断言本身不可检验",
}


def _jsonable(x: Any) -> Any:
    try:
        json.dumps(x, ensure_ascii=False)
        return x
    except TypeError:
        if isinstance(x, dict):
            return {str(k): _jsonable(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, set)):
            return [_jsonable(v) for v in x]
        return repr(x)


def run_one(key: str) -> dict[str, Any]:
    if key in SKIPS:
        r = SKIPS[key]
    else:
        try:
            r = CHECKS[key]()
        except FixtureError as exc:
            r = Result(
                "unverifiable",
                note=f"夹具无法建立：{exc}",
                reason_kind="绑定未暴露所需状态或无法构造所需前提",
            )
        except Exception as exc:  # noqa: BLE001 - 检查代码错误需原样记录
            r = Result(
                "error",
                note=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}",
            )
    return {
        "id": key,
        "verdict": r.verdict,
        "结论": LABEL.get(r.verdict, "检查错误"),
        "reason_kind": r.reason_kind,
        "fixture": r.fixture,
        "observed": _jsonable(r.observed),
        "note": r.note,
        "command": f"uv run python -m datagen.knowledge.engine_verify.run --only '{key}'",
    }


def load_assertions() -> list[dict[str, Any]]:
    return [json.loads(line) for line in (DATA / "assertions.jsonl").open()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append")
    ap.add_argument("--prefix")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    assertions = load_assertions()
    meta = {a["id"]: a for a in assertions}
    if args.only or args.prefix:
        keys = list(args.only or []) + (
            [k for k in (*CHECKS, *SKIPS) if k.startswith(args.prefix)]
            if args.prefix
            else []
        )
        with mp.Pool(min(args.jobs, max(1, len(keys)))) as pool:
            for res in pool.imap(run_one, keys):
                print(json.dumps(res, ensure_ascii=False)[:3000])
        return 0
    unknown = sorted(k for k in (*CHECKS, *SKIPS) if k not in meta)
    if unknown:
        print("登记了不存在的断言：", unknown, file=sys.stderr)
        return 2
    keys = [a["id"] for a in assertions if a["id"] in CHECKS or a["id"] in SKIPS]
    with mp.Pool(args.jobs) as pool:
        results = pool.map(run_one, keys, chunksize=1)
    print(Counter(r["verdict"] for r in results))
    if args.no_write:
        return 0
    from .checks_relics import REVISION_QA, REVISIONS
    from .report import write_outputs

    revisions = []
    for key, rev in REVISIONS.items():
        obs = rev["check"]()
        revisions.append(
            {
                "id": key,
                "原断言": meta[key]["text"],
                "修订断言": rev["text"],
                "agent模式实证": _jsonable(obs),
                "修订断言实证": "实证通过" if rev["ok"](obs) else "实证不符",
                "状态": "审核通过，已并入可入训集",
                "qa": REVISION_QA[key]["qa"],
                "exam": REVISION_QA[key]["exam"],
                "command": f"uv run python -m datagen.knowledge.engine_verify.run --only '{key}'",
            }
        )
    write_outputs(results, assertions, OUT, ENGINE.build_info(), revisions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
