"""给文档的 ability_test 追加逐步原始观测、全概率和价值日志。只支持 envs=1。"""

import collections
import json
import os
import runpy
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream/game-v0.111.0"
sys.path.insert(0, str(UP / "python"))


def main():
    from sts2rl import evaluator, model

    if "--envs" not in sys.argv or sys.argv[sys.argv.index("--envs") + 1] != "1":
        raise ValueError("逐步价值配对要求 --envs 1")
    values = collections.deque()
    previous_time: list[float | None] = [None]
    forward = model.PolicyValueNet.forward
    describe = evaluator.describe
    trace = Path(os.environ["TRACE_JSONL"])
    trace.parent.mkdir(parents=True, exist_ok=True)
    with trace.open("w") as stream:
        def logged_forward(self, b):
            started = perf_counter()
            logits, value = forward(self, b)
            elapsed_ms = (perf_counter() - started) * 1000
            values.extend((v, elapsed_ms) for v in value.detach().cpu().reshape(-1).tolist())
            return logits, value

        def logged_describe(obs, action, probs):
            if not values:
                raise ValueError("观测没有对应的价值输出")
            if obs.tok_priv.any() or any(int(t[0]) in (17, 20) for t in obs.tok_ints):
                raise ValueError("评测观测含特权值或未来内容记录")
            compact = describe(obs, action, probs)
            raw = {
                key: getattr(obs, key).tolist()
                for key in ("header", "tok_ints", "tok_feats", "tok_priv", "cand_ints", "cand_feats")
            }
            raw["labels"] = obs.labels
            # 仅保留公开商店与当前战斗摘要；不导出保存快照和开幕重建数据。
            raw["extra"] = {k: v for k, v in (obs.extra or {}).items() if k in ("shop", "combat")}
            now = perf_counter()
            interval_ms = None if previous_time[0] is None else (now - previous_time[0]) * 1000
            previous_time[0] = now
            value, inference_ms = values.popleft()
            row = {
                "step": obs.steps,
                "decision": obs.decision.name,
                "in_combat": obs.in_combat,
                "observation": raw,
                "action": int(action),
                "probabilities": probs[:obs.num_actions].tolist(),
                "value": value,
                "inference_ms": inference_ms,
                "interval_ms": interval_ms,
                "compact": compact,
            }
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            return compact

        model.PolicyValueNet.forward = logged_forward
        evaluator.describe = logged_describe
        sys.argv[0] = str(UP / "tools/ability_test.py")
        try:
            runpy.run_path(sys.argv[0], run_name="__main__")
            if values:
                raise ValueError("有未匹配的价值输出")
        finally:
            model.PolicyValueNet.forward = forward
            evaluator.describe = describe


if __name__ == "__main__":
    main()
