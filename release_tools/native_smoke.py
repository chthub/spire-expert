"""直接使用原生合法动作跑一局随机策略；不需要模型、数据库或权重。"""

import argparse
import json
import random
from pathlib import Path


def play(host, seed, character, ascension, max_steps, trace=None):
    host.request({"op": "reset", "seed": seed, "character": character, "ascension": ascension, "obs_format": 19})
    rng = random.Random(seed)
    for step in range(max_steps + 1):
        state = host.json("state")
        if state.get("over"):
            return {"complete": True, "steps": step, "executor": "native-random", "won": state.get("won"), "decision": state.get("decision")}
        choices = state.get("choices", [])
        if not choices:
            raise RuntimeError("原生宿主没有合法动作且未结束：" + str(state.get("decision")))
        if step == max_steps:
            raise RuntimeError("原生随机局达到步数上限，未结算")
        action = rng.randrange(len(choices))
        if trace is not None:
            run = state.get('run') or {}
            trace.append(dict(room=str(run.get('room') or state.get('decision') or '原生动作'), floor=run.get('floor'), act=run.get('act'), turns=[dict(role='user', text=f"步骤{step}；当前决定{state.get('decision')}；合法候选数{len(choices)}"), dict(role='assistant', actor='native-random', text=f'选择第{action+1}项')]))
        host.request({"op": "step", "action": action})
    raise AssertionError("不可达的循环出口")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", default="RELEASE01")
    parser.add_argument("--character", default="IRONCLAD")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument('--viewer', type=Path, help='保存仅含当前决定/候选数/所选编号的meta/rooms浏览格式')
    args = parser.parse_args()
    from runtime.native.strategic_json_host import JsonHost

    args.out.mkdir(parents=True, exist_ok=True)
    host = JsonHost("native-smoke", dll=args.host.resolve(), root=args.out.resolve() / "hosts")
    trace = []
    try:
        result = play(host, args.seed, args.character, args.ascension, args.max_steps, trace if args.viewer else None)
    finally:
        host.close()
    (args.out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if args.viewer:
        args.viewer.parent.mkdir(parents=True, exist_ok=True)
        args.viewer.write_text(json.dumps(dict(meta=dict(key=args.out.name, character=args.character, ascension=args.ascension, seed=args.seed, **result), rooms=trace), ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
