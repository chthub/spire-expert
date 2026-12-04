"""把 CombatSolver 路线回放成（玩家可见特征，CS 动作）样本，供战斗 MCTS 出牌先验训练。

读 ``scripts/combat_prior_labels.py`` 的标签行与 ``scripts/combat_prior_collect.py`` 的入场状态，在模拟器里
从入场状态（去药水）逐步执行 CS 路线；每个出牌／结束回合决策点（合法动作 ≥2）记一条样本：
``sts2_rs.rollout_features``（上游推演网络与先验共用的特征，只读手牌、能量、生命、格挡、能力、意图与
各牌堆张数，不读抽牌顺序与随机数；见 tests/test_combat_prior.py 的打乱抽牌堆不变性测试）与 CS 选的动作。
同牌同目标的重复动作（两张相同的防御）一并算作正确答案。

回放与 CS 预测不一致的战斗（多为召唤后的目标序号错位），只保留敌人数与入场相同的那段决策点。
种子 0—19（评测保留）一律拒绝。输出每个角色一个 ``<out>/<角色>.npz`` 与 ``<out>/<角色>.vocab.json``。
"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.combat_prior_labels import EVAL_SEEDS, replay_route, strip_potions

ROOMS = {"monster": 0, "event": 0, "elite": 1, "boss": 2}


def canon(action: dict[str, Any]) -> str:
    return json.dumps({k: action.get(k) for k in ("action", "card_index", "target_index")}, sort_keys=True)


def fight_samples(state: dict[str, Any], route: list[dict[str, Any]], version: int,
                  cs: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """回放路线并取样。cs 为 CombatSolver 的结果摘要（won／projected_loss）；回放结果与它一致时保留全部决策点，
    否则只保留分歧回合之前、且敌人数仍与入场相同的决策点。返回（样本，回放信息）。"""
    import sts2_rs

    out: list[dict[str, Any]] = []
    entry_enemies = len(state["encounter"])
    stop = {"turn": None}

    def on_decision(cs_state: Any, step: dict[str, Any], number: int) -> None:
        raw = sts2_rs.state_to_dict(cs_state)
        if stop["turn"] is None and len(raw["encounter"]) != entry_enemies:
            stop["turn"] = int(route[number].get("turn") or 0)
        feats = sts2_rs.rollout_features(cs_state, version=version)
        actions = feats["actions"]
        if len(actions) < 2:
            return
        chosen = canon(step)
        index = [i for i, a in enumerate(actions) if canon(a) == chosen]
        if not index:
            return
        i = index[0]
        same = [int(feats["keys"][j] == feats["keys"][i] and actions[j].get("target_index") == actions[i].get("target_index")
                    and actions[j]["action"] == actions[i]["action"]) for j in range(len(actions))]
        out.append({"state": feats["state"], "keys": feats["keys"], "x": feats["x"], "label": same,
                    "turn": int(route[number].get("turn") or 0), "step": number, "enemies_changed": stop["turn"] is not None})

    replay = replay_route(state, route, on_decision)
    matches = cs is None or (replay["status"] == "done" and replay.get("won") == cs.get("won")
                             and (not replay.get("won") or replay["lost"] == cs.get("projected_loss")))
    replay["matches"] = bool(matches)
    if not matches:
        if replay["status"] == "done":
            cutoff = max((int(a.get("turn") or 0) for a in route), default=0)
        else:
            cutoff = int(route[min(replay["steps"], len(route) - 1)].get("turn") or 0)
        out = [s for s in out if s["turn"] < cutoff and not s["enemies_changed"]]
    return out, replay


def build(labels: Path, entries: Path, out: Path, version: int) -> dict[str, Any]:
    states: dict[str, dict[str, Any]] = {}
    for path in sorted(entries.glob("*/*/seed-*.jsonl")):
        if "teacher" in path.name:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["seed"] not in EVAL_SEEDS:
                states[row["key"]] = row
    per_char: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    stats: dict[str, Any] = defaultdict(int)
    for line in labels.read_text(encoding="utf-8").splitlines():
        lab = json.loads(line)
        if lab.get("status") != "ok" or lab["key"] not in states:
            stats["skipped_fights"] += 1
            continue
        row = states[lab["key"]]
        if row["seed"] in EVAL_SEEDS:
            raise AssertionError(f"评测保留种子混入训练：{lab['key']}")
        samples, replay = fight_samples(strip_potions(row["state"]), lab["route"], version, lab["cs"])
        stats["fights"] += 1
        stats["trusted_fights"] += int(replay["matches"])
        stats[f"replay_{replay['status']}"] += 1
        for sample in samples:
            per_char[row["character"]].append((row, sample))
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"version": version, **stats, "characters": {}}
    for character, items in per_char.items():
        vocab: dict[str, int] = {"<unk>": 0}
        S, X, K, Y, starts, n_act, fight, seed, room, turn = [], [], [], [], [], [], [], [], [], []
        fights: dict[str, int] = {}
        offset = 0
        for row, sample in items:
            S.append(sample["state"])
            n = len(sample["keys"])
            starts.append(offset)
            n_act.append(n)
            offset += n
            X.extend(sample["x"])
            K.extend(vocab.setdefault(k, len(vocab)) for k in sample["keys"])
            Y.extend(sample["label"])
            fight.append(fights.setdefault(row["key"], len(fights)))
            seed.append(row["seed"])
            room.append(ROOMS.get(row["room_type"], 0))
            turn.append(sample["turn"])
        np.savez_compressed(out / f"{character}.npz", S=np.asarray(S, np.float32), X=np.asarray(X, np.float32),
                            K=np.asarray(K, np.int32), Y=np.asarray(Y, np.int8), starts=np.asarray(starts, np.int64),
                            n_act=np.asarray(n_act, np.int32), fight=np.asarray(fight, np.int32),
                            seed=np.asarray(seed, np.int32), room=np.asarray(room, np.int8),
                            turn=np.asarray(turn, np.int16))
        (out / f"{character}.vocab.json").write_text(json.dumps(
            {"keys": [k for k, _ in sorted(vocab.items(), key=lambda kv: kv[1])], "fights": list(fights),
             "feature_version": version}, ensure_ascii=False), encoding="utf-8")
        summary["characters"][character] = {"decisions": len(S), "fights": len(fights), "keys": len(vocab)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=release_path('COMBAT_PRIOR_DATASET_DATA_COMBAT_PRIOR_LABELS_JSONL', 'data/combat_prior/labels.jsonl'))
    parser.add_argument("--entries", type=Path, default=release_path('COMBAT_PRIOR_DATASET_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'))
    parser.add_argument("--version", type=int, default=5)
    parser.add_argument("--output", type=Path, default=release_path('COMBAT_PRIOR_DATASET_DATA_COMBAT_PRIOR_DATASET_V5', 'data/combat_prior/dataset_v5'))
    args = parser.parse_args(argv)
    print(json.dumps(build(args.labels, args.entries, args.output, args.version), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
