"""原生选牌按完整公开牌面归组，保留每个原生候选引用。"""

from __future__ import annotations

import copy
from typing import Any

from sim.deck_choices import visible_key


def normalize_targets(full, deck, actions, labels, native_indices):
    decision = full["当前决策"]
    rows = decision.get("目标牌组", [])
    groups: dict[str, dict[str, Any]] = {}
    aliases = {}
    for row in rows:
        master = row["牌组编号"]
        action = actions[row["动作"] - 1]
        key = (
            action["action"]
            + ":"
            + visible_key({"card": deck[master], "preview": row.get("升级后牌面")})
        )
        if key not in groups:
            group = copy.deepcopy(row)
            group["牌组编号"] = [master]
            groups[key] = group
        else:
            group = groups[key]
            group["牌组编号"].append(master)
            aliases[row["动作"]] = group["动作"]
    positions = {}
    kept_actions, kept_labels, kept_indices, source_groups = [], [], [], []
    for number, (action, label, native) in enumerate(
        zip(actions, labels, native_indices, strict=True), 1
    ):
        if number in aliases:
            positions[number] = positions[aliases[number]]
            source_groups[positions[number] - 1].append(native)
        else:
            positions[number] = len(kept_actions) + 1
            kept_actions.append(action)
            kept_labels.append(label)
            kept_indices.append(native)
            source_groups.append([native])

    def remap(value):
        if isinstance(value, dict):
            return {
                key: positions[item]
                if key == "动作" and isinstance(item, int)
                else remap(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [remap(item) for item in value]
        return value

    decision["目标牌组"] = list(groups.values())
    full["当前决策"] = remap(decision)
    return (
        kept_actions,
        kept_labels,
        kept_indices,
        tuple(tuple(sorted(set(group))) for group in source_groups),
    )
