"""从工具宿主观察恢复发布战斗网络的原生候选视图，不改动世界。

prepare_strategic_host.py在非Combat页尾追加局外药水动作，包含战斗里的
CardSelect。发布网络按原版CardSelect候选训练；此处仅移除追加的药水候选，
保留原始实体与顺序，执行时仍引用本体当前动作表。真实奖励流程保持工具模式。
"""

from copy import copy

import numpy as np
from sts2env.protocol import ActionKind, DecisionKind


def observation(host):
    world = host.last_observation
    indices = list(range(world.num_actions))
    if world.in_combat and world.decision == DecisionKind.CARD_SELECT:
        indices = [
            i
            for i, row in enumerate(world.cand_ints)
            if int(row[0])
            not in (int(ActionKind.USE_POTION), int(ActionKind.DISCARD_POTION))
        ]
    if not indices:
        raise RuntimeError("原生战斗候选为空")
    native = copy(world)
    native.header = world.header.copy()
    native.header[3] = len(indices)
    native.cand_ints = world.cand_ints[indices].copy()
    native.cand_feats = world.cand_feats[indices].copy()
    native.labels = [world.labels[i] for i in indices] if world.labels else []
    assert np.array_equal(native.tok_ints, world.tok_ints)
    return native, indices, list(range(world.num_actions))


def bind_action(index, native, current):
    actual = native[index]
    if actual not in current:
        raise RuntimeError("发布网络候选不在原生当前动作表")
    return actual
