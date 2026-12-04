"""训练原子动作绑定到本体当前候选；不以Rust合法性替代本体校验。"""

from sts2env.protocol import ActionKind, TokenKind, Zone


def native_index(obs, raw, action):
    name = action["action"]
    target = action.get("target_index")
    enemy = [
        i
        for i, t in enumerate(obs.tok_ints)
        if int(t[0]) == TokenKind.CREATURE and int(t[2]) == Zone.ENEMY
    ]
    target_record = None if target is None else enemy[target]
    if name == "end_turn":
        matches = [
            i for i, a in enumerate(obs.cand_ints) if int(a[0]) == ActionKind.END_TURN
        ]
    else:
        if name == "play":
            hand = [
                i
                for i, t in enumerate(obs.tok_ints)
                if int(t[0]) == TokenKind.CARD and int(t[2]) == Zone.HAND
            ]
            obj = hand[action["card_index"]]
            kind = ActionKind.PLAY_CARD
        elif name in {"potion", "drink_potion", "discard_potion"}:
            belt = sorted(raw["player"].get("potions") or [], key=lambda p: p["index"])
            slot = action.get("slot", action.get("potion_slot"))
            tokens = [
                i
                for i, t in enumerate(obs.tok_ints)
                if int(t[0]) == TokenKind.POTION and int(t[2]) == Zone.ALLY
            ]
            if len(tokens) != len(belt):
                raise ValueError("药水候选与当前药栏数量不一致")
            obj = tokens[slot]
            kind = (
                ActionKind.DISCARD_POTION
                if name == "discard_potion"
                else ActionKind.USE_POTION
            )
        else:
            raise ValueError("不支持的原子动作:" + name)
        matches = []
        for i, candidate in enumerate(obs.cand_ints):
            if int(candidate[0]) != kind or int(candidate[1]) != obj:
                continue
            b = int(candidate[2])
            if target_record is not None and b != target_record:
                continue
            if (
                target_record is None
                and b >= 0
                and int(obs.tok_ints[b, 2]) == Zone.ENEMY
            ):
                continue
            if action.get("ally_index") is not None and (
                b < 0 or int(obs.tok_ints[b, 0]) != TokenKind.CREATURE
            ):
                continue
            matches.append(i)
    if len(matches) != 1:
        raise ValueError(f"原子动作在本体没有唯一合法候选:{action}; matches={matches}")
    return matches[0]


def selection_sequence(choice, picked):
    """未达最少张数时等待下一次模型选择；达到上限时由宿主自动提交。"""
    selected = len(choice["selected"]) + len(picked)
    maximum = min(len(choice["cards"]), choice["max_select"])
    confirm = choice["min_select"] <= selected < maximum
    return list(picked) + ([None] if confirm else [])


def selection_indices(obs, choice, picked):
    selected = choice["selected"]
    unselected = [i for i in range(len(choice["cards"])) if i not in selected]
    candidates = [
        i for i, a in enumerate(obs.cand_ints) if int(a[0]) == ActionKind.SELECT_CARD
    ]
    if len(unselected) != len(candidates):
        raise ValueError("选择屏候选数量不一致")
    if picked is None:
        matches = [
            i
            for i, a in enumerate(obs.cand_ints)
            if int(a[0]) == ActionKind.CONFIRM_SELECTION
        ]
        if len(matches) != 1:
            raise ValueError("选择屏没有唯一确认候选")
        return matches[0]
    return candidates[unselected.index(picked)]
