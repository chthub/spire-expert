"""原生导出只含当步位置；以已执行动作和可见牌面续接最近页面的手牌引用。"""

from collections import defaultdict, deque


def card_key(card):
    return tuple(
        card.get(k)
        for k in (
            "id",
            "upgraded",
            "enchantment",
            "enchantment_amount",
            "affliction",
            "affliction_amount",
        )
    )


def preserve_hand(old, new, key):
    pool = defaultdict(deque)
    for i, card in enumerate(old["deck"]["hand"]):
        if key[0] != "play" or i != key[1]:
            pool[card_key(card)].append(card["stable_idx"])
    maximum = (
        max(
            (
                c["stable_idx"]
                for pile in old["deck"].values()
                if isinstance(pile, list)
                for c in pile
                if isinstance(c, dict) and "stable_idx" in c
            ),
            default=0,
        )
        + 1
    )
    for card in new["deck"]["hand"]:
        choices = pool[card_key(card)]
        if choices:
            card["stable_idx"] = choices.popleft()
        else:
            card["stable_idx"] = maximum
            maximum += 1
