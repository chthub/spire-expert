"""把已发生的公开状态差转成训练渲染器识别的事件；不补造中间触发来源。"""

from collections import Counter


def events(before, after, key):
    result = []

    def unit(kind, value):
        return {
            "kind": kind,
            "uid": value.get("uid", 0),
            "id": value.get("name", "PLAYER"),
        }

    def changes(old, new, kind):
        receiver = unit(kind, new)
        hp_loss = old["hp"] - new["hp"]
        blocked = (
            max(0, old.get("block", 0) - new.get("block", 0))
            if key[0] != "end_turn"
            else 0
        )
        if hp_loss > 0 or blocked:
            hp_loss = max(0, hp_loss)
            result.append(
                {
                    "kind": "damage",
                    "receiver": receiver,
                    "dealer": {"kind": "monster" if key[0] == "end_turn" else "player"},
                    "hp_before": old["hp"],
                    "hp_after": new["hp"],
                    "blocked": blocked,
                    "unblocked": hp_loss,
                }
            )
        gained = new.get("block", 0) - old.get("block", 0)
        if gained > 0:
            result.append({"kind": "block", "creature": receiver, "amount": gained})
        a = {p["name"]: p["amount"] for p in old.get("powers", [])}
        b = {p["name"]: p["amount"] for p in new.get("powers", [])}
        for name in dict.fromkeys([*a, *b]):
            delta = b.get(name, 0) - a.get(name, 0)
            if delta:
                result.append(
                    {
                        "kind": "power",
                        "creature": receiver,
                        "power": name,
                        "amount": delta,
                    }
                )

    changes(before["player"], after["player"], "player")
    previous = {e["uid"]: e for e in before["encounter"]}
    for enemy in after["encounter"]:
        if enemy["uid"] in previous:
            changes(previous[enemy["uid"]], enemy, "monster")

    # 原生index是当步牌堆位置，不是卡实例ID；跨步不能按index判定新牌。
    def identity(c):
        return (
            c["id"],
            bool(c.get("upgraded")),
            c.get("enchantment"),
            c.get("enchantment_amount"),
        )

    remaining = Counter(
        identity(c)
        for i, c in enumerate(before["deck"]["hand"])
        if key[0] != "play" or i != key[1]
    )
    for card in after["deck"]["hand"]:
        ident = identity(card)
        if remaining[ident]:
            remaining[ident] -= 1
        else:
            result.append(
                {
                    "kind": "card_drawn",
                    "card": card["id"],
                    "upgraded": bool(card.get("upgraded")),
                    "from_hand_draw": key[0] == "end_turn",
                }
            )
    all_old = Counter(
        identity(c)
        for pile in ("hand", "draw_pile", "discard_pile", "exhaust_pile", "play_pile")
        for c in before["deck"].get(pile, [])
    )
    all_new = Counter(
        identity(c)
        for pile in ("hand", "draw_pile", "discard_pile", "exhaust_pile", "play_pile")
        for c in after["deck"].get(pile, [])
    )
    generated = all_new - all_old
    for pile, kind in [
        ("exhaust_pile", "card_exhausted"),
        ("discard_pile", "card_discarded"),
    ]:
        prior = Counter(identity(c) for c in before["deck"][pile])
        for card in after["deck"][pile]:
            ident = identity(card)
            if prior[ident]:
                prior[ident] -= 1
            elif generated[ident]:
                result.append(
                    {
                        "kind": "card_generated",
                        "card": card["id"],
                        "upgraded": bool(card.get("upgraded")),
                        "pile": pile.removesuffix("_pile"),
                        "source": None,
                    }
                )
                generated[ident] -= 1
            elif key[0] != "play" or identity(before["deck"]["hand"][key[1]]) != ident:
                result.append(
                    {
                        "kind": kind,
                        "card": card["id"],
                        "upgraded": bool(card.get("upgraded")),
                    }
                )
    a, b = before["player"]["gold"], after["player"]["gold"]
    if a != b:
        result.append({"kind": "gold_changed", "before": a, "after": b})
    return result
