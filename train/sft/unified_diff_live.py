"""从已提取的600局观察计算行为、首次分歧和首领入场配对。"""

import collections
import json
from itertools import pairwise
from typing import Any

from train.sft.unified_diff_extract import OUT, ROOT, load


def counter(cards):
    return collections.Counter(c["id"] for c in cards)


def hp_bucket(hp, maximum):
    ratio = hp / maximum
    return (
        "<30%"
        if ratio < 0.3
        else "30–50%"
        if ratio <= 0.5
        else "50–70%"
        if ratio <= 0.7
        else ">70%"
    )


def snap(b):
    return json.loads(b["player_snapshot"])


def pot_count(s):
    return len([x for x in s.get("potions", []) if x])


def room_key(r):
    run = r["run"]
    return (run["act"] + 1, run["floor"], tuple(run["coord"] or []))


def semantic(r):
    a = r["action"]
    if a is None:
        return None
    if a[0] == "select":
        cs = r["details"]["choices"]
        i = r.get("native_action", r["choices"].index(a))
        root = cs[i].get("deck_index", -1)
        if root >= 0:
            card = r["run"]["deck"][root]
            return ["select", card]
    if r["choices"].count(a) > 1:
        i = r.get("native_action", r["choices"].index(a))
        options = r.get("details", {}).get("choices", [])
        target = options[i].get("b") if i < len(options) else None
        if isinstance(target, dict) and target.get("id"):
            return [*a, target]
        return [*a, {"同名选项序号": sum(c == a for c in r["choices"][:i])}]
    return a


def measures(pair, side):
    group = pair["sides"][side]
    rs = group["decisions"]
    job = pair["job"]
    records = []

    def emit(kind, **kw):
        records.append(
            {
                "key": job["key"],
                "role": job["character"],
                "ascension": job["ascension"],
                "side": side,
                "kind": kind,
                **kw,
            }
        )

    rooms = collections.defaultdict(list)
    for r in rs:
        rooms[room_key(r)].append(r)
    for key, rr in rooms.items():
        act, floor, _coord = key
        opened_slots = {
            r["details"].get("reward_active_slot")
            for r in rr
            if r["page"] == "CARD_REWARD"
        }
        for i, r in enumerate(rr):
            a = r["action"]
            run = r["run"]
            if not a:
                continue
            if a[0] == "rest":
                typ = {"HEAL": "休息", "SMITH": "锻造"}.get(a[1], "其他")
                emit(
                    "camp",
                    act=act,
                    floor=floor,
                    decision=typ,
                    hp_bucket=hp_bucket(run["hp"], run["max_hp"]),
                    hp_ratio=run["hp"] / run["max_hp"],
                )
                if typ == "锻造":
                    for t in rr[i + 1 :]:
                        if t["action"] and t["action"][0] == "select":
                            sa = semantic(t)
                            card = sa[1] if sa and len(sa) > 1 else None
                            if isinstance(card, dict):
                                emit("upgrade", act=act, card=card["id"])
                            break
            if r["page"] == "CARD_REWARD":
                offered = [c[1] for c in r["choices"] if c[0] == "card_reward"]
                selected = a[1] if a[0] == "card_reward" else None
                emit(
                    "card_reward",
                    act=act,
                    floor=floor,
                    offered=offered,
                    selected=selected,
                    skip=a[0] == "card_alt",
                )
            if a[0] in ("event", "select") and r["page"] in (
                "EVENT",
                "CARD_SELECT",
                "MINIGAME",
            ):
                emit(
                    "event",
                    act=act,
                    floor=floor,
                    event=r["details"]["context"],
                    option=semantic(r),
                    page=r["page"],
                )
            if r["page"] == "REWARDS" and a[0] == "leave":
                for item in r["details"].get("reward_items", []):
                    if (
                        item["kind"] == "CardReward"
                        and not item["selected"]
                        and item["slot"] not in opened_slots
                    ):
                        emit(
                            "card_reward",
                            act=act,
                            offered=[c["id"] for c in item["cards"]],
                            selected=None,
                            skip=True,
                        )
                emit(
                    "potion_forgone",
                    act=act,
                    count=sum(
                        x["kind"] == "PotionReward" and not x["selected"]
                        for x in r["details"].get("reward_items", [])
                    ),
                )
            if a[0] in ("potion", "use_potion", "discard_potion"):
                emit("potion_outside", act=act, mode=a[0], potion=a[1])
        shops = [r for r in rr if r["page"] == "SHOP"]
        if shops:
            entry = shops[0]
            gold = entry["run"]["gold"]
            spent = 0
            removed = False
            removal = next(
                (
                    x
                    for x in entry["extra"].get("shop", {}).get("items", [])
                    if x["k"] == "REMOVAL"
                ),
                None,
            )
            for r in shops:
                a = r["action"]
                if not a:
                    continue
                if a[0] == "buy":
                    amount = a[3]
                    spent += amount
                    removed = removed or a[1] == "REMOVAL"
                    emit("purchase", act=act, category=a[1], amount=amount, item=a[2])
                elif (
                    a[0] in ("remove", "remove_card", "shop_remove_card")
                    or a[0] == "shop"
                    and "REMOVE" in str(a)
                ):
                    removed = True
                    price = next(
                        (
                            x["cost"]
                            for x in r["extra"].get("shop", {}).get("items", [])
                            if x["k"] == "REMOVAL"
                        ),
                        0,
                    )
                    spent += price
                    emit(
                        "purchase",
                        act=act,
                        category="REMOVAL",
                        amount=price,
                        item="移除",
                    )
            emit(
                "shop",
                act=act,
                floor=floor,
                spent=spent,
                spend_ratio=spent / gold if gold else 0,
                remaining=shops[-1]["run"]["gold"],
                can_remove=bool(
                    removal
                    and removal.get("stock")
                    and not removal.get("used")
                    and gold >= removal["cost"]
                ),
                removed=removed,
            )
    # 按各幕实际经过坐标计房型，重复页面不重复计房间。
    routes = {}
    for r in rs:
        run = r["run"]
        act = run["act"] + 1
        routes.setdefault(
            act, {"nodes": {}, "graph": {(n[0], n[1]): n[2] for n in r["map"]["nodes"]}}
        )
        if run["coord"] is not None:
            routes[act]["nodes"][tuple(run["coord"])] = run["floor"]
    for r in rs:
        action = r["action"]
        run = r["run"]
        act = run["act"] + 1
        if action and action[0] == "map":
            destination = tuple(action[1:])
            if destination in routes[act]["graph"] and (
                run["coord"] is None or destination[0] > run["coord"][0]
            ):
                routes[act]["nodes"][destination] = run["floor"] + 1
    for act, route in routes.items():
        nodes = sorted(route["nodes"], key=lambda p: route["nodes"][p])
        graph = route["graph"]
        kinds = [graph.get(p, "Unknown") for p in nodes]
        for kind in ("Elite", "RestSite", "Shop", "Unknown"):
            emit("route", act=act, category=kind, count=kinds.count(kind))
        for i, kind in enumerate(kinds):
            if kind == "Elite":
                emit(
                    "elite_fire",
                    act=act,
                    has_fire="RestSite" in kinds[max(0, i - 2) : i],
                )
        if side == "model":
            plans = [
                p
                for p in group.get("plans", [])
                if p["result"].get("native_steps") and p["arguments"].get("路线")
            ]
            candidates = []
            for p in plans:
                steps = p["result"]["native_steps"]
                before = next((r for r in rs if r["step"] == steps[0]), None)
                if before and before["run"]["act"] + 1 == act:
                    candidates.append(p["arguments"]["路线"])
            if candidates:
                import re

                def coords(plan):
                    return [
                        (int(y), int(x))
                        for item in plan
                        if (m := re.search(r"\((\d+),(\d+)\)", str(item)))
                        for x, y in [m.groups()]
                    ]

                first = coords(candidates[0])
                actual_full = [p for p in nodes if p[0] >= first[0][0]] if first else []
                prefix = actual_full == first[: len(actual_full)]
                completed = bool(first and actual_full == first)
                emit(
                    "plan",
                    act=act,
                    completed=completed,
                    changed=not prefix,
                    terminated_before_end=prefix and not completed,
                    rewrites=sum(coords(p) != first for p in candidates[1:]),
                    length=len(first),
                )
    terminal = group["terminal"]
    removed_count = 0
    for i, r in enumerate(rs):
        after = rs[i + 1]["run"]["deck"] if i + 1 < len(rs) else terminal["deck"]
        explicit = bool(
            r["action"]
            and r["action"][0] == "select"
            and "Remov" in str(r["details"].get("select_info", {}))
        )
        removed_count += max(int(explicit), len(r["run"]["deck"]) - len(after), 0)
    emit(
        "deck",
        size=len(terminal["deck"]),
        upgraded=sum(c.get("CurrentUpgradeLevel", 0) > 0 for c in terminal["deck"]),
        removed=removed_count,
    )
    battle_by = {b["index"]: b for b in group["battles"] if b["kind"] == "entry"}
    for b in group["battles"]:
        if b["kind"] == "entry":
            s = snap(b)
            if b["room"] == "Boss":
                emit(
                    "boss",
                    act=b["act"] + 1,
                    hp=b["hp"],
                    hp_ratio=b["hp"] / b["max_hp"],
                    deck=len(s.get("deck", [])),
                    upgraded=sum(
                        c.get("current_upgrade_level", c.get("upgrade_level", 0)) > 0
                        for c in s.get("deck", [])
                    ),
                    relics=len(s.get("relics", [])),
                    potions=pot_count(s),
                    encounter=b["encounter"],
                )
        elif not b.get("won") and b.get("hp", 1) <= 0:
            entry = battle_by[b["index"]]
            emit("death", floor=entry["floor"], encounter=entry["encounter"])
    if not group["result"]["win"] and not any(r["kind"] == "death" for r in records):
        end = group["result"].get("terminal_state", {}).get("run", {})
        if end.get("hp") == 0:
            emit(
                "death",
                floor=group["result"]["floor"],
                encounter=rs[-1]["details"]["context"],
                source="事件",
            )
    # 逐页药栏变化分开记录；战内实际使用由回放审计另列。
    gained = 0
    for a, b in pairwise(rs):
        gained += sum(
            (
                collections.Counter(x for x in b["run"]["potions"] if x)
                - collections.Counter(x for x in a["run"]["potions"] if x)
            ).values()
        )
    emit("potion_observed", obtained_between_pages=gained)
    return records


def divergence(pair) -> dict[str, Any]:
    a = pair["sides"]["teacher"]["decisions"]
    b = pair["sides"]["model"]["decisions"]

    def important(rs):
        return [r for r in rs if r["action"]]

    aa, bb = important(a), important(b)
    alignments = []
    for i, x in enumerate(aa):
        if i >= len(bb):
            break
        y = bb[i]

        # 每次对照均直接核对完整公开入场条件，避免把分支后的不同局面混进首次分歧。
        def visible(run):
            run = dict(run)
            run["deck"] = sorted(
                run["deck"], key=lambda card: json.dumps(card, sort_keys=True)
            )
            return run

        def choices(r):
            return [
                c
                for c in r["choices"]
                if c[0] not in ("potion", "use_potion", "discard_potion")
            ]

        if (
            (
                (x["page"] == "MAP" and y["page"] == "TREASURE" and y["action"][0] == "relic")
                or (x["page"] == y["page"] == "REWARDS" and y["action"][:2] == ["reward", "RELIC"])
            )
            and i + 1 < len(bb)
        ):
            following = bb[i + 1]
            if (
                visible(x["run"]) == visible(following["run"])
                and x["map"] == following["map"]
                and choices(x) == choices(following)
            ):
                alignments.append(
                    {
                        "teacher_step": x["step"],
                        "model_explicit_relic_step": y["step"],
                        "relic": y["action"][2] if y['action'][0] == 'reward' else y["action"][1],
                    }
                )
                bb.pop(i)
                y = bb[i]
        sx, sy = semantic(x), semantic(y)
        same = (
            visible(x["run"]) == visible(y["run"])
            and x["map"] == y["map"]
            and choices(x) == choices(y)
            and x["details"].get("context") == y["details"].get("context")
        )
        if sx != sy:
            gap = {}
            if not same and x['page'] == y['page'] == 'REWARDS':
                vx, vy = visible(x['run']), visible(y['run'])
                missing = collections.Counter(vx.pop('relics')) - collections.Counter(vy.pop('relics'))
                extra = collections.Counter(y['run']['relics']) - collections.Counter(x['run']['relics'])
                pending = [c for c in choices(y) if c[:2] == ['reward', 'RELIC']]
                remainder = [c for c in choices(y) if c[:2] != ['reward', 'RELIC']]
                claimed = collections.Counter()
                for following in bb[i:]:
                    if room_key(following) != room_key(y):
                        break
                    action = following['action']
                    if action[:2] == ['reward', 'RELIC']:
                        claimed[action[2]] += 1
                if missing and not extra and vx == vy and x['map'] == y['map'] and x['details'].get('context') == y['details'].get('context') and choices(x) == remainder and not (missing - collections.Counter(c[2] for c in pending)) and not (missing - claimed):
                    gap = {'automatic_reward_mismatch_verified': True, 'missing_auto_relics': list(missing.elements()), 'state_mismatch_reason': '老师已自动领取遗物；模型在显式领取前已作其它奖励动作，原始公开状态未对齐，单列而不算同局面策略分歧'}
            return {
                **gap,
                'teacher_step': x['step'],
                'model_step': y['step'],
                "key": pair["job"]["key"],
                "role": pair["job"]["character"],
                "ascension": pair["job"]["ascension"],
                "index": i,
                "floor": y["run"]["floor"],
                "page": y["page"],
                "teacher": sx,
                "model": sy,
                "strict_same_state": same,
                "automatic_equivalences": alignments,
                "teacher_run": x["run"],
                "model_run": y["run"],
            }
        if not same:
            return {
                "key": pair["job"]["key"],
                "role": pair["job"]["character"],
                "ascension": pair["job"]["ascension"],
                "page": "局面先变化",
                "strict_same_state": False,
                "floor": y["run"]["floor"],
                "teacher_step": x["step"],
                "model_step": y["step"],
                "different_run_keys": [
                    k for k in x["run"] if x["run"][k] != y["run"].get(k)
                ],
                "choices_equal": choices(x) == choices(y),
            }
    return {
        "key": pair["job"]["key"],
        "role": pair["job"]["character"],
        "ascension": pair["job"]["ascension"],
        "page": "未发现",
        "strict_same_state": False,
    }


def main():
    records = []
    first = []
    pairs = []
    for j in load(ROOT / "live-jobs.json"):
        pair = load(OUT / (j["key"] + ".json"))
        pairs.append(pair)
        for side in ("teacher", "model"):
            records.extend(measures(pair, side))
        first.append(divergence(pair))
    (OUT / "live-metrics.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records)
    )
    (OUT / "first-divergence.json").write_text(
        json.dumps(first, ensure_ascii=False, indent=2)
    )
    bosses = []
    for pair in pairs:
        if (
            pair["job"]["ascension"] != 10
            or pair["sides"]["model"]["result"]["win"]
            or not pair["sides"]["teacher"]["result"]["win"]
        ):
            continue
        key = pair["job"]["key"]
        for act in (1, 2, 3):
            rows = [
                r
                for r in records
                if r["key"] == key and r["kind"] == "boss" and r["act"] == act
            ]
            sides = {}
            for r in rows:
                sides.setdefault(r["side"], r)
            bosses.append(
                {
                    "key": key,
                    "role": pair["job"]["character"],
                    "act": act,
                    "sides": sides,
                }
            )
    (OUT / "a10-lost-bosses.json").write_text(
        json.dumps(bosses, ensure_ascii=False, indent=2)
    )
    print(
        {
            "records": len(records),
            "strict_first": sum(x["strict_same_state"] for x in first),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
