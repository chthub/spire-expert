"""逐条核对留出调用、置信度和路线；金额只按当页实际价格计算。"""

import collections
import json
import math
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from train.sft.unified_diff_extract import OUT, ROOT, TEACHER, WORKERS, lines, load


def wire(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def reply_call(r):
    m = r["reply"]["choices"][0]["message"]
    cs = m.get("tool_calls") or []
    if len(cs) != 1:
        return {"name": "无单工具调用", "arguments": {}}
    f = cs[0]["function"]
    try:
        return {
            "name": f["name"],
            "arguments": json.loads(f["arguments"])
            if isinstance(f["arguments"], str)
            else f["arguments"],
        }
    except (ValueError, TypeError):
        return {"name": "参数格式错误", "arguments": {}}


def normalized(c) -> dict[str, Any]:
    a = dict(c["arguments"])
    name = c["name"]
    for key, default in (
        {"离开": False, "领取": [], "弃药": []}
        if name == "奖励"
        else {"离开": False}
        if name == "购买"
        else {"动作": "使用"}
        if name == "药水"
        else {}
    ).items():
        if a.get(key) == default:
            a.pop(key)
    return {"name": name, "arguments": a}


def route(c):
    return c["arguments"].get("路线", []) if c["name"] == "前往" else []


def camp(c, before):
    seq = (
        c["arguments"].get("序列", [])
        if c["name"] == "篝火"
        else c["arguments"].get("选项", [])
        if c["name"] == "选择"
        else []
    )
    if not seq:
        return ("其他", None)
    x = seq[0]
    index = x[0] if isinstance(x, list) and x else x
    cs = [a for a in before["state"]["choices"] if a[0] == "rest"]
    if not isinstance(index, int) or not 0 < index <= len(cs):
        return ("其他", None)
    return (cs[index - 1][1], x[1:] if isinstance(x, list) else None)


def purchases(c, before):
    if c["name"] != "购买":
        return [], None
    items = before["observation"].get("extra", {}).get("shop", {}).get("items", [])
    ids = []
    total = 0
    for x in c["arguments"].get("序列", []):
        if isinstance(x, list):
            item = next((i for i in items if i["k"] == "REMOVAL"), None)
            identity = ["移除", *x[1:]]
        elif isinstance(x, int) and 0 < x <= len(items):
            item = items[x - 1]
            identity = [item["k"], item["id"]]
        else:
            return ids, None
        if item is None:
            return ids, None
        total += item["cost"]
        ids.append(identity)
    return ids, total


def reward_difference(r):
    items = {x["slot"] + 1: x for x in r.get("reward_items", [])}

    def picks(call):
        cards = []
        potions = []
        for value in call["arguments"].get("领取", []):
            slot = value[0] if isinstance(value, list) else value
            item = items.get(slot, {})
            if (
                item.get("kind") == "CardReward"
                and isinstance(value, list)
                and len(value) > 1
            ):
                cs = item.get("cards") or []
                i = value[1]
                if isinstance(i, int) and 0 < i <= len(cs):
                    cards.append(cs[i - 1]["id"])
            if item.get("kind") == "PotionReward":
                potions.append(slot)
        return cards, potions

    t, tp = picks(r["gold"])
    m, mp = picks(r["model"])
    r["teacher_cards"] = t
    r["model_cards"] = m
    if t and m and t != m:
        r["difference"] = "选牌不同（老师拿A模型拿B）"
    elif t and not m and r["model"]["arguments"].get("离开"):
        r["difference"] = "老师拿牌模型跳过"
    elif m and not t and r["gold"]["arguments"].get("离开"):
        r["difference"] = "老师跳过模型拿牌"
    elif tp != mp:
        r["difference"] = "药水取舍不同"
    return r


def process(group):
    path, records = group
    dialogue = load(TEACHER / path)
    demos = load((TEACHER / path).with_name("demonstrations.json"))
    demonstration = {
        (x["room_index"], x["turn_index"]): x for x in demos if x["role"] == "assistant"
    }
    parts = path.split("/")
    role = parts[1]
    asc = int(parts[2][1:])
    seed = parts[3]
    native = TEACHER / "native" / f"train-{role}-{parts[2]}-{seed}"
    states = {x["step"]: x for x in lines(native / "decisions.jsonl.gz")}
    result = []
    for target, pred in records:
        _, ri, ti = target["id"].rsplit("/", 2)
        demo = demonstration[int(ri), int(ti)]
        steps = demo["source_native_steps"]
        if steps:
            start = steps[0]
        else:
            turns = dialogue["rooms"][int(ri)]["turns"]
            nearby = next(
                (
                    t["native_steps"]
                    for t in reversed(turns[: int(ti)])
                    if t["role"] == "user" and t.get("native_steps")
                ),
                None,
            )
            if nearby:
                start = nearby[0]
            else:
                start = next(
                    d["source_native_steps"][0]
                    for d in demos
                    if d["room_index"] == int(ri) and d["source_native_steps"]
                )
        before = states[start]
        gold = target["gold"]
        model = reply_call(pred)
        probability = math.prod(demo["selected_probabilities"])
        p_bucket = (
            "<0.5"
            if probability < 0.5
            else "0.5–0.8"
            if probability < 0.8
            else "0.8–0.95"
            if probability <= 0.95
            else ">0.95"
        )
        if not demo["selected_probabilities"]:
            p_bucket = "无原生采样概率"
        r = {
            "id": target["id"],
            "role": role,
            "ascension": asc,
            "seed": seed,
            "page": target["subtype"],
            "strict": pred["correct"],
            "gold": gold,
            "model": model,
            "probability": probability,
            "probability_bucket": p_bucket,
            "equivalent": bool(pred["correct"]),
            "equivalence_proof": "严格相同" if pred["correct"] else None,
            "difference": "其他",
            "room": int(ri),
            "turn": int(ti),
            "native_step": start,
        }
        if normalized(gold) == normalized(model):
            r.update(equivalent=True, equivalence_proof="工具声明默认值与空列表归一")
        hp = before["state"]["run"]
        r["hp_ratio"] = hp["hp"] / hp["max_hp"]
        r["context"] = before["public_details"].get("context")
        r["choice_labels"] = []
        for i, c in enumerate(before["state"]["choices"]):
            if c[0] not in ("select", "event"):
                continue
            detail = before["public_details"]["choices"][i]
            root = detail.get("deck_index", -1)
            value = hp["deck"][root] if root >= 0 else [c, detail.get("b")]
            r["choice_labels"].append(value)
        if target["subtype"] == "REST_SITE":
            t, m = camp(gold, before), camp(model, before)
            r["teacher_camp"], r["model_camp"] = t, m
            r["difference"] = (
                "老师休息模型锻造"
                if t[0] == "HEAL" and m[0] == "SMITH"
                else "老师锻造模型休息"
                if t[0] == "SMITH" and m[0] == "HEAL"
                else "都锻造目标不同"
                if t[0] == m[0] == "SMITH" and t[1] != m[1]
                else "其他"
            )
        if target["subtype"] == "SHOP":
            t, tc = purchases(gold, before)
            m, mc = purchases(model, before)
            ts, ms = set(map(wire, t)), set(map(wire, m))
            r["difference"] = (
                "集合相同顺序不同"
                if ts == ms and t != m
                else "集合相同"
                if ts == ms
                else "模型子集"
                if ms < ts
                else "模型超集"
                if ts < ms
                else "交叉"
                if ms & ts
                else "完全不同"
            )
            r.update(
                teacher_amount=tc,
                model_amount=mc,
                amount_difference=mc - tc
                if mc is not None and tc is not None
                else None,
            )
        if target["subtype"] == "MAP":
            t, m = route(gold), route(model)
            front = lambda xs: [
                x
                for x in xs[
                    : next(
                        (i + 1 for i, x in enumerate(xs) if str(x).startswith("宝(")),
                        len(xs),
                    )
                ]
            ]
            r.update(
                route_equal=t == m,
                first_equal=bool(t and m and t[0] == m[0]),
                front_equal=bool(t and m and front(t) == front(m)),
                overlap=len(set(map(str, t)) & set(map(str, m))),
                teacher_length=len(t),
                model_length=len(m),
                room_differences={
                    kind: sum(str(x).startswith(kind + "(") for x in m)
                    - sum(str(x).startswith(kind + "(") for x in t)
                    for kind in ("火", "精", "店")
                },
            )
        if target["subtype"] in ("REWARDS", "CARD_REWARD", "BUNDLE"):

            def signature(c):
                a = c["arguments"]
                picks = a.get("领取", [])
                return (
                    collections.Counter(map(wire, picks)),
                    a.get("离开", False),
                    a.get("弃药", []),
                )

            t, m = signature(gold), signature(model)
            r["difference"] = (
                "领取集合相同顺序或写法不同"
                if t == m and gold != model
                else "老师拿模型跳"
                if t[0] and not m[0]
                else "老师跳模型拿"
                if not t[0] and m[0]
                else "药水取舍不同"
                if t[2] != m[2]
                else "选择不同"
            )
            r["reward_items"] = [
                {
                    k: v
                    for k, v in x.items()
                    if k in ("slot", "kind", "selected", "cards", "potion", "relic")
                }
                for x in before["public_details"].get("reward_items", [])
            ]
        # 同步保存前态与动作标识，供独立引擎分支核对，绝不据同集合直接宣称等效。
        if not r["strict"] and (
            r["difference"] in ("集合相同顺序不同", "领取集合相同顺序或写法不同")
            or normalized(gold) == normalized(model)
        ):
            r["engine_candidate"] = True
        result.append(r)
    return result


def main():
    targets = {
        x["id"]: x for x in lines(ROOT / "eval-targets.jsonl") if x["task"] == "teacher"
    }
    groups = collections.defaultdict(list)
    for pred in lines(ROOT / "eval/final/offline.jsonl"):
        if pred["task"] != "teacher":
            continue
        path, _, _ = pred["id"][8:].rsplit("/", 2)
        groups[path].append((targets[pred["id"]], pred))
    results = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for rows in pool.map(process, groups.items()):
            results.extend(rows)
    expected_strict = sum(r["correct"] for r in lines(ROOT / "eval/final/offline.jsonl") if r["task"] == "teacher")
    assert len(results) == len(targets) and sum(x["strict"] for x in results) == expected_strict
    (OUT / "holdout.jsonl").write_text("".join(wire(x) + "\n" for x in results))
    print(
        {
            "n": len(results),
            "strict": sum(x["strict"] for x in results),
            "equivalent": sum(x["equivalent"] for x in results),
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
