"""生成决策差异表与可复核原件；只在旧报告末尾追加一个新节。"""

import collections
import csv
import json

from train.sft.unified_diff_extract import OUT, ROOT, lines, load

TERMS = {x["id"]: x["zhs"] for x in load("gamedb/v0.111.0/terms.json")["terms"]}
LOC = {
    x["key"]: x["zh_cn"] for x in lines("gamedb/raw/game_loc/v0.111.1/本地化全量.jsonl")
}
ROLES = {
    "DEFECT": "故障机器人",
    "IRONCLAD": "铁甲战士",
    "SILENT": "静默猎手",
    "REGENT": "储君",
    "NECROBINDER": "亡灵契约师",
}


METRIC_LABELS = {
    "hp": "生命",
    "deck": "牌数",
    "upgraded": "已升级牌数",
    "relics": "遗物数",
    "potions": "持药数",
}
PAGE_LABELS = {
    "REWARDS": "奖励",
    "MAP": "地图",
    "EVENT": "事件",
    "SHOP": "商店",
    "CARD_REWARD": "选牌",
    "CARD_SELECT": "选牌目标",
    "REST_SITE": "篝火",
    "TREASURE": "宝箱",
}


def name(x):
    if x is None:
        return "跳过"
    if isinstance(x, list):
        return "／".join(name(v) for v in x if v is not None)
    if isinstance(x, dict):
        if "id" in x:
            return (
                name(x["id"])
                + ("+" if x.get("up", 0) else "")
                + ("【" + name(x["ench"]) + "】" if x.get("ench") else "")
            )
        return json.dumps(x, ensure_ascii=False)
    text = str(x)
    if ".dialogue." in text:
        entity, page = text.rsplit(".dialogue.", 1)
        return name(entity) + "·对话第" + str(int(page) + 1) + "页"
    for prefix in ("CARD.", "RELIC.", "POTION.", "ENCOUNTER."):
        text = text.removeprefix(prefix)
    labels = {
        "rest": "篝火",
        "HEAL": "休息",
        "SMITH": "锻造",
        "card_reward": "选牌",
        "card_alt": "跳过选牌",
        "ALT:SKIP": "跳过",
        "event": "事件",
        "select": "选牌",
        "map": "选路",
        "buy": "购买",
        "CARD": "卡牌",
        "RELIC": "遗物",
        "POTION": "药水",
        "REMOVAL": "移除",
        "leave": "离开",
        "reward": "奖励",
        "relic": "遗物",
    }
    return TERMS.get(
        text,
        LOC.get(
            text + ".title", TERMS.get(text.rsplit(".", 1)[-1], labels.get(text, text))
        ),
    )


def call_description(r, call):
    if call["name"] == "选择":
        values = call["arguments"].get("选项", [])
        labels = r.get("choice_labels", [])
        return "；".join(
            name(labels[v - 1])
            if isinstance(v, int) and 0 < v <= len(labels)
            else name(v)
            for v in values
        )
    return json.dumps(call, ensure_ascii=False, sort_keys=True)


def ratio(k, n):
    return f"{k}/{n}（{100 * k / n:.1f}%）" if n else "无该类样本（0个）"


def dist(xs):
    if not xs:
        return "无记录（0个）"
    xs = sorted(xs)

    def q(p):
        i = (len(xs) - 1) * p
        j = int(i)
        return xs[j] + (i - j) * (xs[min(j + 1, len(xs) - 1)] - xs[j])

    return (
        "／".join(f"{x:.2f}" for x in (xs[0], q(0.25), q(0.5), q(0.75), xs[-1]))
        + f"（n={len(xs)}）"
    )


def groups():
    return (
        [("全部", None, None)]
        + [(f"A{a}", a, None) for a in (0, 5, 10)]
        + [(f"{ROLES[r]}/A{a}", a, r) for r in ROLES for a in (0, 5, 10)]
    )


def select(rows, a=None, role=None, side=None, kind=None):
    return [
        r
        for r in rows
        if (a is None or r["ascension"] == a)
        and (role is None or r["role"] == role)
        and (side is None or r.get("side") == side)
        and (kind is None or r.get("kind") == kind)
    ]


def table(out, head, rows):
    out.extend(
        ["", "|" + "|".join(head) + "|", "|" + "|".join("---" for _ in head) + "|"]
    )
    out.extend(
        "|" + "|".join(str(x).replace("|", "／").replace("\n", " ") for x in row) + "|"
        for row in rows
    )


def csv_out(filename, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / filename).open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False)
                    if isinstance(v, (list, dict))
                    else v
                    for k, v in row.items()
                }
            )


def main():
    metrics = list(lines(OUT / "live-metrics.jsonl"))
    hold = list(lines(OUT / "holdout.jsonl"))
    first = load(OUT / "first-divergence.json")
    bosses = load(OUT / "a10-lost-bosses.json")
    for path in (OUT / "engine-equivalence-v2").glob("*.json"):
        e = load(path)
        if e.get("equivalent"):
            row = next(r for r in hold if r["id"] == e["id"])
            row.update(equivalent=True, equivalence_proof="原生双分支回放")
    from train.sft.unified_diff_holdout import reward_difference

    for r in hold:
        if r["page"] in ("REWARDS", "CARD_REWARD", "BUNDLE"):
            reward_difference(r)
    eq = sum(r["equivalent"] for r in hold)
    high = [r for r in hold if r["probability_bucket"] == ">0.95"]
    strict_first = [x for x in first if x["strict_same_state"]]
    fc = collections.Counter(x["page"] for x in strict_first)
    lost3 = [x for x in bosses if x["act"] == 3 and len(x["sides"]) == 2]
    changes = []
    for kind, label, predicate in [
        ("camp", "篝火休息率", lambda r: r["decision"] == "休息"),
        ("card_reward", "选牌跳过率", lambda r: r["skip"]),
        ("shop", "可移除却未移除率", lambda r: not r["removed"]),
    ]:
        values = []
        for s in ("teacher", "model"):
            rows = select(metrics, 10, side=s, kind=kind)
            if kind == "shop":
                rows = [r for r in rows if r["can_remove"]]
            values.append((sum(predicate(r) for r in rows), len(rows)))
        if all(n for k, n in values):
            changes.append(
                (
                    abs(values[1][0] / values[1][1] - values[0][0] / values[0][1]),
                    label,
                    values,
                )
            )
    changes.sort(reverse=True)
    top = "；".join(
        f"{label}：模型{ratio(*vs[1])}、老师{ratio(*vs[0])}"
        for _, label, vs in changes[:3]
    )
    btext = "；".join(
        f"{METRIC_LABELS[field]}：模型{dist([b['sides']['model'][field] for b in lost3])}、老师{dist([b['sides']['teacher'][field] for b in lost3])}"
        for field in ("hp", "deck", "upgraded", "relics", "potions")
    )
    out = [
        "## 决策差异",
        "",
        "A10三项全局行为率差异：" + top + "。",
        f"首次分歧最常见界面：{PAGE_LABELS.get(fc.most_common(1)[0][0], fc.most_common(1)[0][0])}，{ratio(fc.most_common(1)[0][1], len(first))}；已核验同局面{len(strict_first)}/300对。",
        f"按已证实净结果一致：{ratio(eq, len(hold))}；原严格一致{ratio(sum(r['strict'] for r in hold), len(hold))}。",
        f"老师所选净调用概率>0.95：严格一致{ratio(sum(r['strict'] for r in high), len(high))}；净结果一致{ratio(sum(r['equivalent'] for r in high), len(high))}。",
        f"A10模型输老师赢、双方均进入第三幕首领的{len(lost3)}对：{btext}。",
        "",
        "本节包含末步模型与老师各300开局、留出21,488次调用；所有整局行为按各自实际轨迹统计。首次分歧另核对公开状态；同开局后已分支的行为统计不当成同局面对照。分布顺序均为最小／P25／中位／P75／最大。",
        "",
        "对齐3局宝箱接口差异：老师自动领取、模型显式领取同件遗物；核对领取后的完整公开状态与动作菜单相同，再继续寻找首次策略分歧。选牌统计纳入未打开奖励卡组即离开所形成的跳过；同名牌含升级版合并。移除数按相邻原生动作后主牌组张数减少计，明确永久移除选择同时获得牌时补记；张数不变的变化不计。",
        "### 一、整局行为",
    ]
    out += ["", "#### 篝火"]
    rows = []
    for label, a, role in groups():
        for side in ("teacher", "model"):
            rs = select(metrics, a, role, side, "camp")
            n = len(rs)
            rows.append(
                [
                    label,
                    side,
                    *[
                        ratio(sum(r["decision"] == k for r in rs), n)
                        for k in ("休息", "锻造", "其他")
                    ],
                ]
            )
    table(out, ["分组", "执行者", "休息", "锻造", "其他"], rows)
    rows = []
    for label, a, role in groups():
        for side in ("teacher", "model"):
            for bucket in ("<30%", "30–50%", "50–70%", ">70%"):
                rs = [
                    r
                    for r in select(metrics, a, role, side, "camp")
                    if r["hp_bucket"] == bucket
                ]
                rows.append(
                    [
                        label,
                        side,
                        bucket,
                        ratio(sum(r["decision"] == "休息" for r in rs), len(rs)),
                    ]
                )
    table(out, ["分组", "执行者", "入场HP／最大HP", "休息率"], rows)
    rows = []
    for label, a, role in groups():
        for side in ("teacher", "model"):
            counts = collections.Counter(
                r["card"] for r in select(metrics, a, role, side, "upgrade")
            )
            rows.extend([label, side, name(c), n] for c, n in counts.most_common(15))
    table(out, ["分组", "执行者", "锻造目标前15", "次数"], rows)
    out += ["", "#### 选牌与终局牌组"]
    rows = []
    for label, a, role in groups():
        for side in ("teacher", "model"):
            ds = select(metrics, a, role, side, "deck")
            for act in (1, 2, 3):
                rs = [
                    r
                    for r in select(metrics, a, role, side, "card_reward")
                    if r["act"] == act
                ]
                rows.append(
                    [label, side, act, ratio(sum(r["skip"] for r in rs), len(rs))]
                )
            rows.append(
                [
                    label,
                    side,
                    "终局",
                    "张数 "
                    + dist([r["size"] for r in ds])
                    + "；升级 "
                    + dist([r["upgraded"] for r in ds])
                    + "；移除 "
                    + dist([r["removed"] for r in ds]),
                ]
            )
    table(out, ["分组", "执行者", "幕／终局", "跳过率／终局分布"], rows)
    rows = []
    for glabel, a, grole in groups():
        counts = {}
        for side in ("teacher", "model"):
            offered = collections.Counter()
            picked = collections.Counter()
            for r in select(metrics, a, grole, side, kind="card_reward"):
                offered.update(set(r["offered"]))
                if r["selected"]:
                    picked[r["selected"]] += 1
            counts[side] = (offered, picked)
        candidates = set(counts["teacher"][0]) & set(counts["model"][0])
        ranked = []
        for c in candidates:
            t, m = counts["teacher"], counts["model"]
            if min(t[0][c], m[0][c]) < 8:
                continue
            ranked.append((abs(m[1][c] / m[0][c] - t[1][c] / t[0][c]), c))
        for _, c in sorted(ranked, reverse=True)[:20]:
            rows.append(
                [
                    glabel,
                    name(c),
                    ratio(counts["teacher"][1][c], counts["teacher"][0][c]),
                    ratio(counts["model"][1][c], counts["model"][0][c]),
                ]
            )
    table(out, ["分组", "两边均提供≥8次的牌", "老师选取", "模型选取"], rows)
    out += ["", "#### 商店"]
    rows = []
    for label, a, role in groups():
        for side in ("teacher", "model"):
            ss = select(metrics, a, role, side, "shop")
            eligible = [r for r in ss if r["can_remove"]]
            rows.append(
                [
                    label,
                    side,
                    dist([r["spend_ratio"] for r in ss]),
                    dist([r["remaining"] for r in ss]),
                    ratio(sum(not r["removed"] for r in eligible), len(eligible)),
                ]
            )
    table(
        out,
        [
            "分组",
            "执行者",
            "花费／入店金币分布",
            "离店金币分布",
            "入店买得起移除却没移除",
        ],
        rows,
    )
    rows = []
    for label, a, role in groups():
        for side in ("teacher", "model"):
            ps = select(metrics, a, role, side, "purchase")
            total = sum(r["amount"] for r in ps)
            for kind in ("CARD", "RELIC", "POTION", "REMOVAL"):
                rs = [r for r in ps if r["category"] == kind]
                rows.append(
                    [
                        label,
                        side,
                        kind,
                        len(rs),
                        sum(r["amount"] for r in rs),
                        ratio(sum(r["amount"] for r in rs), total),
                    ]
                )
    table(out, ["分组", "执行者", "类别", "次数", "金币", "占购物总金币"], rows)
    out += ["", "#### 路线"]
    rows = []
    for label, a, role in groups():
        for side in ("teacher", "model"):
            for act in (1, 2, 3):
                rs = [
                    r
                    for r in select(metrics, a, role, side, "route")
                    if r["act"] == act
                ]
                e = [
                    r
                    for r in select(metrics, a, role, side, "elite_fire")
                    if r["act"] == act
                ]
                rows.append(
                    [
                        label,
                        side,
                        act,
                        *[
                            dist([r["count"] for r in rs if r["category"] == k])
                            for k in ("Elite", "RestSite", "Shop", "Unknown")
                        ],
                        ratio(sum(r["has_fire"] for r in e), len(e)),
                    ]
                )
    table(
        out,
        ["分组", "执行者", "幕", "精英", "篝火", "商店", "问号", "精英前两格有火"],
        rows,
    )
    rows = []
    for label, a, role in groups():
        ps = select(metrics, a, role, "model", "plan")
        rows.append(
            [
                label,
                ratio(sum(r["completed"] for r in ps), len(ps)),
                ratio(sum(r["changed"] for r in ps), len(ps)),
                ratio(sum(r["rewrites"] > 0 for r in ps), len(ps)),
                dist([r["rewrites"] for r in ps]),
                ratio(sum(r["terminated_before_end"] for r in ps), len(ps)),
            ]
        )
    table(
        out,
        [
            "模型分组",
            "首条路线走完",
            "实际走离首条路线",
            "有改写计划调用",
            "每幕改写次数",
            "仍在原路线前缀即终止",
        ],
        rows,
    )
    out += [
        "",
        "300局实时老师的原件只逐格选择，未记录预先给出的整条路线；其“走完首条整条计划／改计划率”无可识别分母，保留未记录，不将事后走过路线伪作事前计划。",
    ]
    out += ["", "#### 药水"]
    rows = []
    for label, a, role in groups():
        for side in ("teacher", "model"):
            audits = []
            for j in load(ROOT / "live-jobs.json"):
                if (
                    a is not None
                    and j["ascension"] != a
                    or role is not None
                    and j["character"] != role
                ):
                    continue
                p = OUT / "replay-v2" / side / j["key"] / "potion-audit.json"
                if p.exists():
                    audits.append(load(p)["counts"])
            os = select(metrics, a, role, side, "potion_outside")
            keys = [r["key"] for r in select(metrics, a, role, side, "deck")]
            used = collections.Counter(
                r["key"] for r in os if r["mode"] in ("potion", "use_potion")
            )
            discarded = collections.Counter(
                r["key"] for r in os if r["mode"] == "discard_potion"
            )
            forgone = collections.Counter()
            for r in select(metrics, a, role, side, "potion_forgone"):
                forgone[r["key"]] += r["count"]
            rows.append(
                [
                    label,
                    side,
                    len(audits),
                    dist([r.get("obtained", 0) for r in audits]),
                    dist([r.get("combat_used", 0) for r in audits]),
                    dist([r.get("combat_automatic", 0) for r in audits]),
                    str(sum(used.values())) + "；" + dist([used[k] for k in keys]),
                    str(sum(discarded.values()))
                    + "；"
                    + dist([discarded[k] for k in keys]),
                    str(sum(forgone.values()))
                    + "；"
                    + dist([forgone[k] for k in keys]),
                ]
            )
    table(
        out,
        [
            "分组",
            "执行者",
            "已逐动作回放局数",
            "每局获得",
            "每局战内主动使用",
            "每局自动触发消失",
            "战外使用：总数；每局分布",
            "主动弃药：总数；每局分布",
            "离开奖励页放弃药水：总数；每局分布",
        ],
        rows,
    )
    rows = []
    for label, a, role in groups():
        for side in ("teacher", "model"):
            for act in (1, 2, 3):
                rs = [
                    r for r in select(metrics, a, role, side, "boss") if r["act"] == act
                ]
                rows.append([label, side, act, dist([r["potions"] for r in rs])])
    table(out, ["分组", "执行者", "首领幕", "入场持药数"], rows)
    out += ["", "#### 事件选项与死亡"]
    event_tables = []
    for glabel, a, grole in groups():
        rs = [
            r for r in select(metrics, a, grole, kind="event") if r["page"] == "EVENT"
        ]
        c = collections.defaultdict(
            lambda: collections.defaultdict(collections.Counter)
        )
        for r in rs:
            c[r["event"]][r["side"]][json.dumps(r["option"], ensure_ascii=False)] += 1
        rank = []
        for event, vs in c.items():
            t, m = vs["teacher"], vs["model"]
            nt, nm = sum(t.values()), sum(m.values())
            if min(nt, nm) < 8:
                continue
            tv = sum(abs(t[x] / nt - m[x] / nm) for x in t.keys() | m.keys()) / 2
            rank.append((tv, event, t, m))
        for tv, event, t, m in sorted(rank, reverse=True)[:10]:
            for option in t.keys() | m.keys():
                event_tables.append(
                    [
                        glabel,
                        name(event),
                        name(json.loads(option)),
                        ratio(t[option], sum(t.values())),
                        ratio(m[option], sum(m.values())),
                        f"{tv:.3f}",
                    ]
                )
    table(
        out,
        ["分组", "事件／选牌情境", "选项", "老师", "模型", "选项分布总变差"],
        event_tables,
    )
    rows = []
    for label, a, role in groups():
        for side in ("teacher", "model"):
            ds = select(metrics, a, role, side, "death")
            rows.append(
                [
                    label,
                    side,
                    dist([r["floor"] for r in ds]),
                    "; ".join(
                        f"{name(c)} {n}"
                        for c, n in collections.Counter(
                            r["encounter"] for r in ds
                        ).most_common(10)
                    ),
                ]
            )
    table(out, ["分组", "执行者", "阵亡层数", "死亡遭遇前十"], rows)
    rows = []
    for role in (None, *ROLES):
        for act in (1, 2, 3):
            bs = [
                b
                for b in bosses
                if b["act"] == act and (role is None or b["role"] == role)
            ]
            both = [b for b in bs if len(b["sides"]) == 2]
            for field in ("hp", "hp_ratio", "deck", "upgraded", "relics", "potions"):
                rows.append(
                    [
                        "全部" if role is None else ROLES[role],
                        act,
                        len(bs),
                        len(both),
                        sum("teacher" not in b["sides"] for b in bs),
                        sum("model" not in b["sides"] for b in bs),
                        METRIC_LABELS.get(
                            field, "生命比例" if field == "hp_ratio" else field
                        ),
                        dist([b["sides"]["teacher"][field] for b in both]),
                        dist([b["sides"]["model"][field] for b in both]),
                        dist(
                            [
                                b["sides"]["model"][field]
                                - b["sides"]["teacher"][field]
                                for b in both
                            ]
                        ),
                    ]
                )
    table(
        out,
        [
            "A10模型输老师赢",
            "幕",
            "对局数",
            "双方均到首领",
            "老师未到场",
            "模型未到场",
            "指标",
            "老师",
            "模型",
            "模型−老师配对差",
        ],
        rows,
    )
    out += ["", "#### 首次分歧"]
    rows = []
    for label, a, role in groups():
        fs = select(first, a, role)
        for page, n in collections.Counter(
            x["page"] if x["strict_same_state"] else "未证实同局面" for x in fs
        ).most_common():
            xs = [x for x in fs if x["page"] == page and x["strict_same_state"]]
            rows.append(
                [label, page, ratio(n, len(fs)), dist([x["floor"] for x in xs])]
            )
    table(out, ["分组", "界面", "首次分歧类别", "首次分歧层数"], rows)
    for page in sorted(fc):
        xs = [x for x in strict_first if x["page"] == page]
        pairs = collections.Counter(
            (
                json.dumps(x["teacher"], ensure_ascii=False),
                json.dumps(x["model"], ensure_ascii=False),
            )
            for x in xs
        )
        table(
            out,
            ["首次分歧/" + page, "老师", "模型", "次数"],
            [
                [page, name(json.loads(t)), name(json.loads(m)), n]
                for (t, m), n in pairs.most_common(10)
            ],
        )
    out += [
        "",
        "### 二、留出同局面的不一致构成",
        "",
        "留出商店金额按同页初始报价合计；购买后折扣变化不计入该意图对比，全局轨迹的购物花费则使用实际扣款。默认值归一依据八工具声明；集合相同不直接判等。不同顺序另做原生双分支回放，比较公开状态、随机计数与奖励选择状态；尚未证实等效的条目保留在不一致中。",
    ]
    rows = []
    for label, a, role in groups():
        hs = select(hold, a, role)
        for page in sorted({r["page"] for r in hs}):
            xs = [r for r in hs if r["page"] == page]
            bad = [r for r in xs if not r["strict"]]
            rows.append(
                [
                    label,
                    page,
                    ratio(sum(r["strict"] for r in xs), len(xs)),
                    ratio(sum(r["equivalent"] for r in xs), len(xs)),
                    ratio(sum(r["equivalent"] for r in bad), len(bad)),
                    len(bad),
                    "; ".join(
                        f"{k}:{v}"
                        for k, v in collections.Counter(
                            r["difference"] for r in bad
                        ).most_common()
                    ),
                ]
            )
    table(
        out,
        [
            "分组",
            "界面",
            "严格一致",
            "已证实净结果一致",
            "仅写法／顺序等效占严格不一致",
            "严格不一致数",
            "分歧构成",
        ],
        rows,
    )
    rows = []
    for label, a, role in groups():
        for bucket in ("<30%", "30–50%", "50–70%", ">70%"):
            from train.sft.unified_diff_live import hp_bucket

            xs = [
                r
                for r in select(hold, a, role)
                if r["page"] == "REST_SITE"
                and hp_bucket(r["hp_ratio"], 1) == bucket
                and not r["strict"]
            ]
            rows.append(
                [
                    label,
                    bucket,
                    len(xs),
                    *[
                        (sum(r["difference"] == k for r in xs))
                        for k in (
                            "老师休息模型锻造",
                            "老师锻造模型休息",
                            "都锻造目标不同",
                        )
                    ],
                ]
            )
    table(
        out, ["分组", "HP桶", "篝火不一致", "师休模锻", "师锻模休", "同锻不同牌"], rows
    )
    rows = []
    for label, a, role in groups():
        rs = [r for r in select(hold, a, role) if r["page"] == "MAP"]
        shop = [r for r in select(hold, a, role) if r["page"] == "SHOP"]
        rows.append(
            [
                label,
                ratio(sum(r["route_equal"] for r in rs), len(rs)),
                ratio(sum(r["first_equal"] for r in rs), len(rs)),
                ratio(sum(r["front_equal"] for r in rs), len(rs)),
                dist([r["overlap"] for r in rs]),
                *[
                    dist([r["room_differences"][k] for r in rs])
                    for k in ("火", "精", "店")
                ],
                dist(
                    [
                        r["amount_difference"]
                        for r in shop
                        if r["amount_difference"] is not None
                    ]
                ),
            ]
        )
    table(
        out,
        [
            "分组",
            "整条路线相同",
            "第一步相同",
            "到首宝箱前半程相同",
            "重合格数",
            "篝火差",
            "精英差",
            "商店差",
            "购物初始报价金额差（模型−老师）",
        ],
        rows,
    )
    for page in ("EVENT", "CARD_SELECT", "REWARDS", "CARD_REWARD"):
        rs = [r for r in hold if r["page"] == page and not r["strict"]]
        cnt = collections.Counter(
            (
                name(r.get("context")),
                call_description(r, r["gold"]),
                call_description(r, r["model"]),
            )
            for r in rs
        )
        table(
            out,
            [page + "最常见分歧", "情境", "老师选择／调用", "模型选择／调用", "次数"],
            [[page, ctx, t, m, n] for (ctx, t, m), n in cnt.most_common(10)],
        )
    out += ["", "### 三、老师置信度"]
    rows = []
    for label, a, role in groups():
        for bucket in ("<0.5", "0.5–0.8", "0.8–0.95", ">0.95", "无原生采样概率"):
            xs = [r for r in select(hold, a, role) if r["probability_bucket"] == bucket]
            rows.append(
                [
                    label,
                    bucket,
                    ratio(sum(r["strict"] for r in xs), len(xs)),
                    ratio(sum(r["equivalent"] for r in xs), len(xs)),
                ]
            )
    table(out, ["分组", "老师所选净调用联合概率", "严格一致", "净结果一致"], rows)
    evidence = []
    for page in sorted({r["page"] for r in hold}):
        rs = [r for r in hold if r["page"] == page]
        hi = [r for r in rs if r["probability_bucket"] == ">0.95"]
        evidence.append(
            {
                "category": page,
                "n": len(rs),
                "strict_correct": sum(r["strict"] for r in rs),
                "net_correct": sum(r["equivalent"] for r in rs),
                "high_n": len(hi),
                "high_strict_correct": sum(r["strict"] for r in hi),
                "high_net_correct": sum(r["equivalent"] for r in hi),
            }
        )
    table(
        out,
        ["界面", "全部净结果一致", "老师>0.95时严格一致", "老师>0.95时净结果一致"],
        [
            [
                r["category"],
                ratio(r["net_correct"], r["n"]),
                ratio(r["high_strict_correct"], r["high_n"]),
                ratio(r["high_net_correct"], r["high_n"]),
            ]
            for r in evidence
        ],
    )
    (OUT / "category-evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n"
    )
    out += [
        "",
        "概率采用所选原生动作条件概率连乘，与训练过滤口径相同；没有原生采样动作的调用单列，不把空乘积1混入高置信桶。",
        "",
        "### 核对与原件",
        "",
        f"- 原始300对和21,488调用逐条派生记录均在 `{OUT}`。",
        "- 已记录的“其他”药水移出与自动触发分别保留；未记录的事前路线不补写。",
        "- 先前报告正文保持原字节，新节仅追加；所有分析CPU执行、单阶段最多15个解析worker或7个回放worker。",
    ]
    report = "\n".join(out) + "\n"
    (OUT / "decision-diff.md").write_text(report)
    human_metrics = []
    for r in metrics:
        rr = dict(r)
        for key in ("card", "offered", "selected", "encounter", "event", "item"):
            if key in rr:
                rr[key + "_name"] = name(rr[key])
        human_metrics.append(rr)
    csv_out("live-metrics.csv", human_metrics)
    csv_out("holdout.csv", hold)
    csv_out("first-divergence.csv", first)
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "strict": sum(r["strict"] for r in hold),
                "net": eq,
                "n": len(hold),
                "high_confidence_correct": sum(r["strict"] for r in high),
                "high_confidence_n": len(high),
                "first_divergence_confirmed": len(strict_first),
                "a10_lost_both_third_boss": len(lost3),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(OUT / "decision-diff.md")


if __name__ == "__main__":
    main()
