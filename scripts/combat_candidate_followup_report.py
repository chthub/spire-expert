"""复核原面板根统计，并汇总生成牌补采结果。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

from scripts import combat_candidate_resolution as cr
from scripts.combat_candidate_followup import OUT, read_panel
from scripts.combat_candidate_summary import (
    SCORE_HP,
    bounds,
    dist,
    examples,
    frac,
    root_metrics,
    truth_stats,
)
from scripts.combat_decision_trace import JsonObject, action_key

REPORT = Path("log/战斗MCTS候选区分度诊断.md")
HEADER = "## 8. 续查一：同牌同目标的根统计"
GROUPS = {"generated": "从生成牌中选牌", "entropy": "熵的变牌目标", "cast": "手持生成牌的普通出牌"}


def group_copies(point: JsonObject, hand: list[JsonObject]) -> list[list[tuple[int, int]]]:
    """按完整牌面（不含实例编号）和目标归组，包含未独立给分的合法副本。"""
    groups: dict[tuple[str, int | None], list[tuple[int, int]]] = defaultdict(list)
    for i, cand in enumerate(point["candidates"]):
        for a in [cand["action"], *cand["aliases"]]:
            key = action_key(a)
            if key[0] != "play":
                continue
            c = {k: v for k, v in hand[key[1]].items() if k not in {"stable_idx", "uid", "index"}}
            groups[json.dumps(c, sort_keys=True), key[2]].append((key[1], i))
    return [rows for rows in groups.values() if len(rows) > 1]


def root_orders(root: JsonObject) -> dict[str, list[int]]:
    rows = root["actions"]
    valid = [i for i, r in enumerate(rows) if r["visits"] > 0 and r["q"] is not None]
    q, v = max(rows[i]["q"] for i in valid), max(rows[i]["visits"] for i in valid)
    return {"q": [i for i in valid if rows[i]["q"] == q], "visits": [i for i in valid if rows[i]["visits"] == v]}


def search_seed(base: int, step: int) -> int:
    mask, inc = (1 << 64) - 1, 0x9E3779B97F4A7C15
    z = ((base ^ ((step + 1) * inc & mask)) + inc) & mask
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & mask
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & mask
    return z ^ (z >> 31)


def rule_probe(cs: Any, room: str, seed: int, step: int, action: JsonObject | None = None) -> JsonObject:
    result = cr.s.tie_rule_picks(cs, tier="common" if room == "monster" else room, sims=1000,
                                seed=search_seed(seed, step), arms=["none"], human=action)
    pick = result["pick"]
    if action is not None and pick["key"] != result["human"]:
        raise ValueError(f"重搜的规则解释与原实选不同：{step}")
    return pick


def historical_boss() -> JsonObject:
    d = cr.load(release_path('COMBAT_CANDIDATE_FOLLOWUP_REPORT_DATA_COMBAT_PRIOR_DECISION_TRACE_A_IRONCLAD_24_07_JSON', 'data/combat_prior/decision_trace/A_Ironclad_24_07.json'))
    source, line = d["entry_source"].rsplit(":", 1)
    row = cr.entry((source, int(line)))
    rm = cr.make_entry(row)
    seed = d["search"]["seed"]
    agent = cr.CombatTeacher(seed=seed, sims=1000, boss_sims=1000).agent
    step = 27
    for check in d["steps"][:step]:
        if agent.step(rm)["action"] != check["chosen_action"]:
            raise ValueError("首领战无药重放与历史动作不同")
    cs = rm.combat_state()
    cr.empty_belt(cs)
    got = agent.step(rm)
    old = d["steps"][step]
    stats = {action_key(x["action"]): (x["q"], x["visits"]) for x in got["combat_search"]["actions"]}
    if got["action"] != old["chosen_action"] or any(
        stats[action_key(x["action"])] != (x["q"], x["visits"]) for x in old["candidates"] if x["visits"]
    ):
        raise ValueError("首领战无药重放与历史根统计不同")
    return {"id": "A_Ironclad_24_07 / 第 28 步", "rule": rule_probe(cs, "boss", seed, step)["rule"],
            "actions": [{k: x[k] for k in ("label", "visits", "q", "chosen")} for x in old["candidates"]]}


def old_audit(out: Path) -> JsonObject:
    cr.configure("combo")
    points = cr.load(cr.OUT / "panel.json")
    dup, mismatch, focus = [], [], []
    for p in points:
        row, rm = cr.restore(p)
        cs = rm.combat_state()
        root = p["trace_root"]
        stats = root["actions"]
        gs = group_copies(p, cr.s.state_to_dict(cs)["deck"]["hand"])
        for group in gs:
            idx = sorted({j for _, j in group})
            visited = [i for i in idx if stats[i]["visits"]]
            qs = [stats[i]["q"] for i in visited]
            repeat_gaps = []
            if len(visited) == 1:
                runs = cr.load(cr.OUT / "noise" / f"{p['id']}.json")["data"]
                qq = [r["actions"][visited[0]]["q"] for r in runs[:20]]
                repeat_gaps = [abs(x-y) for x, y in zip(qq[::2], qq[1::2], strict=True) if x is not None and y is not None]
            dup.append({"id": p["id"], "slots": [k+1 for k, _ in group], "visited": len(visited),
                        "eligible": len(group), "same_candidate_aliases": len(group)-len(idx),
                        "actions": [{"candidate": p["candidates"][j]["label"], **stats[j]} for j in idx],
                        "visits": sum(stats[i]["visits"] for i in visited),
                        "extra_visits": sum(stats[i]["visits"] for i in visited) - max([0, *(stats[i]["visits"] for i in visited)]),
                        "pair_gaps": [abs(a-b) for a, b in combinations(qs, 2)], "repeat_gaps": repeat_gaps})
        orders = root_orders(root)
        chosen = root["chosen"]
        if any(chosen not in v for v in orders.values()):
            action = p["candidates"][chosen]["action"]
            rule = rule_probe(cs, p["room"], 8291, p["step"], action)["rule"]
            t = cr.load(cr.OUT / "truth" / f"{p['id']}.json")["data"]
            hp = p["view"]["player"]["hp"]
            for criterion, best in orders.items():
                if chosen in best:
                    continue
                secondary = "visits" if criterion == "q" else "q"
                alter = max(best, key=lambda i: (stats[i][secondary], -i))
                cmp = [hp - x["hp"] for x in t[alter]]
                orig = [hp - x["hp"] for x in t[chosen]]
                mismatch.append({"id": p["id"], "kind": p["kind"], "room": p["room"], "criterion": criterion, "rule": rule,
                                 "orig": orig, "alt": cmp, "delta": mean(cmp)-mean(orig),
                                 "chosen": p["candidates"][chosen]["label"], "alternative": p["candidates"][alter]["label"],
                                 "deaths_or": sum(r["dead"] for r in t[chosen]), "deaths_alt": sum(r["dead"] for r in t[alter]),
                                 "deaths_new": sum(not a["dead"] and b["dead"] for a, b in zip(t[chosen], t[alter], strict=True)),
                                 "deaths_avoided": sum(a["dead"] and not b["dead"] for a, b in zip(t[chosen], t[alter], strict=True))})
        if p["id"] in {"A_Necrobinder_06_02__018", "A_Necrobinder_06_02__019"}:
            run = cr.make_entry(row)
            agent = cr.CombatTeacher(seed=8291, sims=1000, boss_sims=1000).agent
            for a in p["prefix"]:
                if agent.step(run)["action"] != a:
                    raise ValueError("原面板动作未复现")
            if cr.root_stats(agent.step(run), p["candidates"]) != root:
                raise ValueError("原面板根统计未复现")
            focus.append({"id": p["id"], "rule": rule_probe(cs, p["room"], 8291, p["step"])["rule"],
                          "actions": [{"label": c["label"], **st, "chosen": i == chosen}
                                      for i, (c, st) in enumerate(zip(p["candidates"], stats, strict=True))]})
    dup_ids = {x["id"] for x in dup}
    direct = len({x["id"] for x in dup if x["visited"] > 1})
    pairs = [y for x in dup for y in x["pair_gaps"]]
    report: JsonObject = {"points": len(points), "plays": sum(p["kind"] == "play" for p in points),
              "total_visits": sum(r["visits"] for p in points for r in p["trace_root"]["actions"]),
              "duplicate_points": len(dup_ids), "split_points": direct, "pairs": pairs, "groups": dup,
              "mismatch": mismatch, "focus": [*focus, historical_boss()]}
    if len(report["focus"]) != 3 or any(f["rule"] != "proven_win" for f in report["focus"]):
        raise ValueError("指定局面的获胜证明未复现")
    cr.dump(out / "original_audit.json", report)
    return report


def source_notes() -> list[str]:
    return ["源码路径以下均从 `third_party/spire-mentor/sts2-rs/crates/` 算起。", "",
            "- `sts2-mcts/src/lib.rs:7760–7774,7796–7818`：出牌去重键是牌 ID、升级、费用及修饰、局部免费、侵蚀种类、敌方／友方目标；不含手牌下标、牌实例号，也不逐字段比较完整牌面。",
            "- `sts2-mcts/src/lib.rs:1430–1535,2660–2683,4791–4858`：根和内部决策节点都按同一键生成边；选中边时解析成当前手牌中第一张匹配牌的下标。",
            "- `sts2-mcts/src/lib.rs:3891–3921`：仅输出真实存在的根子边；Python 诊断补列的其他合法下标可以是无分、0 次访问。",
            "- `scripts/combat_candidate_resolution.py:126–159`：面板补列的牌面比较漏排除了 `stable_idx`；其值是牌实例编号（`sts2-wire/src/emit/combat.rs:87–98`），因此引擎合并的许多复制品仍在报告里单列。", "",
            "`wt/mcts-prune:sim/patches/0005-sibling-dominance.patch:92–111,390–440`：0005 在已有动作去重之后处理同父出牌，要求结算后其余状态一致且至少一个受比较量严格改善；同值不会删，也不归并访问。"]


def root_sections(a: JsonObject) -> list[str]:
    gs, n = a["groups"], a["points"]
    split = [g for g in gs if g["visited"] > 1]
    repeat = [q for g in gs for q in g["repeat_gaps"]]
    out = [HEADER, "",
           "**引擎已经合并了示例中的三张打击。** 原表的 1.159 是防御的分数；三张同目标打击只有手牌第 1 格有分（1.138，291 次），第 2／4 格均无分、0 次访问。",
           "",
           "| 指标 | 数量 |", "|---|---:|",
           f"| 有同牌同目标副本的决策点（全部／普通出牌） | {frac(a['duplicate_points'], n)}／{frac(a['duplicate_points'], a['plays'])} |",
           f"| 其中有两个以上副本各自获访问的点 | {frac(a['split_points'], n)} |",
           f"| 同牌同目标组／合法实例数 | {len(gs)}／{sum(g['eligible'] for g in gs)} |",
           f"| 同牌组的所有根访问（计入代表边） | {frac(sum(g['visits'] for g in gs), a['total_visits'])} |",
           f"| 多出来的根访问（每组只保留访问最多的边） | {frac(sum(g['extra_visits'] for g in split), a['total_visits'])} |",
           f"| 两副本均有分的候选对：分差／胜局等价血 | {len(a['pairs'])} 对：{dist(a['pairs'], 5)}／{dist(q/SCORE_HP for q in a['pairs'])} |",
           "", "按引擎序列化牌面去掉实例编号后比较，并要求合法动作目标相同；仅统计普通出牌副本。零访问不参与分差，没有成对分数时留空。", "",
           (f"作为纯搜索随机性的另一个测量：用已有 20 次换种子搜索，将同一代表边按相邻种子两两配成 {len(repeat)} 对；"
            f"绝对 Q 差 {dist(repeat, 5)}，胜局等价血 {dist(q/SCORE_HP for q in repeat)}。"
            "分布依次为最小／P10／P25／中位／P75／P90／最大；同一点内的多对共享局面。胜局等价血只换算分数单位，混有胜败或截断时不能把它当成掉血。"), "", *source_notes(), "",
           "## 9. 续查二：根分、访问数与实选", "",
           "**实选能优先采用树内已证实获胜的走法。** 两个亡灵契约师例和首领战第 28 步，用原搜索种子与步序复查，引擎均给出 `proven_win`；无药重放的实选、根 Q 和访问数与原记录一致。", "",
           "- `sts2-mcts/src/lib.rs:3101–3165,3754–3768,3791–3803`：先检查已证实败局的保命改选，再选有获胜证明且访问最多的根边；只有之后才比较分数。",
           "- `sts2-mcts/src/lib.rs:6111–6142`：决策节点沿获胜子边传播证明；随机节点只有启用对应开关且已封闭、全部后继均已证实获胜时才传播胜利。",
           "- `sts2-mcts/src/lib.rs:7376–7463`：普通路径可先校正 Q，再取距最高校正分不超过 0.02 的近分组，在组内按访问选，最后执行已启用的近分规则。",
           "- `sts2-mcts/src/lib.rs:1259–1270,3814–3839`：默认开近分规则，若最终动作非法则回退到合法高分边。",
           "- `sts2-runai/src/policy/mod.rs:2220–2254,2287–2317,2589–2643`：老师采用树返回的确定动作并翻译成运行器动作；可选回合计划过滤在搜索前，药水扰动和树复用由开关控制，本次均未启用。",
           "- `sts2-py/src/mcts_combat_agent.rs:94–117,172–193`：记录原始根子边并执行已选动作；本路径不按访问权重、温度采样，也不把代表边的访问再分给其他手牌实例。", "",
           "对照只改这一步，复用原配对续打；实选并列第一算一致。改选时分数优先用访问破同分；访问优先用分数破同票；再并列取候选表第一项。正差表示改选更费血。分布依次为最小／P10／P25／中位／P75／P90／最大。", "",
           "| 比较范围 | 强制改为 | 不一致点 | 改选−实选：均值／分布（血） | 实选／改选阵亡（各 32 次／点） | 配对新增／避免阵亡 |",
           "|---|---|---:|---|---:|---:|"]
    for name, pred in (("全 150 点", lambda _: True), ("选择画面", lambda x: x["kind"] == "choice"),
                       ("普通出牌", lambda x: x["kind"] == "play")):
        den = n if name.startswith("全") else a["plays"] if name == "普通出牌" else n-a["plays"]
        for criterion, label in (("q", "最高原始 Q"), ("visits", "最多访问")):
            rs = [r for r in a["mismatch"] if r["criterion"] == criterion and pred(r)]
            k = len(rs)
            ds = [r["delta"] for r in rs]
            out.append(f"| {name} | {label} | {frac(k, den)} | {mean(ds) if ds else 0:+.2f}；{dist(ds)} | "
                       f"{sum(r['deaths_or'] for r in rs)}／{sum(r['deaths_alt'] for r in rs)}（各 {32*k}） | "
                       f"{sum(r['deaths_new'] for r in rs)}／{sum(r['deaths_avoided'] for r in rs)} |")
    rules = {"proven_win": "证实获胜", "lost_position": "证实败局后的保命改选", "band_visits": "近分组内访问最多",
             "block_guard": "近分组格挡规则", "free_play": "近分组免费牌规则", "junk_dispose": "近分组选牌规则",
             "argmax": "校正后分数最高", "illegal_fallback": "合法动作回退",
             "spend": "近分组剩余能量规则", "order_block": "近分组出牌顺序规则"}
    out.extend(["", "| 不一致口径 | 原实选的引擎理由（同种子重搜复现） |", "|---|---|"])
    for crit, label in (("q", "最高原始 Q"), ("visits", "最多访问")):
        rr = [x for x in a["mismatch"] if x["criterion"] == crit]
        reasons = "、".join(f"{rules.get(k, k)} {v}/{len(rr)}" for k, v in Counter(x["rule"] for x in rr).most_common())
        out.append(f"| {label} | {reasons} |")
    out.extend(["", "| 仅改选点 | 实选净损血：各点均值分布 | 改选净损血：各点均值分布 | 改选逐点改善／持平／变差 |",
                "|---|---|---|---:|"])
    for criterion, label in (("q", "最高原始 Q"), ("visits", "最多访问")):
        rs = [r for r in a["mismatch"] if r["criterion"] == criterion]
        out.append(f"| {label} | {dist(mean(r['orig']) for r in rs)} | {dist(mean(r['alt']) for r in rs)} | "
                   f"{sum(r['delta']<0 for r in rs)}／{sum(r['delta']==0 for r in rs)}／{sum(r['delta']>0 for r in rs)} |")
    for z in a["focus"]:
        out.extend(["", f"`{z['id']}`（引擎理由：证实获胜）：", "", "| 候选 | 原始 Q | 访问 |", "|---|---:|---:|"])
        for x in z["actions"]:
            label = f"**{x['label']}**" if x["chosen"] else x["label"]
            q = "—" if x["q"] is None else f"{x['q']:.5f}"
            out.append(f"| {label} | {q} | {x['visits']} |")
    return out + [""]


def uniform(t: JsonObject) -> JsonObject:
    k = len(t["means"])
    best = min(t["means"])
    return {"hit": t["means"].count(best)/k, "regret": mean(t["means"])-best,
            "death": mean(c["deaths"]/c["n"] for c in t["stats"])}


def supp_summary(out: Path) -> list[str]:
    panel = read_panel(out)
    ready: dict[str, list[JsonObject]] = defaultdict(list)
    logged = []
    for p in panel:
        tfile = out / "truth" / f"{p['id']}.json"
        if not tfile.exists():
            continue
        d = cr.load(tfile)
        if d["budget"] != 1000 or d["repetitions"] != 32 or len(d["data"]) != len(p["candidates"]):
            raise ValueError(f"续打口径不符：{p['id']}")
        t = truth_stats(d["data"], p["view"]["player"]["hp"])
        z = {"point": p, "true": t, "root": root_metrics(t, p["trace_root"]), "uniform": uniform(t)}
        if p["group"] == "cast":
            hand_slot = len(p["view"]["hand"]) - 1
            cast = [i for i, c in enumerate(p["candidates"]) if any(
                a["action"] == "play" and a["card_index"] == hand_slot for a in [c["action"], *c["aliases"]])]
            other = [i for i in range(len(t["a"])) if i not in cast]
            if not cast or not other:
                raise ValueError(f"出牌候选缺组：{p['id']}")
            ci, oi = (min(g, key=t["means"].__getitem__) for g in (cast, other))
            gap, lower, upper = bounds(t["a"][ci], t["a"][oi], len(t["a"])*(len(t["a"])-1)//2)
            z["cast"] = {"teacher_cast": z["root"]["picked"] in cast, "uniform_cast": len(cast)/len(t["a"]),
                         "gain": -gap, "confirmed_cast": upper < -2, "confirmed_other": lower > 2}
        ready[p["group"]].append(z)
        logged.append(z)
    cr.dump(out / "supp_summary.json", logged)
    takeaways = []
    for g, name in GROUPS.items():
        zz = ready[g]
        if not zz:
            continue
        sg = [z for z in zz if z["true"]["significant"]]
        clause = ""
        if sg:
            clause = (f"显著点实选命中 {frac(sum(z['root']['best'] for z in sg), len(sg))}，"
                      f"均匀抽的期望命中 {mean(z['uniform']['hit'] for z in sg):.1%}（{len(sg)} 点）。")
        takeaways.append(f"- **{name}**：{frac(len(sg), len(zz))} 的点确认最好和最差相差超过 2 血；{clause}")
    lines = ["## 10. 续查三：生成牌和熵的区分度", "", *takeaways, "",
             ("补测使用无药 A10 原入场派生局面：在第一手末位用模拟器原生的未升级牌替换一张原牌，不增牌数。"
             "保持其余战斗状态；来自五角色第一幕普通战，优先短战。发现类用发现、飞溅、富足、类星体开原生选择屏；"
             "工具箱另以原入场角色、牌组（含升级）、遗物种类、血量和遭遇重新建战斗，加入该遗物，由首回合原生触发。"
             "熵先固定施放一次，然后由同配置老师出招到首个自然触发的变牌目标屏。普通出牌在植入牌可打时截取，老师可自由选任一动作（含结束回合）。"
             "新增面板是受控样本，适用于比较同屏候选；不估计这些选择在整局的出现率，也不混入旧面板。"), "",
             ("每候选 32 个同种子可能世界、主配置续打到终局；显著口径沿用上文。均匀对照在每个点对候选表等概率分配，直接用同一批续打估计；"
              "普通出牌中无独立根分的合法手牌格也纳入均匀抽样。"), "",
             "| 类别 | 续打齐备／面板 | 最好到最差（血） | 实选多丢（血） | 显著 >2 血 | 所有候选阵亡／续打 | 零净损血／续打 |",
             "|---|---|---|---|---:|---:|---:|"]
    for g, name in GROUPS.items():
        zz = ready[g]
        cs = [c for z in zz for c in z["true"]["stats"]]
        total = sum(c["n"] for c in cs)
        lines.append(f"| {name} | {len(zz)}/{sum(p['group']==g for p in panel)} | {dist(z['true']['gap'] for z in zz)} | "
                     f"{dist(z['root']['regret'] for z in zz)} | {frac(sum(z['true']['significant'] for z in zz), len(zz))} | "
                     f"{sum(c['deaths'] for c in cs)}/{total} | {sum(c['zero'] for c in cs)}/{total} |")
    lines.extend(["", "| 类别 | 样本 | 实选命中／均匀期望命中 | 平均多丢：实选／均匀（血） | 均匀各点期望多丢分布（血） | 实选阵亡／均匀期望（各 32 次／点） |",
                  "|---|---|---:|---:|---|---:|"])
    for g, name in GROUPS.items():
        for sig in (False, True):
            zz = [z for z in ready[g] if not sig or z["true"]["significant"]]
            k = len(zz)
            if not k:
                lines.append(f"| {name} | {'显著' if sig else '全部'} 0 点 | — | — | — | — |")
                continue
            hits = frac(sum(z["root"]["best"] for z in zz), k)
            rd, td = sum(32*z["uniform"]["death"] for z in zz), sum(z["true"]["stats"][z["root"]["picked"]]["deaths"] for z in zz)
            lines.append(f"| {name} | {'显著' if sig else '全部'} {k} 点 | {hits}／{mean(z['uniform']['hit'] for z in zz):.1%} | "
                         f"{mean(z['root']['regret'] for z in zz):.2f}／{mean(z['uniform']['regret'] for z in zz):.2f} | "
                         f"{dist(z['uniform']['regret'] for z in zz)} | {td}／{rd:.1f}（各 {32*k}） |")
    cast = [z["cast"] for z in ready["cast"]]
    if cast:
        non_entropy = [z for z in ready["cast"] if z["point"]["probe"] != "ENTROPY"]
        lines.extend(["", (f"普通出牌中另列非熵子组：{len(non_entropy)} 个续打齐备点；"
                           f"实际立即施放 {frac(sum(z['cast']['teacher_cast'] for z in non_entropy), len(non_entropy))}。")])
        lines.extend(["", (f"普通出牌里，实选直接打生成牌 {frac(sum(c['teacher_cast'] for c in cast), len(cast))}，"
                      f"均匀候选的期望施放率 {mean(c['uniform_cast'] for c in cast):.1%}（{len(cast)} 点）。"
                      f"分开取‘现在打它’和‘先做别的’各自最佳的动作，前者省血的分布为 {dist(c['gain'] for c in cast)}；"
                      f"证实省 >2 血 {frac(sum(c['confirmed_cast'] for c in cast), len(cast))}，证实亏 >2 血 {frac(sum(c['confirmed_other'] for c in cast), len(cast))}。")])
    role_text = cr.public_view()
    lines.extend(["", "| 生成牌选择画面来源 | 已测点／面板 | 最大候选差距（血） | 显著 >2 血 | 实选命中（全部已测点） | 所有候选阵亡／续打 |",
                  "|---|---:|---|---:|---:|---:|"])
    for probe in sorted({p["probe"] for p in panel if p["group"] == "generated"}):
        rr = [z for z in ready["generated"] if z["point"]["probe"] == probe]
        nn = sum(p["probe"] == probe and p["group"] == "generated" for p in panel)
        count = len(rr)
        cs = [c for z in rr for c in z["true"]["stats"]]
        source = role_text.name("relics" if probe == "TOOLBOX" else "cards", probe)
        lines.append(f"| {source} | {count}/{nn} | {dist(z['true']['gap'] for z in rr)} | "
                     f"{frac(sum(z['true']['significant'] for z in rr), count)} | {frac(sum(z['root']['best'] for z in rr), count)} | "
                     f"{sum(c['deaths'] for c in cs)}/{sum(c['n'] for c in cs)} |")
    for g, name in GROUPS.items():
        by = Counter(p["probe"] for p in panel if p["group"] == g)
        detail = "、".join(f"{role_text.name('relics' if k == 'TOOLBOX' else 'cards', k)} {v} 点" for k, v in sorted(by.items()))
        lines.extend(["", f"### {name}：复核局面", "", f"面板构成：{detail}。表内加粗是老师实选。", ""])
        seq = sorted(ready[g], key=lambda z: (not z["true"]["significant"], -z["true"]["gap"], z["point"]["id"]))
        subset = []
        for probe in dict.fromkeys(z["point"]["probe"] for z in seq):
            subset.append(next(z for z in seq if z["point"]["probe"] == probe))
        subset.extend(z for z in seq if z not in subset)
        for z in subset[:5]:
            probe = z["point"]["probe"]
            name_local = role_text.name("relics" if probe == "TOOLBOX" else "cards", probe)
            text = examples([z])[4:]
            lines.extend([*text[:2], f"- 生成来源：{name_local}。", *text[2:]])
    return lines + ["", ("数据：`data/combat_prior/candidate_resolution/followup/`（不入 Git）。"
                    "采集脚本 `scripts/combat_candidate_followup.py`；先 `collect --per-role 14`，用 `toolbox` 和 `extra-cast` 补遗物和非熵出牌点，"
                    "再 `truth`、`validate`，汇总运行 `scripts.combat_candidate_followup_report` 模块。"), ""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--refresh-audit", action="store_true")
    ap.add_argument("--require-complete", action="store_true")
    args = ap.parse_args()
    cache = args.out / "original_audit.json"
    audit = old_audit(args.out) if args.refresh_audit or not cache.exists() else cr.load(cache)
    lines = root_sections(audit)
    if not args.audit_only:
        if args.require_complete:
            missing = [p["id"] for p in read_panel(args.out) if not (args.out / "truth" / f"{p['id']}.json").is_file()]
            if missing:
                raise ValueError(f"补采续打未齐：{len(missing)} 点")
        lines.extend(supp_summary(args.out))
        base = args.report.read_text().split(HEADER, 1)[0].rstrip()
        args.report.write_text(base + "\n\n" + "\n".join(lines))
    else:
        (args.out / "root_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
