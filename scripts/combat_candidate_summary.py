"""将候选区分度的原始配对结果生成统计表和复核局面。"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from functools import cache
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np

from scripts.combat_candidate_resolution import BUDGETS, OUT, dump, load
from scripts.combat_decision_trace import ROOMS, JsonObject, card_name, enemy_name

SCORE_HP = 1 / 280
REPORT = Path("log/战斗MCTS候选区分度诊断.md")
KINDS = {
    "add_from_discard_to_hand": "从弃牌堆取牌", "add_generated_free_to_hand": "发现类（随机给牌）",
    "discard_from_hand": "弃掉手牌", "exhaust_from_hand": "消耗手牌", "put_back": "放回抽牌堆",
    "transform_in_hand_to_minion_sacrifice": "仆从捐躯：选择手牌", "entropy_transform": "熵：变化手牌",
    "add_from_draw_to_hand": "从抽牌堆取牌", "upgrade_in_hand": "升级手牌",
}
STAGES = {"truth": 32, "truth_default": 32, "rollout": 2000, "noise": 20, "budget": 1,
          "root_default": 1, "structure": 1}


def sem(xs: list[float]) -> float:
    return stdev(xs) / math.sqrt(len(xs)) if len(xs) >= 2 else 0.0


def student_right(t: float, df: int) -> float:
    # x=√df·cot(u)，积分化为 sin(u)^(df−1) 的比值；递推到 0 或 1 次幂。
    def integ(a: float, p: int) -> float:
        sn, cs = math.sin(a), math.cos(a)
        value = a if p % 2 == 0 else 1 - cs
        for j in range(p % 2 + 2, p + 1, 2):
            value = ((j - 1)*value - cs*sn**(j-1)) / j
        return value

    return integ(math.atan2(math.sqrt(df), t), df-1) / (2*integ(math.pi/2, df-1))


@cache
def critical(n: int, pairs: int) -> float:
    lo, hi = 0.0, 64.0
    for _ in range(45):
        mid = (lo + hi) / 2
        if student_right(mid, n-1) > 0.025 / pairs:
            lo = mid
        else:
            hi = mid
    return hi


def bounds(a: Sequence[float], b: Sequence[float], pairs: int) -> tuple[float, float, float]:
    x = [y - z for y, z in zip(a, b, strict=True)]
    est = mean(x)
    radius = critical(len(x), pairs) * sem(x)
    return est, est-radius, est+radius


def spread(xs: Sequence[float]) -> float:
    return max(xs) - min(xs)


def dist(xs: Iterable[float | None], digits: int = 2) -> str:
    vals = [x for x in xs if x is not None]
    if not vals:
        return "—"
    q = np.quantile(vals, [0, .1, .25, .5, .75, .9, 1])
    return "／".join(f"{v:.{digits}f}" for v in q)


def fmt(x: float | None, digits: int = 2) -> str:
    return f"{x:.{digits}f}" if x is not None else "—"


def frac(n: int, d: int) -> str:
    return f"{n}/{d}（{n/d:.1%}）" if d else "—（0 个可比点）"


def corr(a: Sequence[float], b: Sequence[float]) -> float | None:
    if len(a) < 2 or spread(a) < 1e-12 or spread(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def rank(xs: Sequence[float]) -> list[float]:
    order = sorted(xs)
    return [(order.index(x) + len(xs) - order[::-1].index(x) - 1) / 2 for x in xs]


def accept(root: Path, stage: str, point: JsonObject) -> JsonObject | None:
    path = root / stage / f"{point['id']}.json"
    if not path.is_file():
        return None
    d = load(path)
    if d["id"] != point["id"] or d["stage"] != stage or d["budget"] != 1000 or d["repetitions"] < STAGES[stage]:
        raise ValueError(f"样本侧车与汇总口径不符：{path}")
    return d


def truth_stats(data: list[list[JsonObject]], hp: int) -> JsonObject:
    a = [[hp - r["hp"] for r in cand[:32]] for cand in data]
    if any(len(xs) != 32 for xs in a):
        raise ValueError("配对续打样本不足")
    k = len(a)
    pairs = math.comb(k, 2)
    m = [mean(c) for c in a]
    best = min(range(k), key=m.__getitem__)
    worst = max((i for i in range(k) if i != best), key=m.__getitem__)
    ci = [bounds(a[i], a[j], pairs) for i, j in combinations(range(k), 2)]
    gap_low = max(0., *(max(lower, -upper) for _, lower, upper in ci))
    return {"best": best, "worst": worst, "means": m, "a": a, "gap": spread(m), "gap_low": gap_low,
            "significant": gap_low > 2, "stats": [
                {"loss": m[i], "se": sem(xs), "range": dist(xs), "zero": xs.count(0),
                 "gross": mean(r["gross"] for r in data[i][:32]), "gross_range": dist(r["gross"] for r in data[i][:32]),
                 "deaths": sum(r["dead"] for r in data[i][:32]), "n": len(xs)} for i, xs in enumerate(a)]}


def pick_stats(t: JsonObject, chosen: int) -> JsonObject:
    regret, lo, hi = bounds(t["a"][chosen], t["a"][t["best"]], math.comb(len(t["a"]), 2))
    return {"picked": chosen, "regret": regret, "lo": lo, "hi": hi, "best": regret == 0, "bad": lo > 0,
            "bad2": lo > 2}


def root_metrics(t: JsonObject, root: JsonObject) -> JsonObject:
    q = [r["q"] for r in root["actions"]]
    q_valid = [v for v in q if v is not None]
    t_valid = [-x for x, y in zip(t["means"], q, strict=True) if y is not None]
    best, worst = q[t["best"]], q[t["worst"]]
    dq = best-worst if best is not None and worst is not None else None
    q_top = [i for i, v in enumerate(q) if q_valid and v == max(q_valid)]
    return {"range": spread(q_valid) if q_valid else None, "true_pair_q": dq, "q": q_valid, "x": t_valid,
            "spearman": corr(rank(t_valid), rank(q_valid)), "q_top_contains_best": any(t["means"][i] == min(t["means"])
                                                                                      for i in q_top),
            "hard_deaths": any(r["p_loss"] for r in root["actions"]), **pick_stats(t, root["chosen"])}


def noise_stats(root: JsonObject, runs: list[JsonObject]) -> JsonObject:
    runs = runs[:20]
    k = len(root["actions"])
    q_by = [[r["actions"][i]["q"] for r in runs if r["actions"][i]["q"] is not None] for i in range(k)]
    line: JsonObject = {"runs": len(runs), "picks": dict(Counter(r["chosen"] for r in runs)),
            "mode_count": Counter(r["chosen"] for r in runs).most_common(1)[0][1],
            "candidate_n": [len(xs) for xs in q_by],
            "candidate_se": [sem(xs) if len(xs) > 1 else None for xs in q_by],
            "candidate_sd": [stdev(xs) if len(xs) > 1 else None for xs in q_by]}
    ordered = sorted((i for i, r in enumerate(root["actions"]) if r["q"] is not None),
                     key=lambda i: -root["actions"][i]["q"])
    if len(ordered) >= 2:
        i, j = ordered[:2]
        d = [r["actions"][i]["q"] - r["actions"][j]["q"] for r in runs
             if r["actions"][i]["q"] is not None and r["actions"][j]["q"] is not None]
        top_diff = root["actions"][i]["q"] - root["actions"][j]["q"]
        line.update(top_diff=top_diff, top_repeat_mean=mean(d) if d else None,
                    top_repeat_se=sem(d) if len(d) > 1 else None,
                    top_repeat_sd=stdev(d) if len(d) > 1 else None,
                    top_swap=sum(v < 0 for v in d), top_n=len(d))
    return line


def rollout_stats(data: list[list[JsonObject]], hp: int, t: JsonObject | None) -> JsonObject:
    q = [[r["q"] for r in a[:2000]] for a in data]
    if any(len(a) != 2000 for a in q):
        raise ValueError("推演样本不足")
    if any(r["hp"] is None for a in data for r in a[:2000]):
        raise ValueError("独立推演未到达终局")
    loss = [[hp-r["hp"] for r in a[:2000]] for a in data]
    deaths = [[r["dead"] for r in a[:2000]] for a in data]
    m = [mean(a) for a in loss]
    q_m = [mean(a) for a in q]
    r: JsonObject = {"means": m, "sd_q": [stdev(a) for a in q], "sd_loss": [stdev(a) for a in loss],
         "candidate_n": len(q), "n": sum(map(len, q)), "deaths": sum(sum(a) for a in deaths),
         "zero": sum(a.count(0) for a in loss), "cut": sum(not r["q_terminal"] for a in data for r in a[:2000]),
         "span_hp": spread(m), "span_q": spread(q_m)}
    if t:
        i, j = t["best"], t["worst"]
        r.update(pair_hp=bounds(loss[j], loss[i], 1), pair_q=bounds(q[i], q[j], 1),
                 spearman=corr(rank([-x for x in t["means"]]), rank(q_m)),
                 rollout_best_is_true=(m[i] == min(m)))
        for key, vectors, n in (("loss", loss, 2000), ("q", q, 2000)):
            keep = [k for k in range(n) if not deaths[i][k] and not deaths[j][k]]
            if keep:
                r[f"both_win_{key}"] = mean(vectors[j][k] - vectors[i][k] for k in keep) * (1 if key == "loss" else -1)
                r["both_win_n"] = len(keep)
    return r


def profile(root: Path, p: JsonObject) -> JsonObject:
    recs = {name: accept(root, name, p) for name in STAGES}
    z: dict[str, Any] = {"point": p, "have": [name for name, d in recs.items() if d]}
    hp = p["view"]["player"]["hp"]
    if d := recs["truth"]:
        t = truth_stats(d["data"], hp)
        z.update(true=t, root=root_metrics(t, p["trace_root"]))
    else:
        t = None
    if d := recs["truth_default"]:
        td = truth_stats(d["data"], hp)
        if recs["truth"] and (recs["truth"]["world_seeds"][:32] != d["world_seeds"][:32]
                             or recs["truth"]["policy_seeds"][:32] != d["policy_seeds"][:32]):
            raise ValueError("默认配置和主配置未配对")
        z["true_default"] = td
    if d := recs["root_default"]:
        z["baseline_default"] = d["data"][0]
    if d := recs["noise"]:
        z["noise"] = noise_stats(p["trace_root"], d["data"])
        z["baseline_combo"] = d["data"][0]
    if t and "baseline_combo" in z and "baseline_default" in z:
        if z["baseline_combo"]["seed"] != z["baseline_default"]["seed"]:
            raise ValueError("默认配置与主配置根种子未配对")
        z["combo_matched"] = root_metrics(t, z["baseline_combo"])
        z["default_matched"] = root_metrics(t, z["baseline_default"])
        if "true_default" in z:
            z["default_own"] = root_metrics(z["true_default"], z["baseline_default"])
    if d := recs["rollout"]:
        if recs["truth"] and (recs["truth"]["world_seeds"][:32] != d["world_seeds"][:32]
                             or recs["truth"]["policy_seeds"][:32] != d["policy_seeds"][:32]):
            raise ValueError("续打和推演未配对")
        z["rollout"] = rollout_stats(d["data"], hp, t)
    if d := recs["budget"]:
        z["budgets"] = {b: [x for x in d["data"] if x["budget"] == b] for b in BUDGETS}
        by_seed = [{x["seed"] for x in rr} for rr in z["budgets"].values()]
        if not by_seed[0] or any(by_seed[0] != seeds for seeds in by_seed):
            raise ValueError("预算面板必须配对")
        if "baseline_combo" in z:
            first = z["budgets"][1000][0]
            base = z["baseline_combo"]
            if (first["seed"], first["chosen"], first["actions"]) != (base["seed"], base["chosen"], base["actions"]):
                raise ValueError("重复搜索与预算试验的 1k 首次搜索不一致")
    if d := recs["structure"]:
        z["structure"] = d["data"]
    return z


def groups(zs: list[JsonObject]) -> list[tuple[str, list[JsonObject]]]:
    return [("合计", zs), ("选择画面", [z for z in zs if z["point"]["kind"] == "choice"]),
            ("普通出牌", [z for z in zs if z["point"]["kind"] == "play"]),
            ("首领／精英", [z for z in zs if z["point"]["room"] != "monster"])]


def summary(zs: list[JsonObject]) -> list[str]:
    n = len(zs)
    n_true = sum("true" in z for z in zs)
    n_sig = sum(z.get("true", {}).get("significant", False) for z in zs)
    out = ["# 战斗 MCTS 候选区分度诊断", "", "## 结论", "",
           (f"面板有 **{n} 个无药 A10 真实决策点**；**{n_true}/{n}** 已覆盖每候选 32 次诚实续打。"
            "差距以从决策点到终局的净生命损失衡量。"), ""]
    if n_true < n:
        incomplete = [z["point"]["id"] for z in zs if "true" not in z]
        detail = "未纳入主配置真实值统计：" + "、".join(f"`{i}`" for i in incomplete) + "。" if len(incomplete) <= 5 else ""
        out.extend(["真实值、命中率及预算对照只统计续打齐备的点。" + detail, ""])
    for name, g in groups(zs)[1:]:
        t = [z for z in g if "true" in z]
        sig = [z for z in t if z["true"]["significant"]]
        regret = [z["root"]["regret"] for z in sig]
        accuracy = frac(sum(z["root"]["best"] for z in sig), len(sig))
        chance = [z["true"]["means"].count(min(z["true"]["means"]))/len(z["true"]["means"]) for z in sig]
        random_compare = f"（同 {len(sig)} 点均匀抽的期望命中 {mean(chance):.1%}）" if sig else ""
        death_den = sum(sum(c["n"] for c in z["true"]["stats"]) for z in t)
        deaths = sum(sum(c["deaths"] for c in z["true"]["stats"]) for z in t)
        out.append(f"- **{name}**：{frac(len(sig), len(t))} 的点能确认候选差距超过 2 血；"
                   f"这些点老师选中测得最优 {accuracy}{random_compare}，平均多丢 {fmt(mean(regret) if regret else None)} 血。"
                   f"该组续打阵亡 {deaths}/{death_den}。")
    zs_sig = [z for z in zs if z.get("true", {}).get("significant") and "rollout" in z]
    near = sum(max(abs(z["rollout"]["pair_hp"][1]), abs(z["rollout"]["pair_hp"][2])) <= 2 for z in zs_sig)
    ch = [z["noise"] for z in zs if z["point"]["kind"] == "choice" and "noise" in z]
    if ch:
        stable = sum(r["mode_count"] == 20 for r in ch)
        pair = [r for r in ch if r.get("top_repeat_sd") is not None]
        noise = sum(r["top_repeat_sd"] > r["top_diff"] for r in pair)
        out.append(f"- **选择画面有独立树边，但实选容易随种子改变**：{frac(stable, len(ch))} 的画面 20 次都选同一项；"
                   f"{frac(noise, len(pair))} 的画面，根分前两项换种子后的分差标准差大于原分差。")
    if n_sig:
        out.append(f"- **推演对真实差距的检验**：在已能确认差距且有推演数据的点上，"
                   f"真实最佳、最差之差被推演压到 ±2 血以内的有 {frac(near, len(zs_sig))}（净损血差的配对 95% 区间整体在内）。"
                   "最终排名还受胜负计分、抽样噪声与后续策略影响，见下表。")
    return [*out, ""]


def coverage(zs: list[JsonObject]) -> list[str]:
    kinds = Counter(z["point"]["pending"]["kind"] for z in zs if z["point"]["pending"])
    kind_details = "、".join(f"{KINDS.get(k, '其他选择')} {n} 个" for k, n in kinds.most_common())
    entropy = "" if "entropy_transform" in kinds else "未观察到自然触发的熵变牌点。"
    return ["## 1. 样本与口径", "",
            ("公开选择屏和普通出牌互斥；首领／精英是交叉子组。普通出牌点要求采集老师实际打牌、独立候选至少 3 个；"
            "结束回合仍是对照候选。同牌同目标只在搜索合并且牌面严格一致时合并。选牌只对运行器列出的候选做实验。"), "",
            "| 类别 | 锁定点位 | 独立入场场次 | 两个配置均有根数据 | 主／默认诚实续打完整 | 推演完整 | 20 次搜索 | 四档预算 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"] + [
                f"| {name} | {len(g)} | {len({z['point']['entry'] for z in g})} | "
                f"{sum('baseline_combo' in z and 'baseline_default' in z for z in g)} | "
                f"{sum('true' in z for z in g)}／{sum('true_default' in z for z in g)} | "
                f"{sum('rollout' in z for z in g)} | {sum('noise' in z for z in g)} | {sum('budgets' in z for z in g)} |"
                for name, g in groups(zs)] + [
            "", ("- 入场来源是 A10 老师整局的留出种子 0–19，重放前清空药栏。入场按角色×房型均衡，并增加牌组含选牌机制的入场；"
            "同场可有多个点。面板优先取较短续打点，另留一批距采集轨迹终局 6–18 步的普通出牌。比例描述这批点，不外推到所有实战决策。"),
            ("- `panel.json` 以原始入场文件及行号＋无药重打的动作前缀恢复，避免把待处理的选择序列化丢失；"
            "已核对复原后的牌堆顺序哈希、搜索状态、待选项和合法动作。采集时还逐步核对了原生重放的随机状态。"),
            ("- 每候选强制首动作；之后同配置 `CombatTeacher` 逐步续打。主配置 `c_puct=1.0, leaf_playouts=4`，默认配置不覆写旋钮，"
            "均在各种房型每步 1,000 次搜索。实战未来用 `sample_world(seed)`（与 beliefdraw 同一公开约束，保留已知置顶／置底并重抽其余顺序、重置随机流）；"
            "老师每步只拿 `BeliefDraw`，不读抽中的未来顺序。候选间、配置间共享世界和老师种子。"),
            "- 首领点是独立战斗重放：保留首领房型，不嫁接整局的幕／终幕双首领进度，不启用整局末首领专用胜值。", 
            ("- 战损＝决策时 HP 减终局 HP；阵亡记耗尽起始 HP，回复可抵战损。额外保存逐事件实际掉血（未抵回复）；阵亡独列。"
            "候选均值和标准误基于 32 个样本。显著差距指点内至少一对的配对 t 区间（95%，对该点全部候选对做 Bonferroni 校正）下界大于 2 血。"
            "‘选中最优’含样本均值并列；‘多丢’是实选减样本最优的净损血均值，估计最优也有误差。"), "",
            f"- 选择构成：{kind_details}。{entropy}", "",
            "所有分布列依次为 **最小／P10／P25／中位／P75／P90／最大**；阵亡列给次数和分母。", ""]


def true_tables(zs: list[JsonObject]) -> list[str]:
    out = ["## 2. 真实差距与老师实际出招", "",
           "| 类别 | 完整点数 | 最好到最差（血） | 最好到老师实选（血） | 均值差 >2 血 | 显著 >2 血 | 候选阵亡／总续打 | 零净损血／总续打 |",
           "|---|---:|---|---|---:|---:|---:|---:|"]
    for name, g in groups(zs):
        t = [z for z in g if "true" in z]
        cs = [c for z in t for c in z["true"]["stats"]]
        n = sum(c["n"] for c in cs)
        out.append(f"| {name} | {len(t)} | {dist(z['true']['gap'] for z in t)} | {dist(z['root']['regret'] for z in t)} | "
                   f"{frac(sum(z['true']['gap'] > 2 for z in t), len(t))} | "
                   f"{frac(sum(z['true']['significant'] for z in t), len(t))} | {sum(c['deaths'] for c in cs)}/{n} | "
                   f"{sum(c['zero'] for c in cs)}/{n} |")
    out.extend(["", "| 类别 | 各候选均 32/32 阵亡 | 各候选均 0/32 阵亡 | 战损均值完全相同 | 不抵回复的实际掉血：候选均值最大差 |",
                "|---|---:|---:|---:|---|"])
    for name, g in groups(zs):
        ts = [z["true"] for z in g if "true" in z]
        out.append(f"| {name} | {frac(sum(all(c['deaths']==32 for c in t['stats']) for t in ts), len(ts))} | "
                   f"{frac(sum(not any(c['deaths'] for c in t['stats']) for t in ts), len(ts))} | "
                   f"{frac(sum(t['gap']==0 for t in ts), len(ts))} | "
                   f"{dist(spread([c['gross'] for c in t['stats']]) for t in ts)} |")
    out.extend(["", "| 仅显著点 | 选中测得最优 | 证实实选差于最优 | 证实实选多丢 >2 血 | 平均多丢 | 多丢分布（血） |", 
                "|---|---:|---:|---:|---:|---|"])
    for name, g in groups(zs):
        pick = [z["root"] for z in g if z.get("true", {}).get("significant")]
        losses = [p["regret"] for p in pick]
        out.append(f"| {name} | {frac(sum(p['best'] for p in pick), len(pick))} | "
                   f"{frac(sum(p['bad'] for p in pick), len(pick))} | {frac(sum(p['bad2'] for p in pick), len(pick))} | "
                   f"{fmt(mean(losses) if losses else None)} | {dist(losses)} |")
    out.extend(["", "| 仅显著点 | 至少三项的点数 | 均匀随机命中率（含并列） | 均匀随机平均多丢（血） | 均匀随机各点期望多丢分布（血） |",
                "|---|---:|---:|---:|---|"])
    for name, g in groups(zs):
        ts = [z["true"] for z in g if z.get("true", {}).get("significant")]
        random_hits = [v["means"].count(min(v["means"]))/len(v["means"]) for v in ts]
        random_regrets = [mean(v["means"])-min(v["means"]) for v in ts]
        pct = f"{mean(random_hits):.1%}（{len(ts)} 个点）" if ts else "—"
        out.append(f"| {name} | {sum(len(v['means']) >= 3 for v in ts)}/{len(ts)} | {pct} | "
                   f"{fmt(mean(random_regrets) if ts else None)} | {dist(random_regrets)} |")
    out.extend(["", "### 同种子默认配置对照", "",
                ("‘同一把尺’统一用主配置续打，比较根怎么选；‘各自续打’仅使用两个配置均有 32 次续打的交集，"
                "默认列按自己的后续水平确定最优。两行共用同一显著点筛选：主配置候选差距下界 >2 血。"), "",
                "| 续打口径 | 类别 | 主／默认命中（显著点） | 主／默认显著点平均多丢 | 主配置多丢（全分布） | 默认多丢（全分布） | 默认阵亡／续打 |",
                "|---|---|---:|---:|---|---|---:|"])
    for own, desc, col in ((False, "同一把尺", "default_matched"), (True, "各自续打", "default_own")):
        for name, g in groups(zs):
            comparable = [z for z in g if col in z]
            sig = [z for z in comparable if z["true"]["significant"]]
            l = [z["combo_matched"]["regret"] for z in sig]
            r = [z[col]["regret"] for z in sig]
            cc = [c for z in comparable for c in z.get("true_default", {}).get("stats", [])] if own else []
            deaths = f"{sum(c['deaths'] for c in cc)}/{sum(c['n'] for c in cc)}" if cc else "—"
            out.append(f"| {desc} | {name} | {sum(z['combo_matched']['best'] for z in sig)}/{len(sig)}／"
                       f"{sum(z[col]['best'] for z in sig)}/{len(sig)} | {fmt(mean(l) if l else None)}／{fmt(mean(r) if r else None)} | "
                       f"{dist(z['combo_matched']['regret'] for z in comparable)} | {dist(z[col]['regret'] for z in comparable)} | {deaths} |")
    return out + [""]


def root_tables(zs: list[JsonObject]) -> list[str]:
    out = ["## 3. 搜索器看见的差距与分数尺度", "",
           ("无药、都赢、胜值未触顶、其他因素相同的一条推演轨迹：**1 血 = 0.003571 分，0.001 分 = 0.28 血**。"
           "混有阵亡时，胜负跨分段；回合、长期收益等也参与估值。表里的‘等价血’只按胜局内刻度换算，不能直接当实战掉血。"), "",
           "| 类别 | 根 Q 全跨度（等价血） | 真实最好−最差两项的根 Q 差（等价血，可为负） | 点内等级相关（有效点数与分布） | 点内去均值后 Pearson | 去均值斜率（分／血） |",
           "|---|---|---|---|---:|---:|"]
    for name, g in groups(zs):
        rs = [z["root"] for z in g if "root" in z]
        x = [r['range']/SCORE_HP for r in rs if r['range'] is not None]
        y = [r['true_pair_q']/SCORE_HP for r in rs if r['true_pair_q'] is not None]
        rho = [r['spearman'] for r in rs if r['spearman'] is not None]
        c_q, c_x = [], []
        for r in rs:
            if len(r['q']) >= 2:
                c_q.extend(v-mean(r['q']) for v in r['q'])
                c_x.extend(v-mean(r['x']) for v in r['x'])
        denom = sum(v*v for v in c_x)
        slope = sum(a*b for a, b in zip(c_x, c_q, strict=True)) / denom if denom else None
        out.append(f"| {name} | {len(x)}：{dist(x)} | {len(y)}：{dist(y)} | {len(rho)}：{dist(rho)} | "
                   f"{fmt(corr(c_q, c_x), 3)} | {fmt(slope, 5)} |")
    out.extend(["", ("去均值关联把同一点的候选与该点平均比较，避免用不同战斗的生还难度制造相关。没获访问的候选不填 0 分；"
                "候选真实战损或 Q 完全相同的点不计算等级相关。根分取采集老师实选同一次树。"
                "败档计数只看每次叶推演的第一条，不等于该点所有叶样本都生还。"), "",
                "| 类别 | 已测点中根无败档计数 | 无败档计数点的 Q 全跨度（等价血） | 显著点根最高 Q 含真实最优 | 显著点原实选未中、但最高 Q 含最优 |",
                "|---|---:|---|---:|---:|"])
    for name, g in groups(zs):
        measured = [z["root"] for z in g if "root" in z]
        no_deaths = [r for r in measured if not r["hard_deaths"]]
        sig = [z["root"] for z in g if z.get("true", {}).get("significant")]
        miss = [r for r in sig if not r["best"]]
        out.append(f"| {name} | {frac(len(no_deaths), len(measured))} | "
                   f"{dist(r['range']/SCORE_HP for r in no_deaths if r['range'] is not None)} | "
                   f"{frac(sum(r['q_top_contains_best'] for r in sig), len(sig))} | "
                   f"{frac(sum(r['q_top_contains_best'] for r in miss), len(miss))} |")
    return out + [""]


def diagnostic(zs: list[JsonObject]) -> list[str]:
    out = ["## 4. 信号定位", "", "### 噪声：同一局面，独立换 20 个搜索种子", "",
           ("用原采集树前两名锁定一对候选。单次搜索噪声取 20 次配对分差的标准差；20 次均值的标准误另外列出。"
           "主流动作票数按每点最常被选的动作计；动作相同按同牌归并后的编号算。"), "",
           "| 类别 | 整整 20 次选同一动作 | 主流动作票数／20 | 根前二原分差（Q） | 配对分差标准差（Q） | 配对分差均值标准误（Q） | 逐候选均分标准误（Q） | 标准差大于根原分差 |",
           "|---|---:|---|---|---|---|---|---:|"]
    for name, g in groups(zs):
        rows = [z["noise"] for z in g if "noise" in z]
        pair = [r for r in rows if r.get("top_repeat_sd") is not None]
        out.append(f"| {name} | {frac(sum(r['mode_count']==20 for r in rows), len(rows))} | "
                   f"{dist((r['mode_count'] for r in rows), 0)} | {dist((r.get('top_diff') for r in rows), 5)} | "
                   f"{dist((r['top_repeat_sd'] for r in pair), 5)} | {dist((r['top_repeat_se'] for r in pair), 5)} | "
                   f"{dist((se for r in rows for se in r['candidate_se']), 5)} | "
                   f"{frac(sum(r['top_repeat_sd']>r['top_diff'] for r in pair), len(pair))} |")
    out.extend(["", "### 推演偏差与分数尺度：固定首选后只跑原生推演策略", "",
                ("每候选 2,000 次，世界和种子在候选间配对。Q 取生产深度下的估值；若截断，另以同种子加深求终局，仅用来计算净损血与阵亡。"
                "‘压平’指真实最好／最差这对的推演净损血差的配对 95% 区间整体在 ±2 血；反向指推演净损血点估计变号。"
                "最后两列只比较候选差距显著且有两类数据的点。"), "",
                "| 类别 | 有推演点／推演条数 | 阵亡 | 零净损血 | 深度截断 | 单条推演 Q 标准差（候选分布） | 1 血／单条推演 Q 标准差（非零，%） |",
                "|---|---:|---:|---:|---:|---|---|"])
    for name, g in groups(zs):
        rr = [z["rollout"] for z in g if "rollout" in z]
        sd = [v for r in rr for v in r["sd_q"]]
        out.append(f"| {name} | {len(rr)}／{sum(r['n'] for r in rr)} | {sum(r['deaths'] for r in rr)} | "
                   f"{sum(r['zero'] for r in rr)} | {sum(r['cut'] for r in rr)} | {dist(sd, 4)} | "
                   f"{dist(100*SCORE_HP/v for v in sd if v>1e-10)} |")
    out.extend(["", "| 显著点类别 | 实战最好−最差（血） | 同对的推演净损血差（血） | 同对的推演 Q 差（胜局等价血） | 压平 | 反向 |",
                "|---|---|---|---|---:|---:|"])
    for name, g in groups(zs):
        matched = [z for z in g if z.get("true", {}).get("significant") and "rollout" in z]
        rr = [z["rollout"] for z in matched]
        flat = sum(max(abs(r["pair_hp"][1]), abs(r["pair_hp"][2])) <= 2 for r in rr)
        reverse = sum(r["pair_hp"][0] < 0 for r in rr)
        out.append(f"| {name} | {dist(z['true']['gap'] for z in matched)} | {dist(r['pair_hp'][0] for r in rr)} | "
                   f"{dist(r['pair_q'][0]/SCORE_HP for r in rr)} | {frac(flat, len(rr))} | {frac(reverse, len(rr))} |")
    out.extend(["", "| 显著点类别 | 推演判成最优的是同一项 | 同对在推演均活下来的世界：净损血差分布 |",
                "|---|---:|---|"])
    for name, g in groups(zs):
        rr = [z["rollout"] for z in g if z.get("true", {}).get("significant") and "rollout" in z]
        rrs = [r for r in rr if "both_win_loss" in r]
        out.append(f"| {name} | {frac(sum(r['rollout_best_is_true'] for r in rr), len(rr))} | "
                   f"{len(rrs)}/{len(rr)} 点：{dist(r['both_win_loss'] for r in rrs)} |")
    out.extend(["", "### 预算：同一点、同一个种子，重新开树", "",
                "四档只用全部预算和真实值均已完成的点；每点首个预定种子逐档配对。命中、平均多丢和分布仅统计显著点。", "",
                "| 类别 | 模拟次数 | 全部可比较点 | 命中测得最优（显著点） | 平均多丢（血） | 多丢分布（血） |",
                "|---|---:|---:|---:|---:|---|"])
    for name, g in groups(zs):
        paired = [z for z in g if "true" in z and "budgets" in z]
        sg = [z for z in paired if z["true"]["significant"]]
        for b in BUDGETS:
            pp = [pick_stats(z["true"], z["budgets"][b][0]["chosen"]) for z in sg]
            rr = [r["regret"] for r in pp]
            out.append(f"| {name} | {b} | {len(paired)} | {frac(sum(r['best'] for r in pp), len(pp))} | "
                       f"{fmt(mean(rr) if rr else None)} | {dist(rr)} |")
    out.extend(["", "### 结构：树里逐项估值，树外按同一个分抽样", ""])
    ck = [z for z in zs if z["point"]["kind"] == "choice" and "structure" in z]
    visits = [z["structure"]["n_visited"] for z in ck]
    ls = [spread(z["structure"]["logits"]) for z in ck]
    allocations = [[r["visits"] for r in z["point"]["trace_root"]["actions"]] for z in ck]
    uniform = sum(spread(v) <= 1 for v in allocations)
    excess = [100*(max(v)/sum(v) - 1/len(v)) for v in allocations if sum(v)]
    out.extend([(f"{frac(sum(z['structure']['n_visited']==z['structure']['n_legal'] for z in ck), len(ck))} 的选择屏所有候选各有访问统计；"
                f"每点有访问的候选数分布 {dist(visits, 0)}。"
                f"{frac(ls.count(0), len(ls))} 的选择屏推演抽样前得分完全相同；同屏最大分差分布 {dist(ls, 6)}。"), "",
                (f"原树访问最多与最少恰只差 0–1 次的有 {frac(uniform, len(allocations))}；"
                 f"最高访问份额高于均分的百分点分布 {dist(excess)}。"), "",
                "以下路径从 `third_party/spire-mentor/sts2-rs/crates/` 算起：", "",
                "- `sts2-core/src/lib.rs:16536–16644`：有待处理选择时，合法动作改成这个屏幕的选择候选。", 
                "- `sts2-mcts/src/lib.rs:4791–4858,7792–7827`：树按未尝试动作扩展，选择边不会被普通同牌去重合并。",
                "- `sts2-mcts/src/lib.rs:3891–3930`：根结果分别输出子边的访问数和回传值。",
                "- `sts2-mcts/src/lib.rs:6492–6597`：出了树，网络逐步取样直到终局或深度上限，并把终局／截断评价回传。",
                "- `sts2-mcts/src/rollout_net.rs:1385–1388,2424–2495`：选牌候选共享同一动作行和动作特征，在网络抽样时没有选中牌面的信息。",
                "- `sts2-core/src/blindfold.rs:93–135,159–178`：重抽未公开牌序与延迟抽牌两条路径都保留玩家已知信息。",
                "- `sts2-core/src/lib.rs:14102–14103,14121,14309–14310,14838–14844`：正常胜值每点血的线性系数为 1/280，系数到胜值上限为止。",
                "- `sts2-mcts/src/lib.rs:6243–6283`：胜局与败局用不同分段，部分长期收益也影响回传。", ""])
    return out


def examples(zs: list[JsonObject]) -> list[str]:
    choices = [z for z in zs if z["point"]["kind"] == "choice" and "true" in z]
    plays = [z for z in zs if z["point"]["kind"] == "play" and "true" in z]
    n_used: Counter[str] = Counter()
    picks = []
    for pool, max_n in ((choices, 6), (plays, 4)):
        group_types: Counter[str] = Counter()
        pool = pool.copy()
        for j in range(min(len(pool), max_n)):
            def key(z: JsonObject, n: int = j, types: Counter[str] = group_types) -> tuple[int, bool, int, float, float]:
                p, t, r = z["point"], z["true"], z["root"]
                case_type = p["pending"]["kind"] if p["pending"] else p["room"]
                strength = (r["regret"], t["gap"]) if n % 2 == 0 else (t["gap"], -r["regret"])
                return n_used[p["entry"]], not t["significant"], types[case_type], -strength[0], -strength[1]

            item = min(pool, key=key)
            p = item["point"]
            n_used[p["entry"]] += 1
            group_types[p["pending"]["kind"] if p["pending"] else p["room"]] += 1
            picks.append(item)
            pool.remove(item)
    out = ["## 5. 游戏专家核对局面", "",
           ("每例列出全部独立候选，**加粗**为实选。净损血、标准误、实际掉血和阵亡来自每候选 32 次续打；"
           "根分和访问来自原决策。病例为诊断举例，不按频率抽样。"), ""]
    for z in picks:
        p, t, rw = z["point"], z["true"], z["root"]
        v = p["view"]
        hand = "、".join(f"{card_name(c)}〔{i+1}〕" for i, c in enumerate(v["hand"])) or "空"
        relics = "、".join(c["name"] for c in v["player"]["relics"]) or "无"
        foes = "；".join(f"{enemy_name(e, len(v['enemies'])>1)} {e['hp']}/{e['max_hp']} 血、{e['block']} 格挡，"
                        f"意图：{'、'.join(i['description'] for i in e['intents']) or '无'}"
                        for e in v["enemies"] if not e["out_of_combat"])
        player = v["player"]
        stars = f"、{player['stars']} 星" if "stars" in player else ""
        flag = "已证实差距 >2 血" if t["significant"] else "未证实差距 >2 血"
        out.extend([f"### {v['player']['name']} · {ROOMS[p['room']]} · 回合 {v['turn']} · `{p['id']}`", "",
                    f"- 当前 {player['hp']}/{player['max_hp']} 血、{player['block']} 格挡、{player['energy']} 能量{stars}；{foes}。",
                    f"- 手牌：{hand}。遗物：{relics}。",
                    (f"- {KINDS.get(p['pending']['kind'], '选择卡牌') if p['pending'] else '普通出牌'}；"
                    f"最好到最差 {t['gap']:.2f} 血（{flag}），实选多丢 {rw['regret']:.2f} 血。"), "",
                    "| 候选 | 净损血±标准误 | 净损血分布 | 实际掉血均值 | 阵亡 | 根分 | 访问 |",
                    "|---|---:|---|---:|---:|---:|---:|"])
        for i, (c, ts, a) in enumerate(zip(p["candidates"], t["stats"], p["trace_root"]["actions"], strict=True)):
            name = f"**{c['label']}**" if rw["picked"] == i else c["label"]
            if ts["loss"] == min(t["means"]):
                name += "（测得最优，可并列）"
            out.append(f"| {name} | {ts['loss']:.2f}±{ts['se']:.2f} | {ts['range']} | {ts['gross']:.2f} | "
                       f"{ts['deaths']}/{ts['n']} | {fmt(a['q'], 5)} | {a['visits']} |")
        out.append("")
    return out


def attribution(zs: list[JsonObject]) -> list[str]:
    ch = [z for z in zs if z["point"]["kind"] == "choice"]
    sig = [z for z in ch if z.get("true", {}).get("significant") and "rollout" in z]
    bud = [z for z in sig if "budgets" in z]
    best = [sum(pick_stats(z["true"], z["budgets"][b][0]["chosen"])["best"] for z in bud) for b in BUDGETS]
    same = [z for z in ch if "structure" in z and spread(z["structure"]["logits"]) == 0]
    amp = [z for z in sig if z["rollout"]["pair_hp"][0] > 2]
    eq = [z for z in sig if max(abs(z["rollout"]["pair_hp"][1]), abs(z["rollout"]["pair_hp"][2])) <= 2]
    flip = [z for z in sig if z["rollout"]["pair_hp"][0] < 0]
    n_worst = [z for z in sig if z["root"]["true_pair_q"] is not None]
    q_flip = sum(z["root"]["true_pair_q"] <= 0 for z in n_worst)
    out = ["## 6. 复跑与数据", "",
           ("原始逐次结果、决策恢复索引和运行日志：`data/combat_prior/candidate_resolution/`（不入 Git）。"
            "`fights/` 是采集点，`panel.json` 是锁定面板；`truth/` 与 `truth_default/` 是每候选实战续打，"
            "`rollout/`、`noise/`、`budget/`、`root_default/`、`structure/` 是定位对照；`summary.json` 是逐点统计。"), "",
           "使用已发布的 `panel.json` 可精确复查锁定样本，从 `for` 循环开始即可。", "",
           "```bash", "d=data/combat_prior/candidate_resolution",
           "uv run python -m scripts.combat_candidate_resolution collect --per-cell 3",
           "# pilot-panel.json 和 panel.json 均为已保存的点位清单。",
           ("uv run python -m scripts.combat_candidate_resolution select --count 150 --choices 50 --ordinary 60 --hard 30 "
            "--include \"$d/pilot-panel.json\""),
           "uv run python -m scripts.combat_candidate_resolution validate",
           "for stage in truth truth_default rollout noise budget root_default structure; do",
           "  uv run python -m scripts.combat_candidate_resolution measure \"$stage\"", "done",
           "uv run python -m scripts.combat_candidate_summary", "```", "",
           "## 7. 信号主要丢在哪一环", "",
           (f"**树外选择策略缺少候选信息。** {frac(len(same), sum('structure' in z for z in ch))} 的选择屏抽样分完全一致。"
            "到达树内时每项有单独统计；搜索在该选择之前进入推演时，同屏卡牌区别不会影响抽到哪一项。"), ""]
    if sig:
        relative = [100*z["rollout"]["pair_hp"][0]/z["true"]["gap"] for z in sig]
        out.extend([(f"**强制给出首选后，后续推演和根回传仍可能丢失区分。** 真实差距显著的选择屏中，"
                     f"同一对候选在推演里仍正向差超过 2 血的有 {frac(len(amp), len(sig))}，压平 {frac(len(eq), len(sig))}，"
                     f"反向 {frac(len(flip), len(sig))}；推演保留的带方向差距，占真实差距的百分比分布为 {dist(relative)}。"
                     f"原树把真实最好与最差打成同分或反序 {frac(q_flip, len(n_worst))}。"
                     "前一项衡量后续策略能否兑现首选价值，后一项还包含有限访问、胜负尺度和候选续打策略的差异。"), ""])
    if sig:
        out.extend(["| 显著选择屏（按真实分差，最多五例） | 真实同对差（血） | 推演同对差（血） | 原根同对差（Q） | 实选多丢（血） |",
                    "|---|---:|---:|---:|---:|"])
        for z in sorted(sig, key=lambda z: -z["true"]["gap"])[:5]:
            out.append(f"| `{z['point']['id']}` | {z['true']['gap']:.2f} | {z['rollout']['pair_hp'][0]:.2f} | "
                       f"{fmt(z['root']['true_pair_q'], 5)} | {z['root']['regret']:.2f} |")
        out.append("")
    if bud:
        desc = "／".join(f"{v}/{len(bud)}" for v in best)
        regret = [mean(pick_stats(z["true"], z["budgets"][b][0]["chosen"])["regret"] for z in bud) for b in BUDGETS]
        losses = "／".join(f"{x:.2f}" for x in regret)
        out.extend([(f"选择屏在 1k／4k／16k／64k 同种子预算下命中分别为 **{desc}**，平均多丢 {losses} 血。"
                     "增加访问能减小部分抽样波动，推演未表示的候选信息仍然缺失。"), ""])
    out.extend(["**改法方向（不实现）：**", "",
                ("1. 给推演网络加候选级公开输入（候选牌、来源和选牌目的），用诚实对局的后续结果迭代训练选择策略。"
                 "对照同屏动作分、独立推演排序与实际净损血，验证网络确实在利用候选差异。"),
                ("2. 让叶子估值从配对诚实对局学会预测生存与存活时的剩余生命，再比较树根相关、真实损血和阵亡；"
                 "分开学两个量可避免用一个胜负跳变分数解释每一点血。"),
                "3. 在同一面板比较改过的推演／估值和原版的预算曲线，定位改善来自方向变准还是波动变小。", ""])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--report", type=Path, default=REPORT)
    args = p.parse_args()
    zs = [profile(args.out, p) for p in load(args.out / "panel.json")]
    if len({z['point']['id'] for z in zs}) != len(zs):
        raise ValueError("点位编号重复")
    dump(args.out / "summary.json", zs)
    text = summary(zs) + coverage(zs) + true_tables(zs) + root_tables(zs) + diagnostic(zs) + examples(zs) + attribution(zs)
    args.report.write_text("\n".join(text))
    print("覆盖：", Counter(stage for z in zs for stage in z["have"]))


if __name__ == "__main__":
    main()
