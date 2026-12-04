"""Publish the completed comparison, frozen native-entry manifest and audit links."""

from __future__ import annotations

import json

from combat_common import ROOT
from combat_host import W
from combat_statistics import ROLES, ROOMS


def num(value, signed=False):
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def interval(item, scale=1):
    mean = num(item["mean"] * scale, signed=True)
    ci = item["ci95"]
    return mean + (
        f" [{num(ci[0] * scale, True)}, {num(ci[1] * scale, True)}]" if ci else " [—]"
    )


def five(values):
    return " / ".join(num(x) for x in values)


def stat_row(label, s):
    if not s["n"]:
        return f"| {label} | 0 | — | — | — | — | — | — | — | — | — | — |"
    n = s["worlds_per_side"]
    a, m = s["alpha"], s["mcts"]
    deaths = f"{100 * a['death_count'] / n:.2f}% ({a['death_count']}/{n}) / {100 * m['death_count'] / n:.2f}% ({m['death_count']}/{n})"
    return (
        "| "
        + " | ".join(
            [
                label,
                str(s["n"]),
                five(a["hp_five"]),
                five(m["hp_five"]),
                deaths,
                f"{num(a['active_potions'])} / {num(m['active_potions'])}",
                f"{num(a['rounds'])} / {num(m['rounds'])}",
                interval(s["delta"]["hp_change"]),
                interval(s["delta"]["dead"], 100),
                interval(s["delta"]["active_potions"]),
                interval(s["delta"]["rounds"]),
                str(s["clusters"]),
            ]
        )
        + " |"
    )


def stat_table(items):
    lines = [
        "| 分组 | 入场数 | Alpha 生命五数 | MCTS 生命五数 | 阵亡率 Alpha / MCTS | 主动用药 Alpha / MCTS | 回合 Alpha / MCTS | Δ生命 [95% CI] | Δ阵亡百分点 [95% CI] | Δ用药 [95% CI] | Δ回合 [95% CI] | 聚类种子数 |",
        "|---|---:|---|---|---|---|---|---|---|---|---|---:|",
    ]
    lines += [stat_row(label, s) for label, s in items]
    return "\n".join(lines)


def localizations():
    root = W / "out/game/res/localization/zhs"
    return {
        kind: json.loads((root / f"{kind}.json").read_text())
        for kind in ("encounters", "cards", "monsters", "potions", "relics")
    }


def main():
    folder = ROOT / "analysis-v1"
    summary = json.loads((folder / "summary.json").read_text())
    panel = json.loads((ROOT / "panel-summary.json").read_text())
    accepted = [
        json.loads(line)
        for line in (folder / "accepted.jsonl").read_text().splitlines()
    ]
    rejected = [
        json.loads(line)
        for line in (folder / "unavailable.jsonl").read_text().splitlines()
    ]
    selected = [
        json.loads(line)
        for line in (ROOT / "selected-entries.jsonl").read_text().splitlines()
    ]
    eligible = {r["key"]: r for r in accepted}
    unavailable = {r["key"]: r for r in rejected}
    loc = localizations()

    def name(encounter):
        return (
            loc["encounters"].get(encounter + ".title", encounter).replace("|", "\\|")
        )

    manifest = ROOT / "entries-27b-v1.jsonl"
    payloads = []
    for row in selected:
        result = eligible.get(row["key"])
        payloads.append(
            {
                **row,
                "load_protocol": "native_pre_room_v1",
                "eligible_for_primary_comparison": result is not None,
                "mcts_backend": result["backend"] if result else "unavailable",
                "exclusion": unavailable.get(row["key"], {}).get("errors"),
                "native_host": "out/combat-host/releases/v3/Sts2Headless.dll",
                "paired_world_rule": "reset the same pre-room spec with world_seeds[world] on each side",
            }
        )
    manifest_data = "".join(
        json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        for r in payloads
    )
    if manifest.exists():
        assert manifest.read_text() == manifest_data
    else:
        manifest.write_text(manifest_data)
    scope = summary["scope"]
    overall, boss3 = summary["overall"], summary["act3_boss"]
    hp = overall["delta"]["hp_change"]
    text = [
        "# AlphaDefect 与诚实 MCTS：同入场战斗对照",
        "",
        f"覆盖三个角色各 50 局 A10 轨迹抽出的 **{panel['selected_battles']} 个进房前入场**：全部首领 {panel['selected_room_counts']['boss']}、精英 {panel['selected_room_counts']['elite']}、事件战 {panel['selected_room_counts']['event']}，及每局普通战向下取整随机抽半后的 {panel['selected_room_counts']['monster']} 场。未抽的 {panel['source_battles'] - panel['selected_battles']} 场普通战不在清单；{scope['unavailable']} 个不可比入场保留原因，不进入主统计。",
        "",
        "## 结论",
        "",
        f"总体可比 **{overall['n']} 个入场，每边 {overall['worlds_per_side']} 场练习战**。AlphaDefect − MCTS 的平均生命变化差为 **{interval(hp)} HP**。",
        "",
        stat_table([("总体", overall), ("第三幕首领", boss3)]),
        "",
        "生命变化＝战后结算 HP − 进房前 HP；死亡为 −进房前 HP。每个入场先平均各自 8 次，再对入场等权平均。五数为这些入场均值的最小值、Q1、中位数、Q3、最大值。差值统一为 AlphaDefect − MCTS；Δ阵亡为百分点，正数代表 Alpha 阵亡更多。所有区间按原对局种子字符串聚类 bootstrap 10,000 次；跨角色复用的同名种子放在同一聚类。",
        "",
        "### Alpha 相对更强的遭遇前五",
        "",
        "按样本内平均 Δ生命排序，每个遭遇至少 5 个可比入场。",
        "",
        stat_table(
            [
                (name(e), summary["encounters"][e])
                for e in summary["strongest_encounters"]
            ]
        ),
        "",
        "### Alpha 相对更弱的遭遇前五",
        "",
        stat_table(
            [(name(e), summary["encounters"][e]) for e in summary["weakest_encounters"]]
        ),
        "",
        "## 执行后端与覆盖",
        "",
        stat_table(
            [
                ("Rust 直接打", summary["backends"]["rust_direct"]),
                ("真实宿主执行 MCTS", summary["backends"]["native"]),
                ("合计", overall),
            ]
        ),
        "",
        f"两路均不可行或一侧未完成：**{scope['unavailable']}/{scope['selected']} 个抽中入场**。逐入口原因见 [unavailable.jsonl](out/combat-vs-mcts/analysis-v1/unavailable.jsonl)。",
        "",
        "Rust 直接打的开场由真实游戏宿主从进房前保存还原，完成房间效果后导入 Rust，核对随机无关的公开字段；后续出牌与结算由 Rust 执行。任何一个世界建局、开场核对或对局失败，该入场整组改走真实宿主 8 次。真实宿主路线逐决策导出状态给冻结 Rust 的诚实 MCTS，执行动作与战果以宿主为准；两个后端不在同一入场的 8 次结果中混用。没有修改 Rust 引擎。",
        "",
        "## 按幕与房型",
        "",
        stat_table(
            [
                (f"第{act}幕·{ROOMS[room]}", summary["act_room"][f"{act}:{room}"])
                for act in (1, 2, 3)
                for room in ROOMS
            ]
        ),
        "",
        "## 按角色",
        "",
        stat_table([(ROLES[role], summary["roles"][role]) for role in ROLES]),
        "",
        "## 按遭遇（至少 5 个入场）",
        "",
        stat_table([(name(e), s) for e, s in summary["encounters"].items()]),
        "",
        "## 每个入场 8 次胜局数",
        "",
        "| 胜局数 / 8 | Alpha 入场数 | MCTS 入场数 |",
        "|---:|---:|---:|",
    ]
    text += [
        f"| {k}/8 | {overall['alpha']['win_count_distribution'][k]} | {overall['mcts']['win_count_distribution'][k]} |"
        for k in range(9)
    ]
    text += [
        "",
        f"Alpha 8/8 全赢而 MCTS 有败：**{overall['alpha_all8_mcts_notall8']}/{overall['n']} 个入场**；MCTS 8/8 全赢而 Alpha 有败：**{overall['mcts_all8_alpha_notall8']}/{overall['n']} 个入场**。",
        "",
        "## 五场首领逐回合并排轨迹",
        "",
        "见 [boss-comparisons.md](out/combat-vs-mcts/analysis-v1/boss-comparisons.md)。按入场 8 次均值的绝对 Δ生命选前五；每个入场展示最接近其平均差的一组配对世界，保留原始逐动作压缩轨迹链接。",
        "",
        "## 数据、口径与复现",
        "",
        "- 实际游戏程序集为 **v0.111.1 / cc1f9462**；宿主桥接、序列化与冻结 Rust 沿用 `v0.111.0` 版本标签。Rust 组的开场核对覆盖公开字段，后续结算由 Rust 执行，分后端结果保留这一执行差别。",
        "- 表中第 2 幕事件战为 0 个可比入场，来自可比性筛选；该行显示 —，未计算空样本均值或区间。",
        f"- 原始来源：150/150 局重放与正式记录胜负、终层一致，逐决策公开记录核对 **{panel['source_frames_verified']:,} 帧**，原局共 **{panel['source_battles']} 场战斗**。记录的是 `RunManager.EnterRoomInternal` 中任何 `BeforeRoomEntered` / `AfterRoomEntered` 效果之前的玩家保存，避免入房效果重复结算。原局实战结果另列，不混入新随机数 8 次平均。",
        "- 每次真实宿主开场核对练习快照的全部 JSON 玩家实例字段，恢复幕、楼层、过去房间历史、房间 ID 与遭遇自定义状态。沿用上游 PlayerSnapshot 的练习口径：RNG、掉落概率和遗物袋使用新练习种子的初始化值；原始完整玩家保存仍归档在 source/，不把其中的真实随机流交给策略。",
        "- AlphaDefect 使用原三份权重、CPU 贪心、战斗课程 mode=0、角色原观测格式 19/20/23；策略头以外未使用价值输出，未使用的特权价值输入清零。未接局外老师或 27B；局外仅重放原动作以取得入场。",
        "- MCTS 固定 `sts2_rs.src_hash() == f79571bdc1e03746`，`beliefdraw`，普通／精英／事件每步 1,000 次、首领 4,000 次，`c_puct=1.0,leaf_playouts=4`、搜索种子 0，其余冻结默认项。新世界种子见清单；两边均从相同进房前保存开始。未知抽牌顺序和真实随机流在搜索边界移除／belief 化；选择续段的真值副本仅重放已发生动作，搜索只接收其 belief_view 副本。",
        "- 主动用药只计实际执行的饮用动作，自动仙女触发、弃瓶和满栏移除不计主动饮用。回合数保留各引擎的战斗轮号；超出 3,000 动作或 300 轮、异常和未结算均保留为不可用，不伪记阵亡。",
        "- GPU 0 张。Rust 直接打阶段最多 64 个单线程 worker；真实宿主最多 32 个 worker 加 32 个独占宿主；Rust 尾部仅余一项时，保留原进程继续搜索，同时用 29 个 worker／宿主对处理回退项，执行进程合计不超过 64。另有断网、只读输入沙箱和私有共享内存。批量用 setsid nohup，按世界原子写指标与 gzip 轨迹；同配置断点续跑仅跳过完整世界。",
        "- 结论对应 Alpha 自身 A10 原局形成的入场分布；配对统计使用这批入场，不按原局胜负再筛选。",
        "",
        "### 产物",
        "",
        "- [后续 27B 入场清单（含不可比标记、8 个新种子与原局实战结果）](out/combat-vs-mcts/entries-27b-v1.jsonl)",
        "- [每入场均值与配对差 CSV](out/combat-vs-mcts/analysis-v1/entry-results.csv)",
        "- [完整统计 JSON](out/combat-vs-mcts/analysis-v1/summary.json)",
        "- [来源与抽样计数](out/combat-vs-mcts/panel-summary.json)",
        "- [Alpha 冻结配置](out/combat-vs-mcts/formal-alpha-v1/config.json) · [MCTS 冻结配置](out/combat-vs-mcts/formal-compare-v1/config.json)",
        "",
        "清单的 `load_protocol=native_pre_room_v1` 直接复用本轮 `Host.obs(reset, mode=combat, spec=...)`；每次把 `spec.seed` 换为指定 `world_seeds[i]`。它保留进房前状态，不把原来只收战斗中 state 的 `harness.combat.enter` 当成进房前载入接口。",
        "",
    ]
    if (ROOT / "formal-compare-v1/io-execution-revision.json").exists():
        text += [
            "### I/O 执行修订",
            "",
            "共享 NFS 出现写回阻塞，原逐动作 gzip 同步刷新拖慢进程。断点续跑只把同步刷新频率调整到每 20 秒，关闭战斗轨迹时完整落盘；已完成世界保持原样，策略、随机数与预算未变。",
            "",
            "[I/O 修订记录](out/combat-vs-mcts/formal-compare-v1/io-execution-revision.json)",
            "",
        ]
    if (ROOT / "formal-compare-v1/native-drain-execution-revision.json").exists():
        text += [
            "调度修订仅调整并发和任务顺序，未改策略、随机数或搜索预算；保留正在计算的 Rust 尾部，未重复运行该入场。",
            "",
            "[并发调度记录](out/combat-vs-mcts/formal-compare-v1/native-drain-execution-revision.json)",
            "",
        ]
    if scope.get("native_repair_attempts", 0):
        text += [
            "### 选择页阶段标签更正（独立 v2）",
            "",
            f"原生适配器把全部页面合成标成 PlayerPlayPhase；实际暂停在抽牌中的选择，冻结 Rust 续段可为 PlayerDraw。这一标签造成伪不一致。保留 v1 原件不动，对仅有该差异的 {scope['native_repair_attempts'] // 8} 个入场另跑各 8 次；仅在已声明的选择页忽略这个合成标签，其余状态照常核对，模型、MCTS 参数和引擎不变。主统计使用完整重测组。",
            "",
            "[v2 配置与源码哈希](out/combat-vs-mcts/formal-native-repair-v2/config.json)",
            "",
        ]
    if any(not s["n"] for s in summary["backends"].values()):
        text += [
            "计数为 0 的后端表格显示 —，源于该组没有入场，未计算空样本均值或区间。",
            "",
        ]
    if not rejected:
        text += [
            "不可比入口清单为 0 行，来自本轮两条路线的最终分类，符合全部入口可比的结果。",
            "",
        ]
    temporary = W / "COMBAT_VS_MCTS.md.tmp"
    temporary.write_text("\n".join(text))
    temporary.replace(W / "COMBAT_VS_MCTS.md")
    print(W / "COMBAT_VS_MCTS.md", flush=True)


if __name__ == "__main__":
    main()
