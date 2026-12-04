"""从正式结果生成四行摘要、每局耗时表和标注开销分布。"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def stats(values):
    values = sorted(values)

    def q(p):
        x = (len(values) - 1) * p
        i = int(x)
        return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (x - i)

    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "min": min(values),
        "max": max(values),
        "median": statistics.median(values),
        "p25": q(0.25),
        "p75": q(0.75),
        "p90": q(0.9),
    }


def main(root, report):
    root = Path(root)
    verification = json.loads((root / "verification/summary.json").read_text())
    rows = []
    label_cost = []
    routes = []
    reasons = {}
    eligible = deviations = 0
    for path in sorted((root / "annotated/proxy").glob("*/result.json")):
        r = json.loads(path.read_text())
        b = json.loads(
            (root / "baseline/proxy" / path.parent.name / "result.json").read_text()
        )
        job = r["job"]
        rows.append(
            {
                "角色": job["character"],
                "进阶": job["ascension"],
                "种子": job["seed"],
                "胜": r["win"],
                "终层": r["floor"],
                "标注数": r["labels"],
                "可用数": r["usable"],
                "整局秒": r["seconds"],
                "标注秒": r["label_seconds"],
                "不标注秒": b["seconds"],
                "减速倍数": r["seconds"] / b["seconds"],
            }
        )
        for l in json.loads((path.parent / "labels.json").read_text()):
            label_cost.append(l["total_seconds"])
            if l.get("route"):
                routes.append(
                    {
                        "key": job["key"],
                        "point": l["point"],
                        "seconds": l["rollout_seconds"],
                        "restore_seconds": l["restore_seconds"],
                        "total_seconds": l["total_seconds"],
                        "native_actions": len(l["source_actions"]),
                        "complete": l["usable"],
                        "route": (l.get("route_label") or {})
                        .get("arguments", {})
                        .get("路线", []),
                    }
                )
            if l["error"]:
                reasons[l["error"]] = reasons.get(l["error"], 0) + 1
        eligible += r["eligible"]
        deviations += r["deviations"]
    out = root / "verification"
    with (out / "games.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    proxy_paths = list((root / "annotated/proxy").glob("*/result.json"))
    wall_start = min(
        (path.parent / "process.pid").stat().st_mtime for path in proxy_paths
    )
    wall_end = max(path.stat().st_mtime for path in proxy_paths)
    measurements = {
        "measured_proxy_wall_seconds": wall_end - wall_start,
        "measured_proxy_games_per_hour": len(proxy_paths)
        * 3600
        / (wall_end - wall_start),
        "measured_worker_limit": 4,
        "whole_game": stats([r["整局秒"] for r in rows]),
        "labeling_per_game": stats([r["标注秒"] for r in rows]),
        "baseline": stats([r["不标注秒"] for r in rows]),
        "slowdown_per_game": stats([r["减速倍数"] for r in rows]),
        "per_label": stats(label_cost),
        "routes": stats([r["seconds"] for r in routes]),
        "relative_total_slowdown": sum(r["整局秒"] for r in rows)
        / sum(r["不标注秒"] for r in rows),
        "equivalent_48_process_games_per_hour": 6
        * 3600
        / statistics.mean(r["整局秒"] for r in rows),
        "deviations": deviations,
        "eligible": eligible,
    }
    (out / "timing.json").write_text(
        json.dumps(measurements, ensure_ascii=False, indent=2) + "\n"
    )
    (out / "routes.json").write_text(
        json.dumps(routes, ensure_ascii=False, indent=2) + "\n"
    )
    v = verification
    m = measurements
    lines = [
        f"保存/恢复一致局数：{v['restore_equal_games']}/{v['games']} 局，{v['steps']:,} 个原生步骤逐步一致。",
        f"老师自标一致率：可用工具标签 {v['self_tool_equal']}/{v['self_tool_labels']} 条；20局原生规划 {v['self_equal']}/{v['self_labels']} 条。",
        f"每局标注耗时与每小时可标局数：平均 {m['labeling_per_game']['mean']:.1f} 秒/局；48 进程线性折算 {m['equivalent_48_process_games_per_hour']:.1f} 局/小时。",
        f"数据检查通过率：可用片段 {v['usable_checks_passed']}/{v['usable_samples']} 三项全通过。",
        "",
        "# DAgger CPU 标注采集",
        "",
        f"包含50局CPU替身实际到达状态的老师标签；纳入{v['usable_samples']}条可用且三项检查通过的独立房间片段，另{v['samples'] - v['usable_samples']}条不可用片段保留诊断。20局老师自标及其他诊断数据不入训练集。",
        "",
        "## 保存恢复与策略",
        "",
        "检查点保存初始reset、完整RPC动作带及全局Rng.Chaotic完整状态。分支在另一宿主从涅奥重放到当前停点，核验整份原生存档，再执行老师推演；推演后丢弃分支，实际对局保持原件。整局有标注/无标注配对还逐步比较候选、玩家、敌人及随机数计数，并比较每个局外点的完整存档和最终完整存档。只排除start_time、run_time、save_time、win_time四个计时字段。",
        "",
        "原宿主没有JSON存档载入接口。复用进程的reset会保留全局发现记录；隔离宿主补丁在reset时重建ProgressState，再重放完整动作带，保留全解锁建局。另有全局Rng.Chaotic不在SerializableRun内：审判参赛编号使用该流，旧原型相同对局曾显示545/853，改变了格式28网络选项。新增RPC在开局保存原系统初态，配对与重建均恢复该原始状态，不固定成常数；逐步状态摘要也纳入此流。定向回归已比较三次完整观察恢复及后续八步。旧原型全部排除，正式局重新采集。随机流内部状态仅用于宿主运行与开发侧核验，不进入模型输入；网络的特权特征逐帧断言为零。",
        "",
        "CPU替身在发布老师的原生候选上以0.3概率选择另一合法动作，其他决策跟随老师；单项自动步复用现有harness，战斗由AlphaDefect贪心执行。原生菜单的牌奖跳过会结束该次尝试；工具菜单的跳过返回父页，因此老师推演保留发布网络的原生菜单语义，随后复用原有净工具编译器。",
        "",
        f"实际偏离 {deviations}/{eligible} 个有替代动作的局外决策。种子使用R800–R804的900100/901000新训练区，逐个排除SHA256(seed)%20=0的留出、0–19及913/914种子区。",
        "",
        "训练片段逐停点独立重开完整公开锚点，追加老师工具调用及其实际执行返回；不把代理动作的结果接在老师反事实动作后面。结构与strategic_teacher_v1房间对话相同，入口为data/strategic_dagger_cpu_v1/training-rooms.jsonl。源老师每个原生动作的softmax概率与编译后净调用实际执行的概率分别保存。",
        "",
        "## 开销",
        "",
        "| 指标 | 平均 | 中位数 | P25–P75 | 最小–最大 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for title, key in [
        ("整局，秒", "whole_game"),
        ("每局标注，秒", "labeling_per_game"),
        ("无标注整局，秒", "baseline"),
        ("每条标注，秒", "per_label"),
        ("首选路整幕推演，秒", "routes"),
        ("逐局减速倍数", "slowdown_per_game"),
    ]:
        s = m[key]
        lines.append(
            f"| {title} | {s['mean']:.2f} | {s['median']:.2f} | {s['p25']:.2f}–{s['p75']:.2f} | {s['min']:.2f}–{s['max']:.2f} |"
        )
    lines.extend(
        [
            "",
            f"整局超过10分钟 {sum(r['整局秒'] > 600 for r in rows)}/{len(rows)} 局；代理阵亡 {sum(not r['胜'] for r in rows)}/{len(rows)} 局。",
            "",
            f"按总时间比减速 {m['relative_total_slowdown']:.2f} 倍。实际仅运行CPU任务，进程上限32；48进程折算按6个工作进程、每个含1个Python与3个双进程原生宿主计算，调度另计2个进程，共44个进程。该折算没有实际启动48个进程。",
            "",
            f"实测4个采集工作进程共享队列，50局代理从首个启动到末个结束共{m['measured_proxy_wall_seconds']:.1f}秒，吞吐{m['measured_proxy_games_per_hour']:.1f}局/小时；该区间前段与自标末尾重叠。",
            "",
            "每幕首次选路的完整老师路线、原生动作数、恢复／推演／总耗时见verification/routes.json；每局耗时见verification/games.csv。",
            "",
            "## 检查与产物",
            "",
            f"全部片段三项全通过 {v['all_three_passed']}/{v['samples']}；缺少工具标签 {v['missing_tool_labels']} 个停点。不可用原因、逐条引用检查、牌面检查与配对差异均保留在verification/。",
            "",
            "数据、原始检查点、请求动作、逐步状态摘要与独立宿主补丁另见README_DAGGER.md。",
        ]
    )
    excluded = []
    for cohort in ("self", "proxy"):
        for path in sorted((root / "annotated" / cohort).glob("*/labels.json")):
            for tag in json.loads(path.read_text()):
                if tag["usable"]:
                    continue
                reason = tag.get("error") or "未通过核验"
                audits = []
                diagnostic = (
                    path.parent / "compile-errors" / str(tag["point"] + 1) / "compiled"
                )
                for file in diagnostic.glob("*/audit.json"):
                    audits.extend(json.loads(file.read_text()))
                differences = [d for row in audits for d in row.get("differences", [])]
                if differences and all(
                    "potion_choices" in d["path"]
                    or "potion_discarded" in d["path"]
                    or "discovered_potions" in d["path"]
                    for d in differences
                ):
                    reason = "净结果编译省略领取后丢弃药水的中间动作，领取／弃药历史或已发现药水不同；完整存档核验拒绝纳入。"
                elif any(
                    "来源可见牌面不在当前可选牌组" in row.get("reason", "")
                    for row in audits
                ):
                    reason = "商店移除升级防御时，来源牌面在当前可选根牌组中没有完全相等项，目标匹配器拒绝绑定。"
                excluded.append(
                    {
                        "cohort": cohort,
                        "key": path.parent.name,
                        "point": tag["point"] + 1,
                        "reason": reason,
                        "audit": audits,
                    }
                )
    (out / "unusable-explanations.json").write_text(
        json.dumps(excluded, ensure_ascii=False, indent=2) + "\n"
    )
    lines.extend(
        [
            "",
            "## 未纳入片段（逐条）",
            "",
            "下列片段均保留原始证据并标为不可用，不进入训练索引。自标原生决策一致性仍按全部停点计数。",
            "",
            "| 组别／对局 | 停点（1起） | 原因 |",
            "| --- | ---: | --- |",
        ]
    )
    for item in excluded:
        lines.append(
            f"| {item['cohort']}／{item['key']} | {item['point']} | {item['reason']} |"
        )
    Path(report).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    main(a.root, a.report)
