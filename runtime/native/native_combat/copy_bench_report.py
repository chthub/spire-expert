"""汇总三种复制途径的真实诊断；不同叶策略与RPC计时边界单列。"""

from __future__ import annotations

from release_config import path as release_path

import hashlib
import json
import statistics
from pathlib import Path

ROOT = release_path('COPY_BENCH_REPORT_LOCAL_NATIVE', 'local/native')


def main():
    files = [
        "heap-bench.json",
        "native-leaf-bench.json",
        "cs-copy-bench.json",
        "cs-rollout-bench.json",
        "replay-leaf-bench.json",
    ]
    raw = {name: json.loads((ROOT / name).read_text()) for name in files}
    assert all(report["complete"] for report in raw.values())
    heap, native, cs, solve, replay = [raw[name]["samples"] for name in files]
    assert all(
        row["root_equal"] and row["action_equal"] and row["chaotic_equal"]
        for row in heap
    )
    assert all(
        row["original_unchanged"]
        for group in (native, cs, solve, replay)
        for row in group
    )
    same = []
    for row in replay:
        peer = next(sample for sample in native if sample["step"] == row["step"])
        equal = all(
            row[key] == peer[key]
            for key in ("leaf_hp", "leaf_actions", "completed", "active_potions")
        )
        same.append(
            {
                "step": row["step"],
                "native_replay_leaf_equal": equal,
                "native_capture_ms": peer["capture_engine_ms"],
                "native_restore_frame_ms": peer["restore_frame_rpc_s"] * 1000,
                "replay_copy_ms": row["copy_rpc_s"] * 1000,
                "native_leaf_ms": peer["rollout_s"] * 1000,
                "replay_leaf_ms": row["rollout_s"] * 1000,
                "prefix_commands": row["prefix_commands"],
            }
        )
    assert all(row["native_replay_leaf_equal"] for row in same)
    forks = [ms for row in cs for ms in row["fork_ms"]]
    completed_cs = [row for row in solve if row.get("ok") and row.get("completed")]
    summary = {
        "nosl_validated": False,
        "source_game": "REGENT-A00-BJHPE5P32G",
        "heap_restore_and_action_equal": sum(
            row["root_equal"] and row["action_equal"] and row["chaotic_equal"]
            for row in heap
        ),
        "heap_validation_points": len(heap),
        "native_leaf_completed": sum(row["completed"] for row in native),
        "native_leaf_total": len(native),
        "native_root_prep_warm_median_ms": statistics.median(
            row["capture_engine_ms"] for row in native[1:]
        ),
        "native_restore_frame_median_ms": statistics.median(
            row["restore_frame_rpc_s"] * 1000 for row in native
        ),
        "native_leaf_median_ms": statistics.median(
            row["rollout_s"] * 1000 for row in native
        ),
        "native_network_load_s": raw["native-leaf-bench.json"]["network_load_s"],
        "cs_capture_success": sum(row["ok"] for row in cs),
        "cs_capture_total": len(cs),
        "cs_capture_warm_median_ms": statistics.median(
            row["capture_ms"] for row in cs[1:]
        ),
        "cs_fork_total": len(forks),
        "cs_fork_median_ms": statistics.median(forks),
        "cs_solve_completed": len(completed_cs),
        "cs_solve_total": len(solve),
        "cs_solve_median_ms": statistics.median(
            row["rollout_ms"] for row in completed_cs
        ),
        "cs_solve_errors": [
            {
                "step": row["step"],
                "category": row["category"],
                "error": row.get("error", "").split("\n")[0],
            }
            for row in solve
            if not row.get("ok")
        ],
        "replay_total": len(replay),
        "replay_copy_median_ms": statistics.median(
            row["copy_rpc_s"] * 1000 for row in replay
        ),
        "replay_leaf_median_ms": statistics.median(
            row["rollout_s"] * 1000 for row in replay
        ),
        "paired_native_replay": same,
        "binary_sha256": {
            name: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for name, path in {
                "heap-bench.json": "Sts2Headless-before-cs.dll",
                "native-leaf-bench.json": "release/Sts2Headless.dll",
                "cs-copy-bench.json": "Sts2Headless-before-cs-rollout.dll",
                "cs-rollout-bench.json": "release/Sts2Headless.dll",
                "replay-leaf-bench.json": "Sts2Headless-before-cs-rollout.dll",
            }.items()
        },
        "input_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in files
        },
    }
    (ROOT / "native-copy-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    paired_table = "\n".join(
        f"| {row['step']} | {row['prefix_commands']} | {row['native_restore_frame_ms']:.2f} | {row['replay_copy_ms']:.2f} | {row['native_leaf_ms']:.2f} | {row['replay_leaf_ms']:.2f} |"
        for row in same
    )
    report = f"""# 三种原生复制途径：诊断初测

包括同一储君整局重放中的中途/待选复制和后续推演；不包括NOSL世界验收、五角色推广与正式300场配对。当前LV2-v2默认推演保持Rust。

| 途径 | 根准备，中位ms（除首次） | 分支复制，中位ms | 后续策略 | 完成/请求 | 后续推演中位ms |
| --- | ---: | ---: | --- | ---: | ---: |
| v0.113原地快照移植至v0.111 | {summary["native_root_prep_warm_median_ms"]:.2f} | {summary["native_restore_frame_median_ms"]:.2f} | 原生AlphaDefect贪心 | {summary["native_leaf_completed"]}/{summary["native_leaf_total"]} | {summary["native_leaf_median_ms"]:.2f} |
| 真CS v0.50.1 Capture/Fork | {summary["cs_capture_warm_median_ms"]:.2f} | {summary["cs_fork_median_ms"]:.4f} | CS快档 | {summary["cs_solve_completed"]}/{summary["cs_solve_total"]} | {summary["cs_solve_median_ms"]:.2f} |
| 保存初始全局随机流＋完整动作重放 | 已有动作带 | {summary["replay_copy_median_ms"]:.2f} | 原生AlphaDefect贪心 | {sum(row["completed"] for row in replay)}/{len(replay)} | {summary["replay_leaf_median_ms"]:.2f} |

CS Fork仅计内部对象复制（{len(forks)}次），原地恢复与重放包含RPC/观测编码；CS叶策略执行搜索，另两臂执行同一个贪心网络。表中的两类计时边界与策略不同，不能用表格直接比较纯复制倍率或策略强弱。

## 同一贪心策略的4个同根比较

| 战斗动作步 | 重放命令数 | 原地恢复含帧ms | 从头重放ms | 原地分支后贪心ms | 重放后贪心ms |
| --- | ---: | ---: | ---: | ---: | ---: |
{paired_table}

上述4点的策略、根状态、随机流和终局指标相同；两臂均关闭AD_CAPTURE_PATH。根快照准备单列于上表，不重复计入每个分支恢复。

## 正确性与接口依据

- 原地快照：{len(heap)}/{len(heap)}个根恢复及同动作重现的完整本体状态与全局Rng.Chaotic相同。原生贪心推演后{len(native)}/{len(native)}个根恢复相同。
- 原地复制与重放的4个同根比较：生命、动作数、主动用药和完成标记4/4相同；逐根开销见JSON的paired_native_replay。
- CS：{len(cs)}/{len(cs)}个根在现有宿主同进程Capture成功，共{len(forks)}次Fork。返回类型是CombatPredictionSimulator/SimulatedCombatState；尚未适配为AlphaDefect网络的原生观察。
- CS快档20/20000/16/8/12、软1h、硬90s、并行1、Smart药水；3个根预测终局，熵PlayerDraw待选被拒绝。源码CombatBeamSolver.Phases.cs要求Play，IncludeTurnSetup模式要求Start；本次Root为Draw。CS快档应在原生待选完成后进入计算。其终局为求解器预测，未在此实验中逐动作本体核验。
- 复制/求解的原局核对均包含完整native_board及全局随机流。所用随机流保留原值作诊断；世界重排与已知顶/底保护另验。

## 后续实现选择

选用移植的原地快照作为原生推演复制实现：现有AlphaDefect叶策略直接可用，中途和多类待选已验证到结算及回滚；重放保留为回归参照，CS快档保留为可选叶策略。默认切换仍需完成完整NOSL/副作用验收、300场战斗配对与原300整局重跑。

重放初次失败来自CombatBridge记录器对“未结算战斗再reset”的保护。世界宿主关闭AD_CAPTURE_PATH后，四个同根重放均通过；主局记录器保持不变。MOCK能力显示名缺失则沿用原SolverHarness的MissingLocAsKey补丁，失败记录均保留。

## 证据

根目录：`{ROOT}`。汇总`native-copy-summary.json`记录输入SHA；原始文件为{", ".join(files)}。源码见同目录入口脚本所在的ours/native_combat/，复制宿主来源与补丁见clone-source-manifest.json、snapshot-port.patch和CopySolverBench.cs。
"""
    Path(__file__).with_name("NATIVE_COPY_BENCH.md").write_text(report)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
