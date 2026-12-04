"""完成后补记实际评测墙钟；不重跑模型、不改动既有归档版本。"""

import json
import subprocess
from collections import defaultdict
from datetime import UTC, datetime

from train.sft.checkpoint_publish import publish
from train.sft.combat_27b_data import digest
from train.sft.unified_data import lines
from train.sft.unified_v2_protocol import LOCAL, PUBLISH, REPORT, dump, load


def birth(path):
    value = int(subprocess.check_output(["stat", "-c", "%W", str(path)], text=True))
    if value <= 0:
        raise ValueError(f"缺文件创建时间：{path}")
    return value


def utc(value):
    return datetime.fromtimestamp(value, UTC).isoformat(timespec="seconds")


def span(name, start, end, n, method):
    if end < start:
        raise ValueError(name)
    return {
        "name": name,
        "start": start,
        "end": end,
        "start_utc": utc(start),
        "end_utc": utc(end),
        "seconds": end - start,
        "n": n,
        "method": method,
    }


def main():
    if not (LOCAL / "DELIVERY-READY.json").exists():
        raise ValueError("全套尚未完成")
    rows = []
    for variant, label in [("v1", "第一版末步"), ("final", "第二版末步")]:
        root = LOCAL / "eval" / variant
        status = load(root / "service-status.json")
        flags = status["vllm_flags"]
        if (
            status["replicas"] != 8
            or status["ready"] != list(range(8))
            or flags[flags.index("--tensor-parallel-size") + 1] != "1"
        ):
            raise ValueError("实际服务副本或TP与记录不同")
        rows.append(
            span(
                label + "服务准备",
                birth(root / "service.log"),
                status["epoch"],
                8,
                "服务日志创建到8副本ready的状态时间",
            )
        )
        jobs = load(
            LOCAL / ("live-jobs-added.json" if variant == "v1" else "live-jobs.json")
        )
        folders = [root / "live" / j["key"] for j in jobs]
        rows.append(
            span(
                label + "整局实打",
                min(birth(p / "worker.log") for p in folders),
                max((p / "result.json").stat().st_mtime for p in folders),
                len(jobs),
                "第一局worker日志创建到最后一局结果写完",
            )
        )
    root = LOCAL / "eval/final"
    rows.append(
        span(
            "第二版离线合计",
            birth(root / "offline.jsonl"),
            (root / "offline.jsonl").stat().st_mtime,
            28341,
            "原子改名保留的临时输出文件创建时间到末条写完",
        )
    )
    rows.append(
        span(
            "第二版局内",
            birth(root / "combat/jobs.json"),
            (root / "combat/summary.json").stat().st_mtime,
            300,
            "局内任务清单创建到summary写完",
        )
    )
    groups = defaultdict(list)
    for row in lines(root / "offline.jsonl"):
        groups[row["task"]].append(row)
    labels = {
        "teacher": "一致率",
        "page": "读页",
        "map": "读图",
        "knowledge": "知识",
        "general": "通用回归",
    }
    for task, group in groups.items():
        rows.append(
            span(
                "第二版离线／" + labels[task],
                min(r["reply"]["created"] for r in group),
                max(r["reply"]["created"] + r["seconds"] for r in group),
                len(group),
                "服务响应created秒级时刻加请求耗时重建的覆盖区间",
            )
        )
    receipt = load(LOCAL / "report-publication.json")
    old_hash = receipt["sha256"]["27B统一训练_第二版.md"]
    report = REPORT
    if digest(report) != old_hash:
        raise ValueError("时长补记前报告与已发布版本不同")
    payload = {
        "rows": rows,
        "original_report_sha256": old_hash,
        "replicas": 8,
        "tensor_parallel_size": 1,
        "startup_batch": 2,
        "live_concurrency": 8,
        "offline_threads": 64,
        "combat_workers": 32,
        "measurements": "业务阶段是顺序执行；离线单项覆盖区间可有重叠，不可相加。单项响应created精度为秒，重建值非独立阶段精确起止。原8单卡副本配置未改变，已完成结果全部复用，无重跑。",
    }
    dump(LOCAL / "evaluation-wallclock.json", payload)
    text = [
        "",
        "## 实际墙钟与并行配置补记",
        "",
        "本轮全部训练和评测已完成，保留全部既有结果，没有为重排并行而重跑。服务状态及启动参数证实：每个权重实际使用8个单卡副本，TP=1；batch=2是每批启动两个副本，最终ready为0–7共8个副本。",
        "",
        "本轮实际按第一版新增300局→第二版离线→局内300场→第二版600局执行；没有做中间存档评测。整局并发8局、离线64请求线程、局内32个worker。没有记录整段运行的总进程峰值，不把配置值写作实测峰值。由于补充排程要求到达时全套已经结束，未再启服务或重跑已完成结果。",
        "",
        "| 项目 | 数量 | 开始UTC | 结束UTC | 墙钟分钟 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        text.append(
            f"| {r['name']} | {r['n']} | {r['start_utc']} | {r['end_utc']} | {r['seconds'] / 60:.2f} |"
        )
    text += [
        "",
        "服务准备、整局、离线合计与局内阶段使用原始文件创建／末次写入时间和ready状态时间。离线各子项没有保存独立阶段计时器，表中单项区间从实际响应created和请求耗时重建，精度约秒；并发覆盖区间可能重叠，不能相加，也没有把逐请求耗时累加冒充墙钟。",
        "",
        "原报告和其核验回执保留在report/；补记版另存report-timing/，训练数据、权重和全部评分均未改动。",
        "",
    ]
    with report.open("a") as f:
        f.write("\n".join(text))
    stage = LOCAL / "timing-report-stage"
    stage.mkdir(exist_ok=True)
    for source in (report, LOCAL / "evaluation-wallclock.json"):
        (stage / source.name).write_bytes(source.read_bytes())
    dump(
        stage / "revision.json",
        {
            "original_report_sha256": old_hash,
            "updated_report_sha256": digest(report),
            "results_unchanged": True,
            "gpu_jobs_restarted": False,
        },
    )
    hashes = publish(stage, PUBLISH / "report-timing")
    dump(
        LOCAL / "timing-publication.json",
        {
            "status": "verified",
            "sha256": hashes,
            "destination": str(PUBLISH / "report-timing"),
        },
    )
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
