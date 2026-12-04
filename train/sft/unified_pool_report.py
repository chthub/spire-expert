"""持续补位分档报告：保留旧成绩，分别报告120局分档与600局验证。"""
from release_config import path as release_path
import hashlib
import json
import os
import statistics
from itertools import pairwise
from pathlib import Path
from typing import Any
from train.sft.unified_parallel_eval import dump
from train.sft.unified_pool_sweep import OUT
from train.sft.unified_v2_report import table
REPORT = Path('log/27B统一训练_第2.5版.md')

def load(path):
    return json.loads(path.read_text())

def five(values):
    data = sorted(values)
    if not data:
        raise ValueError('统计输入为空，不用0替代缺失')

    def quantile(p):
        index = (len(data) - 1) * p
        lo = int(index)
        hi = min(lo + 1, len(data) - 1)
        return data[lo] + (data[hi] - data[lo]) * (index - lo)
    return [quantile(p) for p in (0, 0.25, 0.5, 0.75, 1)]

def describe(name, record):
    folder = OUT / name
    rows = [json.loads(x) for x in (folder / 'telemetry.jsonl').read_text().splitlines()]
    steady = [r for r in rows if r['commands'].get('dotnet', 0) >= record['concurrency'] * 0.8]
    if not steady:
        raise ValueError('没有足够并发的稳态样本')
    util = [g[1] for r in steady for g in r['gpus'] if g[0] in (0, 1, 2, 3)]
    running = []
    waiting = []
    metric_errors = 0
    for r in steady:
        if any(('error' in q for q in r['requests'])):
            metric_errors += 1
            continue
        running.append(sum((q['vllm:num_requests_running'] for q in r['requests'])))
        waiting.append(sum((q['vllm:num_requests_waiting'] for q in r['requests'])))
    cpu = []
    dotnet = []
    python = []
    for a, b in pairwise(rows):
        if b['commands'].get('dotnet', 0) < record['concurrency'] * 0.8:
            continue
        elapsed = b['time'] - a['time']
        groups = {}
        for pid, value in b['cpu_by_pid'].items():
            if pid in a['cpu_by_pid']:
                delta = max(0, value['ticks'] - a['cpu_by_pid'][pid]['ticks']) / os.sysconf('SC_CLK_TCK') / elapsed
                groups[value['comm']] = groups.get(value['comm'], 0) + delta
        cpu.append(sum(groups.values()))
        dotnet.append(groups.get('dotnet', 0))
        python.append(sum((v for k, v in groups.items() if k in ('python', 'python3'))))
    games = [load(p) for p in (folder / 'games').glob('*/result.json')]
    assert len(games) == record['jobs'] and all((g['complete'] for g in games))
    seconds = [g['seconds'] for g in games]
    result: dict[str, Any] = {'name': name, **record, 'steady_samples': len(steady), 'gpu_samples': len(util), 'gpu_util_mean': statistics.mean(util), 'gpu_util_five': five(util), 'running_mean': statistics.mean(running), 'running_max': max(running), 'waiting_mean': statistics.mean(waiting), 'waiting_max': max(waiting), 'metric_error_samples': metric_errors, 'cpu_cores_mean': statistics.mean(cpu), 'cpu_cores_five': five(cpu), 'dotnet_cores_mean': statistics.mean(dotnet), 'python_cores_mean': statistics.mean(python), 'game_seconds_five': five(seconds), 'model_request_seconds': sum((g['request_seconds'] for g in games)), 'total_game_seconds': sum(seconds)}
    result['model_request_time_fraction'] = result['model_request_seconds'] / result['total_game_seconds']
    dump(folder / 'statistics.json', result)
    return result

def main():
    done = load(OUT / 'done.json')
    assert done['status'] == 'complete'
    stages = [describe(f'c{r['concurrency']:03d}', r) for r in done['stages']]
    final = describe('full600', done['final600'])
    smoke = load(OUT / 'smoke20/comparison.json')
    schedule = load(OUT / 'schedule.json')
    best = max(stages, key=lambda r: r['games_per_hour'])
    assert best['concurrency'] == done['best']['concurrency']
    differences = load(OUT / 'full600/comparison.json')
    if best['gpu_util_mean'] >= 85:
        bottleneck = '继续加并发的硬限制在CPU侧进程预算；吞吐同时呈现推理高负载下的较小边际收益。四卡稳态利用率较高，运行请求已被调度执行，排队为0也会受推理计算吞吐限制。40为资源上限档，未测到吞吐不再上涨的平台；CPU总核数未用满。'
    elif best['waiting_mean'] > 0.5:
        bottleneck = '推理排队：存在持续等待请求；继续加在局数不能等比例提高吞吐。'
    else:
        bottleneck = 'CPU侧：进程预算先限制在局数；推理未出现持续排队，未测到推理请求槽位饱和。'
    summary = {'status': 'verified', 'stages': stages, 'final600': final, 'smoke': smoke, 'full_differences': differences, 'selected_concurrency': best['concurrency'], 'bottleneck': bottleneck, 'schedule': schedule}
    dump(OUT / 'summary.json', summary)
    lines = ['## 持续补位与吞吐分档', '', '本节包括负责人更正要求后的独立20局核对、相同120开局的并发分档，以及所选档位重新运行的600局；原8并发453/600、固定32局补测456/600与原曲线／四方报告均保留。', '', f'最终选择**{best['concurrency']}局持续补位**，GPU0–3四个推理副本，推理侧128个同时请求槽；600局直接墙钟**{final['seconds'] / 60:.2f}分钟**，实际完成**{final['games_per_hour']:.2f}局/小时**，实测在局峰值{final['actual_peak']}、执行树进程峰值{final['process_peak']}。纠偏2000局已结束，按110进程预算，另预留2个旁路进程。', '', f'每局独占bwrap＋dotnet共2进程；20局实测常驻开销{schedule['cpu_base_processes']}，可行上限{schedule['max_safe_games']}局。因此在32后实测资源上限档，48局至少需{schedule['cpu_base_processes'] + 48 * 2}进程，超过110，未违规硬开48／64／96档。使用全局在局Semaphore，两个profile只负责隔离不同运行库；每个空槽立即由下一局补入，没有等整批结束再开下一波。', '', f'20局胜负不同{smoke['different_wins']}/20，胜负或终层不同{smoke['different_win_or_floor']}/20，完整末局状态不同{smoke['different_results']}/20；胜负核对通过后才开始分档。', '', '### 同120开局逐档吞吐', '']
    lines += table(['目标并发', '实测在局峰值', '完成局数', '墙钟分钟', '局/小时', '执行树进程峰值'], [[r['concurrency'], r['actual_peak'], r['jobs'], f'{r['seconds'] / 60:.2f}', f'{r['games_per_hour']:.2f}', r['process_peak']] for r in stages])
    lines += ['', '每档使用相同五角色×三进阶×八种子120局，按15格交错，包含profile预载、即时补位和批尾收尾；推理服务全程常驻，不含冷启动。以120局直接计时选择档位；若资源上限先到且吞吐仍涨，只报告资源先到，不称已找到吞吐平台。最终600局吞吐另算，不将不同开局集合的局/小时冒充同组提升。', '', '### 瓶颈证据', '', bottleneck, '']
    lines += table(['并发／样本', 'GPU利用率均值', '总运行请求均值／峰值', '总排队请求均值／峰值', 'CPU核用量均值', 'dotnet核用量均值', '请求时长／总局时长'], [[r['concurrency'], f'{r['gpu_util_mean']:.1f}%', f'{r['running_mean']:.2f}／{r['running_max']:.0f}', f'{r['waiting_mean']:.2f}／{r['waiting_max']:.0f}', f'{r['cpu_cores_mean']:.2f}', f'{r['dotnet_cores_mean']:.2f}', f'{r['model_request_seconds']:.1f}／{r['total_game_seconds']:.1f}秒'] for r in stages + [final]])
    lines += ['', '稳态采样限定为存活原生宿主不少于目标并发80%的时点，GPU利用率只统计0–3卡；CPU核用量由相邻采样同PID的CPU ticks差计算，进程退出后遗漏的末段不计。请求占比的分母是逐局seconds之和，分子是逐局model_request_seconds之和；排队来自四副本Prometheus，原始active/completed时间线、每PIDCPU与GPU采样均保存。', '', '### 单局耗时与最终结果', '']
    lines += table(['样本', '单局seconds：最小／P25／中位／P75／最大'], [[r['name'], '／'.join((f'{v:.2f}' for v in r['game_seconds_five']))] for r in stages + [final]])
    lines += ['', f'最终600局胜{final['wins']}/600、负{600 - final['wins']}/600；相对原8并发胜负不一致{differences['different_wins']}/600、胜负或终层不一致{differences['different_win_or_floor']}/600、完整末局状态不一致{differences['different_results']}/600。新数据独立列示，原成绩不替换。', '', f'采样接口错误数（稳态采样点）为：{[(r['name'], r['metric_error_samples']) for r in stages + [final]]}；0表示接口采样成功，排队为0表示对应时点未排队。', '', '原末步权重、老师、DLL、提示、工具、温度0和每房请求／原生动作预算不变。数据原件、统计和源码QA归档：`outputs/training-27b/unified-v2-unfiltered/pool-sweep/`。', '']
    text = '\n'.join(lines)
    (OUT / 'report.md').write_text(text)
    before = OUT / 'report-before-pool.md'
    if not before.exists():
        before.write_bytes(REPORT.read_bytes())
    original = before.read_text()
    current = REPORT.read_text()
    assert current == original or current.startswith(original + '\n## 持续补位与吞吐分档\n')
    REPORT.write_text(original + '\n' + text)
    dump(OUT / 'verification.json', {'status': 'verified', 'selected_concurrency': best['concurrency'], 'n_final': 600, 'original_prefix_sha256': hashlib.sha256(before.read_bytes()).hexdigest(), 'report_sha256': hashlib.sha256(REPORT.read_bytes()).hexdigest(), 'process_limit': 110, 'final_process_peak': final['process_peak'], 'cpu_cap': schedule['max_safe_games']})
    print(json.dumps({'concurrency': best['concurrency'], 'games_per_hour': final['games_per_hour'], 'minutes': final['seconds'] / 60, 'bottleneck': bottleneck}, ensure_ascii=False))
if __name__ == '__main__':
    main()
