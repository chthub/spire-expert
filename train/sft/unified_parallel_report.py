"""并发补测的计时、20局核对和600局配对结果；原成绩保留。"""
from release_config import path as release_path
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any
from train.sft.checkpoint_publish import publish
from train.sft.unified_parallel_eval import OUT, ROOT, dump
from train.sft.unified_v2_report import five_text, rate, table
REPORT = Path('log/27B统一训练_第2.5版.md')

def load(p):
    return json.loads(p.read_text())

def diagnose_differences(comparison):

    def records(path):
        return [json.loads(x) for x in path.read_text().splitlines()]

    def norm(x):
        if isinstance(x, dict):
            return {k: norm(v) for k, v in x.items() if k not in ('id', 'tool_call_id')}
        if isinstance(x, list):
            return [norm(v) for v in x]
        return x

    def answer(x):
        message = x['raw']['choices'][0]['message']
        return {'content': message.get('content'), 'calls': [(t['function']['name'], json.loads(t['function']['arguments'])) for t in message.get('tool_calls') or []]}
    result = []
    for case in comparison['cases']:
        key = case['key']
        old = records(ROOT / 'eval/final/live' / key / 'requests.jsonl')
        new = records(OUT / 'full600/games' / key / 'requests.jsonl')
        a = [r for r in old if r['kind'] == 'response']
        b = [r for r in new if r['kind'] == 'response']
        qa = [r for r in old if r['kind'] == 'request']
        qb = [r for r in new if r['kind'] == 'request']
        for i, (x, y) in enumerate(zip(a, b)):
            if answer(x) != answer(y):
                result.append({'key': key, 'first_response_difference': i + 1, 'all_inputs_equal_through_difference': all((norm(u['messages']) == norm(v['messages']) and u['tools'] == v['tools'] for u, v in zip(qa[:i + 1], qb[:i + 1])))})
                break
        else:
            result.append({'key': key, 'no_response_difference_in_common_prefix': True, 'old_responses': len(a), 'new_responses': len(b)})
    dump(OUT / 'full600/divergence-diagnosis.json', result)
    return result

def main():
    assert load(OUT / 'done.json')['status'] == 'complete'
    timing = load(OUT / 'full600/timing.json')
    smoke = load(OUT / 'smoke20/comparison.json')
    assert timing['jobs'] == 600 and timing['concurrency'] == 32 and (timing['actual_game_peak'] == 32) and (timing['process_peak'] <= 96)
    jobs = load(ROOT / 'live-jobs.json')
    old = []
    new = []
    starts = []
    ends = []
    for j in jobs:
        source = ROOT / 'eval/final/live' / j['key'] / 'result.json'
        a = load(source)
        b = load(OUT / 'full600/games' / j['key'] / 'result.json')
        assert a['complete'] and b['complete']
        old.append(a)
        new.append(b)
        end = source.stat().st_mtime
        starts.append(end - a['seconds'])
        ends.append(end)
    paired = {'both_win': sum((a['win'] and b['win'] for a, b in zip(old, new))), 'old_only': sum((a['win'] and (not b['win']) for a, b in zip(old, new))), 'new_only': sum((b['win'] and (not a['win']) for a, b in zip(old, new))), 'both_loss': sum((not a['win'] and (not b['win']) for a, b in zip(old, new)))}
    comparison = load(OUT / 'full600/comparison.json')
    diagnostic = diagnose_differences(comparison)
    diagnostic_equal = sum((r.get('all_inputs_equal_through_difference', False) for r in diagnostic))
    summary: dict[str, Any] = {'n': 600, 'replicas': 4, 'configured_concurrency': 32, 'actual_game_peak': timing['actual_game_peak'], 'process_peak': timing['process_peak'], 'wall_seconds': timing['wall_seconds'], 'wall_minutes': timing['wall_seconds'] / 60, 'original_eight_wall_reconstructed_seconds': max(ends) - min(starts), 'old_win': sum((r['win'] for r in old)), 'new_win': sum((r['win'] for r in new)), 'paired': paired, 'smoke': smoke, 'full_differences': comparison, 'old_game_seconds_five': five_text([r['seconds'] for r in old]), 'new_game_seconds_five': five_text([r['seconds'] for r in new])}
    dump(OUT / 'summary.json', summary)
    section = ['## 整局并发补测', '', '包括同一末步权重、同600开局的独立高并发补测和先行20局核对；原8并发的453/600及前述曲线／四方差异成绩保留，不以新结果覆盖。', '', f'采用GPU0–3四个推理副本，配置32局，实测同时在局峰值{timing['actual_game_peak']}局，自身进程峰值{timing['process_peak']}/96（计推理、Python调度、bwrap、dotnet及外层等待）。原每局3进程，直接32局再叠推理服务会超预算；按native／xver分两个Python进程、线程调度共享只读战斗网络，每局仍独占原生宿主。', '', '### 20局先行核对', '', f'20局覆盖五角色及A0／A5／A10全部15格；与原8并发同种子结果，胜负不同{smoke['different_wins']}/20局，胜负或终层不同{smoke['different_win_or_floor']}/20局，完整末局状态不同{smoke['different_results']}/20局。5例首分歧前及该步模型输入与工具一致，首分歧来自模型返回不同动作；逐例证据见divergence-diagnosis.json。温度保持0，按负责人允许个别批处理差异继续，完整状态的5/20差异一并报告。', '', '### 实际并发与墙钟', '']
    section += table(['运行', '推理副本', '配置／实际峰值并发', '胜局／开局', '600局墙钟'], [['原8并发', 8, '8／8', rate(summary['old_win'], 600), f'{summary['original_eight_wall_reconstructed_seconds'] / 60:.2f}分钟（重建）'], ['32并发补测', 4, f'32／{timing['actual_game_peak']}', rate(summary['new_win'], 600), f'{timing['wall_seconds'] / 60:.2f}分钟（直接计时）']])
    section += ['', '32并发墙钟从批次启动到所有profile进程退出直接计时，含profile加载与逐局落盘，不含推理服务冷启动。原8并发未单列批次计时，表中由原600个result.json的mtime与seconds重建，未计批次首尾调度；两者对比为近似吞吐对照。负责人给出的过滤版8并发190分钟另作历史参照，不混作本权重精确计时。', '']
    section += table(['单局seconds分布', '最小／P25／中位／P75／最大'], [['原8并发', summary['old_game_seconds_five']], ['32并发', summary['new_game_seconds_five']]])
    section += ['', f'同600局配对：共同胜{paired['both_win']}/600，仅原8并发胜{paired['old_only']}/600，仅新32并发胜{paired['new_only']}/600，共同负{paired['both_loss']}/600。全量胜负不同{comparison['different_wins']}/600，胜负或终层不同{comparison['different_win_or_floor']}/600，完整末局状态不同{comparison['different_results']}/600。', '', '原权重、原生DLL、老师、提示、工具、temperature=0、每房请求20及15000动作预算不变；新增改动只有调度、profile内只读网络预载及interop线程初始化一次。补测原件／代码／计时与SHA归档见`outputs/training-27b/unified-v2-unfiltered/parallel-eval/`。', '']
    section += [f'全量不同末局状态的{len(diagnostic)}局中，{diagnostic_equal}/{len(diagnostic)}局首个不同模型输出之前及该步的输入／工具均相同（忽略随机工具调用ID）。其余样例独立保留在full600/divergence-diagnosis.json，不自动归因于批处理数值。', '']
    text = '\n'.join(section)
    (OUT / 'report.md').write_text(text)
    before = OUT / 'report-before-parallel.md'
    if not before.exists():
        shutil.copyfile(REPORT, before)
    prefix = before.read_text()
    assert REPORT.read_text() == prefix or REPORT.read_text() == prefix + '\n' + text
    REPORT.write_text(prefix + '\n' + text)
    dump(OUT / 'verification.json', {'status': 'verified', 'cases': 600, 'smoke': 20, 'process_peak': timing['process_peak'], 'original_report_prefix_sha256': hashlib.sha256(before.read_bytes()).hexdigest(), 'report_sha256': hashlib.sha256(REPORT.read_bytes()).hexdigest(), 'model_sha256': '9e0ff345264472f8cd16edcfb696c3e78710cab7e5caab597ab9f4ccbdf4799e'})
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
    (OUT / 'gpu-after.txt').write_text(active or 'GPU计算进程为空，符合释放后的预期。\n')
    stage = OUT / 'publish-stage'
    stage.mkdir(exist_ok=True)
    for name in ['summary.json', 'verification.json', 'protocol.json', 'report.md', 'gpu-after.txt', 'tests.log', 'types.log', 'ruff.log']:
        shutil.copyfile(OUT / name, stage / name)
    shutil.copyfile(REPORT, stage / REPORT.name)
    for folder in ('smoke20', 'full600'):
        shutil.copytree(OUT / folder, stage / folder, dirs_exist_ok=True)
    code = stage / 'code'
    code.mkdir(exist_ok=True)
    for source in [Path(__file__), Path('train/sft/unified_parallel_eval.py'), Path('tests/test_unified_parallel_eval.py'), OUT / 'live/ours/live_game.py', OUT / 'live/ours/live_env.py']:
        shutil.copyfile(source, code / source.name)
    hashes = publish(stage, Path('outputs/training-27b/unified-v2-unfiltered/parallel-eval'))
    dump(OUT / 'publication.json', {'status': 'verified', 'files': len(hashes), 'sha256': hashes})
    print(json.dumps({k: summary[k] for k in ('n', 'new_win', 'configured_concurrency', 'actual_game_peak', 'process_peak', 'wall_minutes')}, ensure_ascii=False))
if __name__ == '__main__':
    main()
