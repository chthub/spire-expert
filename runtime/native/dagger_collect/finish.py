"""复用原三项检查，发布房间索引并生成模型走局的分歧统计。"""
from __future__ import annotations
from release_config import path as release_path
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
ROOT = release_path('NATIVE_ROOT', 'local/native')
os.environ['DAGGER_RUNTIME_ROOT'] = str(ROOT)
sys.path.insert(0, str(ROOT / 'ours/dagger'))
import replay_checkpoint
from runtime.native.dagger.collect import write
from strategic_reference_audit import audit
from strategic_revision7_audit import MARKERS, check_source

def read(path):
    return json.loads(path.read_text())

def ratio(n, d):
    return f'{n}/{d}（{100 * n / d:.2f}%）' if d else '0/0（无样本）'

def main():
    smoke = '--smoke' in sys.argv
    target = BASE / ('smoke-verification' if smoke else 'verification')
    target.mkdir(exist_ok=True)
    jobs = read(BASE / 'jobs.json')[:20] if smoke else read(BASE / 'jobs.json')
    source = target / 'source'
    (source / 'raw').mkdir(parents=True, exist_ok=True)
    finished = [j for j in jobs if (BASE / 'runs' / j['key'] / 'result.json').exists()]
    for job in finished:
        link = source / 'raw' / job['key']
        if not link.exists():
            link.symlink_to(BASE / 'runs' / job['key'], target_is_directory=True)
    write(source / 'source150-panel.json', finished)
    names = check_source(source)
    write(target / 'names.json', names)
    bad_pages = {(row['game'], row['step']) for row in names['errors']}
    data = BASE / ('smoke-data' if smoke else 'data/strategic_dagger_v2model')
    data.mkdir(parents=True, exist_ok=True)
    index = []
    checks_all = []
    unusable = Counter()
    phases = defaultdict(lambda: [0, 0, 0])
    bins = defaultdict(lambda: [0, 0, 0])
    by_prior = defaultdict(lambda: [0, 0, 0])
    results = []
    failures = []
    label_count = 0
    for job in jobs:
        folder = BASE / 'runs' / job['key']
        if not (folder / 'result.json').exists():
            error_path = folder / 'failure.json'
            error = read(error_path).get('error', '执行异常') if error_path.exists() else '执行异常'
            failures.append({'key': job['key'], 'reason': error, 'log': str(folder / 'process.log')})
            continue
        result = read(folder / 'result.json')
        results.append(result)
        if not result.get('terminal') or result.get('stuck'):
            failures.append({'key': job['key'], 'reason': result.get('stop_reason', '未正常结局')})
        for tag in read(folder / 'labels.json'):
            label_count += 1
            if tag.get('net_equal') is not None and tag.get('behavior_executor', 'model') == 'model':
                distance = tag['steps_since_first_divergence']
                bucket = '未分歧' if not tag['prior_divergence'] else '1–5' if distance <= 5 else '6–20' if distance <= 20 else '21–50' if distance <= 50 else '>50'
                for row in [phases[tag['phase']], bins[bucket], by_prior['分歧后' if tag['prior_divergence'] else '分歧前']]:
                    row[0] += int(tag['net_equal'])
                    row[1] += int(tag['string_equal'])
                    row[2] += 1
            sample = folder / 'samples' / f'{tag['point']:04d}' / 'viewer.json'
            if not sample.exists():
                unusable[tag.get('error') or '没有工具标签'] += 1
                continue
            doc = read(sample)
            _counts, errors = audit(doc, str(sample))
            texts = [turn['text'] for room in doc['rooms'] for turn in room['turns']]
            markers = [m for m in (*MARKERS, 'rng_counters', 'run_save', 'next_room_id', 'tok_priv') if any((m in t for t in texts))]
            checks = {'references': not errors, 'card_names': (job['key'], tag['native_step']) not in bad_pages, 'internal_markers': not markers}
            usable = tag['usable'] and all(checks.values())
            reasons = [] if usable else [tag.get('error') or '三项数据检查未通过']
            for reason in reasons:
                unusable[reason] += 1
            key = doc['meta']['key']
            dialogue = Path('runs') / key / 'dialogue.json'
            for i, room in enumerate(doc['rooms']):
                room.update(usable=usable, training_usable=usable, unusable_reasons=reasons, dagger_checks=checks)
                for turn in room['turns']:
                    if turn['role'] == 'assistant':
                        turn['training_usable'] = usable
                if usable:
                    index.append({'key': key, 'dialogue': str(dialogue), 'room_index': i, 'training_usable': True})
            write(data / dialogue, doc)
            checks_all.append({'key': key, 'training_usable': usable, 'checks': checks, 'errors': errors, 'markers': markers})
    (data / 'training-rooms.jsonl').write_text(''.join((json.dumps(row, ensure_ascii=False) + '\n' for row in index)))
    write(target / 'sample-checks.json', checks_all)
    write(target / 'failed-games.json', failures)
    elapsed = read(BASE / ('smoke-complete.json' if smoke else 'formal-complete.json'))['seconds']
    if not smoke:
        elapsed += read(BASE / 'smoke-complete.json')['seconds']
    write(data / 'games.json', [{k: v for k, v in result.items() if k not in {'terminal_state', 'baseline'}} for result in results])
    for evidence in ('seed-isolation.json', 'concurrency-change.json', 'smoke-acceptance.json'):
        if (BASE / evidence).exists():
            shutil.copy2(BASE / evidence, data / evidence)
    summary = {'games': len(results), 'requested': len(jobs), 'usable_rooms': len(index), 'labels': label_count, 'all_three_passed': sum((all(r['checks'].values()) for r in checks_all)), 'checked': len(checks_all), 'usable_checks_passed': sum((r['training_usable'] and all(r['checks'].values()) for r in checks_all)), 'wins': sum((r['win'] for r in results)), 'seconds': elapsed, 'games_per_hour': len(results) * 3600 / elapsed, 'phases': dict(phases), 'bins': dict(bins), 'prior': dict(by_prior), 'unusable': dict(unusable), 'failures': failures}
    write(target / 'summary.json', summary)
    service_status = read(BASE / 'service-status.json')
    write(data / 'inference-provenance.json', {k: service_status[k] for k in ('backend', 'image_id', 'manifest_sha256', 'adapter_sha256', 'devices', 'vllm_flags')})
    write(data / 'manifest.json', {**summary, 'model_adapter': str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2/formal/step-012017'), 'temperature': 0, 'system': '你在打《杀戮尖塔2》，用工具行动。\n每次调用一个工具，读结果再继续。', 'seed_allocation': [27, 27, 27, 27, 27, 27, 26, 53, 53, 53, 53]})
    shutil.copy2(BASE / 'jobs.json', data / 'seeds.json')
    if smoke:
        print(json.dumps(summary, ensure_ascii=False))
        return
    before, after = (by_prior['分歧前'], by_prior['分歧后'])
    lines = [f'可用片段数：{len(index)}。', f'分歧前与分歧后的一致率：净结果 {ratio(before[0], before[2])}／{ratio(after[0], after[2])}；调用 {ratio(before[1], before[2])}／{ratio(after[1], after[2])}。', f'模型整局胜率：{ratio(summary['wins'], len(jobs))}。', f'实测每小时局数：{summary['games_per_hour']:.2f}。', '', '# 第二版模型交互式纠偏数据', '', '纳入模型实际到达状态的老师独立房间标签；不可用片段保留诊断，训练入口仅纳入三项检查通过的片段。', f'共{label_count}个局外停点，生成{len(checks_all)}个房间片段；{label_count - len(checks_all)}个停点未生成片段。{len(index)}个片段进入训练索引，另{label_count - len(index)}个停点保留不可用原因。', '局外由统一训练第二版step-012017决策，温度0；战斗由AlphaDefect执行；老师标签独立推演，不改变实际对局。', '每角色400局。400无法被权重总和15整除，整数分配为A0–A5各27局、A6为26局、A7–A10各53局。', '分歧按净结果首次不同定义；当前首次不同的决策计入分歧前，距第一次分歧为0步；下一决策为分歧后第1步。没有可执行老师标签的点不计一致率分母。', '净结果比较调用后完整原生存档（排除四个计时字段）、全局随机状态和路线计划；调用比较工具名与参数JSON，忽略对象键序，保留列表次序与参数类型。', '', '## 角色×进阶胜率', '', '|角色|进阶|获胜/局数|', '|---|---:|---|']
    for role in ['DEFECT', 'REGENT', 'SILENT', 'IRONCLAD', 'NECROBINDER']:
        for asc in range(11):
            rows = [r for r in results if r['character'] == role and r['ascension'] == asc]
            role_name = {'DEFECT': '故障机器人', 'REGENT': '储君', 'SILENT': '静默猎手', 'IRONCLAD': '铁甲战士', 'NECROBINDER': '亡灵契约师'}[role]
            lines.append(f'|{role_name}|{asc}|{ratio(sum((r['win'] for r in rows)), len(rows))}|')
    for title, table, keys in [('分歧后步数', bins, ['未分歧', '1–5', '6–20', '21–50', '>50']), ('界面类别', phases, sorted(phases))]:
        lines.extend(['', '## ' + title, '', '|类别|净结果一致|调用一致|', '|---|---|---|'])
        for key in keys:
            n, s, d = table[key]
            lines.append(f'|{key}|{ratio(n, d)}|{ratio(s, d)}|')
    lines.extend(['', '## 不可用片段', '', '|原因|数量|', '|---|---:|'])
    lines.extend((f'|{k}|{v}|' for k, v in unusable.items()))
    import numpy as np
    lines.extend(['', '## 吞吐与耗时', '', '|指标|平均|中位数|P25–P75|最小–最大|', '|---|---:|---:|---|---|'])
    for key in ['seconds', 'request_seconds', 'floor', 'model_requests']:
        values = [r[key] for r in results]
        p = np.percentile(values, [0, 25, 50, 75, 100])
        lines.append(f'|{key}|{np.mean(values):.2f}|{p[2]:.2f}|{p[1]:.2f}–{p[3]:.2f}|{p[0]:.2f}–{p[4]:.2f}|')
    lines.append(f'总采集时长：{elapsed / 3600:.3f}小时（20局冒烟与正式采集的运行时间之和）；前段6局并发，第714局完成后增至13局并发；每卡一个TP=1副本，GPU4和5，温度0。')
    lines.append('宝箱标签按原生老师关闭工具菜单时的自动拿取结果，通过完整存档相等寻找等效工具；原生自动结算没有网络选招概率，源概率保留空数组，实际工具执行的网络概率另存。')
    usage = Counter()
    for result in results:
        usage.update(result.get('usage', {}))
    fallback_calls = sum((len(r.get('fallbacks', [])) for r in results))
    fallback_games = sum((bool(r.get('fallbacks')) for r in results))
    lines.append(f'沿用实时评测入口的非法调用处理：兜底执行{fallback_calls}/{label_count}个局外停点，涉及{fallback_games}/{len(results)}局；均单列执行者，不计模型调用一致率分母。')
    lines.append(f'服务端usage：输入{usage['prompt_tokens']} token、输出{usage['completion_tokens']} token；输出吞吐{usage['completion_tokens'] / elapsed:.2f} token/秒。')
    lines.extend([f'\n阵亡或失败：{ratio(len(jobs) - summary['wins'], len(jobs))}；超过10分钟：{ratio(sum((r['seconds'] > 600 for r in results)), len(results))}。', f'三项检查全通过：{summary['all_three_passed']}/{summary['checked']}；可用片段检查通过：{summary['usable_checks_passed']}/{len(index)}。', '', '## 失败局', ''])
    lines.extend((f'- {f['key']}：{f['reason']}' for f in failures))
    if not failures:
        lines.append('失败局0/2000。')
    lines.extend(['', '## 产物', '', '`data/strategic_dagger_v2model/training-rooms.jsonl` 为训练入口。`seeds.json` 保存全部种子；`verification/` 保存逐片段检查、失败局与统计；`decisions/` 保存各点模型调用、老师标签、概率和分歧距离。'])
    report = Path(str(release_path('DAGGER_REPORTS', 'outputs/dagger-reports') / 'DAGGER_V2MODEL.md'))
    report.write_text('\n'.join(lines) + '\n')
    for job in jobs:
        src = BASE / 'runs' / job['key'] / 'labels.json'
        if src.exists():
            dst = data / 'decisions' / (job['key'] + '.json')
            dst.parent.mkdir(exist_ok=True)
            tags = read(src)
            for tag in tags:
                for field in ('compile_audit', 'traceback', 'expected_digest', 'start_digest', 'sample'):
                    tag.pop(field, None)
                if tag.get('behavior_executor') == 'fallback':
                    tag['fallback_call'] = tag.get('model_call')
                    tag['model_call'] = None
                    tag['net_equal'] = None
                    tag['string_equal'] = None
                for field in ('model_call', 'net_equal', 'string_equal'):
                    tag.setdefault(field, None)
                if not tag['prior_divergence'] and tag.get('net_equal') is False:
                    tag['steps_since_first_divergence'] = 0
            write(dst, tags)
            requests = src.parent / 'requests.jsonl'
            if requests.exists():
                import gzip
                with requests.open('rb') as reader, gzip.open(dst.with_suffix('.requests.jsonl.gz'), 'wb') as writer:
                    shutil.copyfileobj(reader, writer)
    shutil.copytree(target, data / 'verification', dirs_exist_ok=True, ignore=shutil.ignore_patterns('source'))
if __name__ == '__main__':
    main()
