"""全量重建片段、三项检查和分歧统计；原始行为日志保持不变。"""
from __future__ import annotations
from release_config import path as release_path
import gzip
import json
import math
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
FIX = BASE / 'fix-rewards'
ROOT = release_path('NATIVE_ROOT', 'local/native')
os.environ['DAGGER_RUNTIME_ROOT'] = str(ROOT)
sys.path.insert(0, str(ROOT / 'ours/dagger'))
import replay_checkpoint as bootstrap
RUNTIME_ROOT = bootstrap.ROOT
from runtime.native.dagger_collect.fix_confidence import apply
from runtime.native.dagger_collect.fix_relabel_control import write
from strategic_reference_audit import audit
from strategic_revision7_audit import MARKERS
DATA = BASE / 'data/strategic_dagger_v2model'
DEVELOPMENT_POINTS = {('v2-DEFECT-A00-R800_2000000', 2), *(('v2-IRONCLAD-A10-R803_2000365', point) for point in (6, 13, 14, 17, 53)), ('v2-SILENT-A00-R802_2000007', 51)}
ROLES = {'DEFECT': '故障机器人', 'REGENT': '储君', 'SILENT': '静默猎手', 'IRONCLAD': '铁甲战士', 'NECROBINDER': '亡灵契约师'}

def read(path):
    return json.loads(path.read_text())

def ratio(n, d):
    return f'{n}/{d}（{100 * n / d:.2f}%）' if d else '0/0（无可比样本）'

def shape(call):
    if not call:
        return '没有标签'
    if call['name'] != '奖励':
        return call['name']
    args = call['arguments']
    count = len(args.get('领取', []))
    leave = args.get('离开', False)
    if not count and leave:
        return '仅离开'
    return f'领取{count}项' + ('并离开' if leave else '，保留奖励页或待选择')

def increment(table, key, tag):
    row = table[key]
    row[0] += int(tag['net_equal'])
    row[1] += int(tag['string_equal'])
    row[2] += 1

def main():
    global DATA
    smoke = '--smoke' in sys.argv
    jobs = read(BASE / 'jobs.json')
    if smoke:
        jobs = [j for j in jobs if (FIX / 'relabeled' / j['key'] / 'complete.json').exists() and read(FIX / 'relabeled' / j['key'] / 'complete.json')['compiler_revision'] == 5][:20]
        DATA = FIX / 'smoke-data'
    else:
        assert len(jobs) == 2000
        assert (FIX / 'relabel-complete.json').exists()
        assert (FIX / 'potion-repair-complete.json').exists()
    assert jobs, '尚未有当前版本完整重标的对局'
    names = read(FIX / 'names.json')
    bad_pages = {(r['game'], r['step']) for r in names['errors']}
    checks = []
    index = []
    results = []
    differences = []
    unusable = Counter()
    phase_counts = Counter()
    phases = defaultdict(lambda: [0, 0, 0])
    bins = defaultdict(lambda: [0, 0, 0])
    prior = defaultdict(lambda: [0, 0, 0])
    verified_prior = defaultdict(lambda: [0, 0, 0])
    rewards = {k: Counter() for k in ('old_teacher', 'new_teacher', 'model')}
    reward_equal = {k: [0, 0] for k in ('old', 'new')}
    labels_total = 0
    relabelled = 0
    fallbacks = 0
    replay_count_bad = 0
    text_bad = 0
    no_labels = 0
    requests = 0
    old_archive = BASE / 'data/strategic_dagger_v2model-rewards-single-step'
    if not old_archive.exists():
        old_archive = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_dagger_v2model-rewards-single-step'))
    DATA.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        raw = BASE / 'runs' / job['key']
        folder = FIX / 'relabeled' / job['key']
        complete = read(folder / 'complete.json')
        assert complete['compiler_revision'] == 5 and complete['context_revision'] == 3
        assert not complete.get('unknown_errors'), (job['key'], complete['unknown_errors'])
        result = read(raw / 'result.json')
        assert result['terminal'] and (not result.get('stuck'))
        results.append(result)
        tags = read(folder / 'labels.json')
        original = read(raw / 'labels.json')
        assert len(tags) == len(original)
        old_first = next((t['point'] for t in original if t.get('net_equal') is False), None)
        first = None
        for tag, old in zip(tags, original, strict=True):
            labels_total += 1
            phase_counts[tag['phase']] += 1
            assert tag['relabel_revision'] == 5 and tag['context_revision'] == 3
            fallback = old.get('behavior_executor') == 'fallback'
            fallbacks += fallback
            requests += not fallback
            tag['prior_divergence'] = first is not None
            tag['steps_since_first_divergence'] = None if first is None else tag['point'] - first
            behavior = tag.get('behavior_net_equal', tag.get('net_equal'))
            if first is None and behavior is False:
                first = tag['point']
                tag['steps_since_first_divergence'] = 0
            replay_count_bad += tag.get('model_execution_count_equal') is False
            text_bad += tag.get('model_result_text_equal') is False
            if tag['phase'] in {'rewards', 'card_reward'}:
                assert tag.get('reward_relabelled') is True
                relabelled += 1
                rewards['old_teacher'][shape(old.get('label'))] += 1
                rewards['new_teacher'][shape(tag.get('label'))] += 1
                if not fallback:
                    rewards['model'][shape(old.get('model_call'))] += 1
                    for name, value in [('old', old.get('net_equal')), ('new', tag.get('net_equal'))]:
                        if value is not None:
                            reward_equal[name][0] += int(value)
                            reward_equal[name][1] += 1
            if not fallback and tag.get('net_equal') is not None:
                distance = tag['steps_since_first_divergence']
                bucket = '未分歧' if not tag['prior_divergence'] else '1–5' if distance <= 5 else '6–20' if distance <= 20 else '21–50' if distance <= 50 else '>50'
                for table, key in [(phases, tag['phase']), (bins, bucket), (prior, '分歧后' if tag['prior_divergence'] else '分歧前')]:
                    increment(table, key, tag)
            sample = folder / 'samples' / f'{tag['point']:04d}' / 'viewer.json'
            if not sample.exists():
                no_labels += 1
                unusable[tag.get('error') or '没有可执行标签'] += 1
                continue
            assert tag.get('initial_visible_page_equal') is True
            doc = read(sample)
            _, errors = audit(doc, str(sample))
            texts = [turn['text'] for room in doc['rooms'] for turn in room['turns']]
            markers = [m for m in (*MARKERS, 'rng_counters', 'run_save', 'next_room_id', 'tok_priv') if any((m in text for text in texts))]
            passed = {'references': not errors, 'card_names': (job['key'], tag['native_step']) not in bad_pages, 'internal_markers': not markers}
            usable = bool(tag['usable']) and all(passed.values())
            if usable and (not fallback) and (tag.get('net_equal') is not None):
                increment(verified_prior, '分歧后' if tag['prior_divergence'] else '分歧前', tag)
            reasons = [] if usable else [tag.get('error') or '三项检查未通过']
            unusable.update(reasons)
            apply(doc, tag)
            development = (job['key'], tag['point']) in DEVELOPMENT_POINTS
            training = usable and (not development)
            for room in doc['rooms']:
                room.update(usable=usable, training_usable=training, unusable_reasons=reasons, dagger_checks=passed, training_exclusion='开发回归检查点' if development else None)
                for turn in room['turns']:
                    if turn['role'] == 'assistant':
                        turn['training_usable'] = training
                        for value in turn.get('selected_probabilities', []):
                            assert math.isfinite(value) and 0 <= value <= 1
            doc['meta'].update(dagger_rewards_version='full-v1', teacher_compiler_revision=5, context_revision=3, prior_divergence=tag['prior_divergence'], steps_since_first_divergence=tag['steps_since_first_divergence'])
            key = doc['meta']['key']
            dialogue = Path('runs') / key / 'dialogue.json'
            write(DATA / dialogue, doc)
            for i, _room in enumerate(doc['rooms']):
                if training:
                    index.append({'key': key, 'dialogue': str(dialogue), 'room_index': i, 'training_usable': True})
            checks.append({'key': key, 'training_usable': training, 'development_checkpoint': development, 'checks': passed, 'errors': errors, 'markers': markers})
            tag['usable'] = usable
            tag['checks'] = passed
        differences.append({'key': job['key'], 'old_first_divergence': old_first, 'first_divergence': first, 'changed': first != old_first})
        public = []
        for tag in tags:
            value = dict(tag)
            for field in ('compile_audit', 'traceback', 'fix_traceback', 'expected_digest', 'start_digest', 'sample', 'model_replayed_result'):
                value.pop(field, None)
            public.append(value)
        write(DATA / 'decisions' / f'{job['key']}.json', public)
        compressed = old_archive / 'decisions' / f'{job['key']}.requests.jsonl.gz'
        dst = DATA / 'decisions' / compressed.name
        if compressed.exists():
            shutil.copyfile(compressed, dst)
        else:
            with (raw / 'requests.jsonl').open('rb') as reader, gzip.open(dst, 'wb') as writer:
                shutil.copyfileobj(reader, writer)
    if not smoke:
        assert labels_total == 104084 and requests == 104068 and (fallbacks == 16)
    assert replay_count_bad == 0 and text_bad == 0, (replay_count_bad, text_bad)
    assert relabelled == phase_counts['rewards'] + phase_counts['card_reward']
    (DATA / 'training-rooms.jsonl').write_text(''.join((json.dumps(r, ensure_ascii=False) + '\n' for r in index)))
    elapsed = read(BASE / 'formal-complete.json')['seconds'] + read(BASE / 'smoke-complete.json')['seconds']
    summary = {'development_checkpoints': sum((c.get('development_checkpoint', False) for c in checks)), 'version': 'strategic_dagger_v2model_rewards_full_v1', 'teacher_compiler_revision': 5, 'games': len(results), 'wins': sum((r['win'] for r in results)), 'labels': labels_total, 'relabelled_rewards': relabelled, 'samples': len(checks), 'usable_rooms': len(index), 'missing_samples': no_labels, 'all_three_passed': sum((all(c['checks'].values()) for c in checks)), 'usable_checks_passed': sum((c['training_usable'] and all(c['checks'].values()) for c in checks)), 'model_requests': requests, 'fallback_points': fallbacks, 'original_seconds': elapsed, 'original_games_per_hour': len(results) * 3600 / elapsed, 'phases': dict(phases), 'bins': dict(bins), 'prior': dict(prior), 'verified_prior': dict(verified_prior), 'unusable': dict(unusable), 'reward_shapes': {k: dict(v) for k, v in rewards.items()}, 'reward_net_equal': reward_equal, 'first_divergence_changed': sum((r['changed'] for r in differences)), 'model_replay_count_mismatches': replay_count_bad, 'model_result_text_mismatches': text_bad}
    if smoke:
        write(FIX / 'smoke-summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False))
        return
    write(FIX / 'summary.json', summary)
    write(FIX / 'sample-checks.json', checks)
    write(FIX / 'first-divergences.json', differences)
    write(DATA / 'games.json', [{k: v for k, v in r.items() if k not in {'terminal_state', 'baseline'}} for r in results])
    verification = DATA / 'verification'
    verification.mkdir(exist_ok=True)
    for name in ['names.json', 'summary.json', 'sample-checks.json', 'first-divergences.json', 'validation-summary.json', 'validation-selected.json', 'validation-selection-ids.json', 'relabel-complete.json', 'relabel-progress.json', 'potion-repair-complete.json']:
        shutil.copyfile(FIX / name, verification / name)
    for name in ['inference-provenance.json', 'seed-isolation.json', 'concurrency-change.json', 'smoke-acceptance.json']:
        if (old_archive / name).exists():
            shutil.copyfile(old_archive / name, DATA / name)
    shutil.copyfile(BASE / 'jobs.json', DATA / 'seeds.json')
    write(DATA / 'manifest.json', {**summary, 'training_ready': True, 'behavior_archive': 'strategic_dagger_v2model-rewards-single-step', 'model_adapter': str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2/formal/step-012017'), 'temperature': 0, 'source_probability_scope': 'native decision probabilities; automatic actions omitted; compiled scores stored separately'})
    report(summary, results, differences, read(FIX / 'validation-summary.json'))
    write(FIX / 'build-complete.json', summary)

def distribution(values):
    if not values:
        return {'n': 0}
    values = sorted(values)

    def percentile(fraction):
        position = (len(values) - 1) * fraction
        low = math.floor(position)
        high = math.ceil(position)
        return values[low] + (values[high] - values[low]) * (position - low)
    return {'n': len(values), 'mean': sum(values) / len(values), 'p25': percentile(0.25), 'median': percentile(0.5), 'p75': percentile(0.75), 'max': values[-1]}

def report(summary, results, differences, validation):
    before = summary['prior']['分歧前']
    after = summary['prior']['分歧后']
    lines = [f'可用片段数：{summary['usable_rooms']}。', f'分歧前与分歧后的一致率：净结果 {ratio(before[0], before[2])}／{ratio(after[0], after[2])}；调用 {ratio(before[1], before[2])}／{ratio(after[1], after[2])}。', f'模型整局胜率：{ratio(summary['wins'], summary['games'])}。', f'实测每小时局数：{summary['original_games_per_hour']:.2f}。', '', '# 第二版模型交互式纠偏数据：完整奖励标签', '', f'纳入模型实际到达状态的独立老师片段；仅training_usable=true的{summary['usable_rooms']}个片段进入训练索引，未纳入留出验收样本、开发回归检查点与不可用片段。', f'原始2,000局不重跑，实际动作、请求、胜负与采集耗时保持不变；{summary['relabelled_rewards']}个奖励及卡牌奖励停点重新推演，全部{summary['labels']}个停点重新构建标签样本和净结果比较。', f'生成{summary['samples']}个片段，{summary['missing_samples']}个停点没有片段。模型请求{summary['model_requests']}次；16个兜底停点单列，不进入模型一致率分母。', '当前首次净分歧的决策计入分歧前，距离记0；下一决策为分歧后第1步。所有后续标记与距离均从新标签重算。', '净结果比较完整原生存档（排除四个计时字段）、全局随机状态和剩余路线及已走路线；调用JSON忽略对象键序，保留列表顺序、显式默认参数和数值类型。', '', '## 修复与留出验收', '', f'固定同一批500个奖励屏，修复前调用一致{validation['rewards']['old_equal']}/500，修复后{validation['rewards']['equal']}/500；同源完整状态与随机流对拍500/500通过。原始检查点逐条留存，验收种子按既有SHA256(seed)%20==0规则留出，未并入新训练数据。', '旧程序完整重放原生奖励过程后只导出首个工具调用；旧self_tool_equal复用了原生动作一致布尔值，未核对发布示范的工具参数。新编译器直接构造整屏净调用，并恢复原生自动领取遗物在网络决策前已发生的状态；未知信息与替代选项保留实际停点。', '', '|界面|调用逐字一致|工具名及参数字段形式一致|', '|---|---:|---:|']
    for phase, row in validation.items():
        lines.append(f'|{phase}|{row['equal']}/{row['n']}|{row['shape_equal']}/{row['n']}|')
    lines.extend(['', '## 奖励重标前后', '', '|版本|净结果一致|', '|---|---:|'])
    for label, key in [('旧单步', 'old'), ('完整奖励', 'new')]:
        n, d = summary['reward_net_equal'][key]
        lines.append(f'|{label}|{ratio(n, d)}|')
    shapes = summary['reward_shapes']
    lines.extend(['', '|调用形状|旧老师|新老师|实际模型|', '|---|---:|---:|---:|'])
    for key in sorted(set().union(*[set(v) for v in shapes.values()])):
        lines.append('|' + key + '|' + '|'.join((str(shapes[k].get(key, 0)) for k in ('old_teacher', 'new_teacher', 'model'))) + '|')
    lines.extend(['', '## 首次分歧与距离', '', f'首次分歧位置改变{summary['first_divergence_changed']}/{summary['games']}局；逐局新旧位置见verification/first-divergences.json。'])
    lines.extend(['', '|首次分歧位置（0起）|有分歧局数|平均|P25|中位|P75|最大|', '|---|---:|---:|---:|---:|---:|---:|'])
    for label, field in [('旧单步', 'old_first_divergence'), ('完整奖励', 'first_divergence')]:
        values = distribution([row[field] for row in differences if row[field] is not None])
        if values['n']:
            lines.append('|' + label + '|' + str(values['n']) + '|' + '|'.join((f'{values[key]:.2f}' for key in ('mean', 'p25', 'median', 'p75', 'max'))) + '|')
    comparable = [row for row in differences if row['first_divergence'] is not None and row['old_first_divergence'] is not None]
    later = sum((row['first_divergence'] > row['old_first_divergence'] for row in comparable))
    lines.append(f'首次分歧后移{later}/{len(comparable)}局；完整奖励版本全程无已确认净分歧{sum((row['first_divergence'] is None for row in differences))}/{summary['games']}局。')
    for title, table in [('分歧后步数', summary['bins']), ('界面类别', summary['phases']), ('通过源对拍及数据检查的片段', summary['verified_prior'])]:
        lines.extend(['', '## ' + title, '', '|类别|净结果一致|调用一致|', '|---|---:|---:|'])
        for key, (n, s, d) in table.items():
            lines.append(f'|{key}|{ratio(n, d)}|{ratio(s, d)}|')
    lines.extend(['', '## 角色×进阶胜率', '', '|角色|进阶|获胜/局数|', '|---|---:|---:|'])
    for role, name in ROLES.items():
        for asc in range(11):
            rows = [r for r in results if r['character'] == role and r['ascension'] == asc]
            lines.append(f'|{name}|{asc}|{ratio(sum((r['win'] for r in rows)), len(rows))}|')
    lines.extend(['', '## 检查与不可用片段', '', f'三项检查全通过{summary['all_three_passed']}/{summary['samples']}；入训练索引片段全通过{summary['usable_checks_passed']}/{summary['usable_rooms']}。实际模型工具结果全文回放不一致{summary['model_result_text_mismatches']}/{summary['model_requests'] + summary['fallback_points']}。', f'开发回归检查点共{summary['development_checkpoints']}个，仅用于回归核对、不进入训练索引；其可执行标签仍参加一致率统计。', '不可用标签保留诊断；主一致率统计可执行老师调用，严格通过源对拍及数据检查的统计另表列出。', '', '|原因|数量|', '|---|---:|'])
    lines.extend((f'|{reason}|{count}|' for reason, count in summary['unusable'].items()))
    lines.extend(['', '## 概率、资源与产物', '', 'selected_probabilities保存对应源网络决策概率；自动领取不补概率，工具界面实际候选评分另存compiled_probabilities。完整源动作与概率保存在decisions/。', '本次CPU离线处理，15路起按半小时吞吐和负载调整，最多21路；原始采集的GPU吞吐与本次重标耗时分开记录，详见verification/relabel-complete.json。', '`data/strategic_dagger_v2model/training-rooms.jsonl`为新训练入口；旧数据与旧报告改名保留为*-rewards-single-step，其旧一致率不再使用。'])
    Path(str(release_path('DAGGER_REPORTS', 'outputs/dagger-reports') / 'DAGGER_V2MODEL.md')).write_text('\n'.join(lines) + '\n')
if __name__ == '__main__':
    main()
