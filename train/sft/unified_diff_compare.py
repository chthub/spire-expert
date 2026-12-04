"""四方同600开局行为、同21,488调用净结果对照；保留验收报告原前缀。"""
from release_config import path as release_path
import collections
import csv
import gzip
import hashlib
import shutil
from pathlib import Path
from train.sft.checkpoint_publish import publish
from train.sft.unified_diff_batch import LOCAL, V2
from train.sft.unified_diff_extract import lines, load
from train.sft.unified_diff_report import PAGE_LABELS
from train.sft.unified_report import ROLES
from train.sft.unified_v2_protocol import dump
from train.sft.unified_v2_report import five, rate, table
NAMES = {'teacher': '老师', 'v1': '第一版', 'v2': '过滤版step-012017', 'unfiltered': '第 2.5 版'}
BUCKETS = ('<0.5', '0.5–0.8', '0.8–0.95', '>0.95', '无原生采样概率')
HP = ('<30%', '30–50%', '50–70%', '>70%')

def net_rows(variant):
    root = LOCAL / variant / 'analysis'
    rows = list(lines(root / 'holdout.jsonl'))
    for row in rows:
        if row.get('engine_candidate') and (not row['equivalent']):
            proof = load(root / 'engine-equivalence-v2' / (hashlib.sha256(row['id'].encode()).hexdigest() + '.json'))
            assert proof['validated'] and proof['entry_tools_mode']
            if int(row['id'].rsplit('/', 1)[-1]) > 1:
                assert proof['history_replayed'] == 2
            if proof['equivalent']:
                row.update(equivalent=True, equivalence_proof='原生双分支回放')
    return rows

def holdout_group(rows, jobs, label):
    if label == '全部':
        return rows
    cells = {(j['character'], j['ascension']) for j in jobs}
    return [r for r in rows if (r['role'], r['ascension']) in cells]

def metric(rows, games, name):
    if name == '可负担移除时实际移除':
        selected = [r for r in rows if r['kind'] == 'shop' and r['can_remove']]
        return (sum((r['removed'] for r in selected)), len(selected), None)
    if name in ('每局移除次数', '每局买牌次数', '每局买遗物次数'):
        category = {'每局移除次数': 'REMOVAL', '每局买牌次数': 'CARD', '每局买遗物次数': 'RELIC'}[name]
        counter = collections.Counter((r['key'] for r in rows if r['kind'] == 'purchase' and r['category'] == category))
        values = [counter[j['key']] for j in games]
        return (sum(values), len(games), five(values))
    if name == '选牌奖励跳过':
        selected = [r for r in rows if r['kind'] == 'card_reward']
        return (sum((r['skip'] for r in selected)), len(selected), None)
    if name.startswith('休息/'):
        bucket = name.split('/', 1)[1]
        selected = [r for r in rows if r['kind'] == 'camp' and r['hp_bucket'] == bucket]
        return (sum((r['decision'] == '休息' for r in selected)), len(selected), None)
    raise ValueError(name)

def value(stat):
    k, n, distribution = stat
    if not n:
        return '无该类样本（0次）'
    if distribution is None:
        return rate(k, n)
    return f'{k}/{n}局={k / n:.3f}次/局；' + ' / '.join((f'{v:.2f}' for v in distribution))

def archive(stage):
    for variant in ('v1', 'v2', 'unfiltered'):
        source = LOCAL / variant / 'analysis'
        target = stage / 'derived' / variant
        target.mkdir(parents=True, exist_ok=True)
        for path in source.glob('*.json.gz'):
            shutil.copyfile(path, target / path.name)
        for name in ('holdout.jsonl', 'live-metrics.jsonl'):
            with (source / name).open('rb') as reader, gzip.GzipFile(filename=target / (name + '.gz'), mode='wb', compresslevel=1) as writer:
                shutil.copyfileobj(reader, writer)
        for name in ('first-divergence.json', 'a10-lost-bosses.json', 'verification.json'):
            shutil.copyfile(source / name, target / name)
        for proof in (source / 'engine-equivalence-v2').glob('*.json'):
            dest = target / 'engine-equivalence-v2' / proof.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(proof, dest)
        for side in ('teacher', 'model'):
            for proof in (source / 'replay-v2' / side).glob('*/potion-audit.json'):
                dest = target / 'replay-v2' / side / proof.parent.name / proof.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(proof, dest)

def main():
    for variant in ('v1', 'v2', 'unfiltered'):
        assert load(LOCAL / variant / 'analysis/verification.json')['status'] == 'verified'
    jobs = load(V2 / 'live-jobs.json')
    records = {}
    first = {}
    hold = {}
    for variant in ('v1', 'v2', 'unfiltered'):
        root = LOCAL / variant / 'analysis'
        raw = list(lines(root / 'live-metrics.jsonl'))
        teacher = [r for r in raw if r['side'] == 'teacher']
        if 'teacher' not in records:
            records['teacher'] = teacher
        else:
            assert records['teacher'] == teacher, '三版老师轨迹指标不一致'
        records[variant] = [r for r in raw if r['side'] == 'model']
        first[variant] = load(root / 'first-divergence.json')
        hold[variant] = net_rows(variant)
    reference = {r['id']: r['probability_bucket'] for r in hold['v1']}
    assert len(reference) == 21488
    for rows in hold.values():
        assert {r['id']: r['probability_bucket'] for r in rows} == reference
    assert sum((r['strict'] for r in hold['v1'])) == 13439 and sum((r['equivalent'] for r in hold['v1'])) == 13817
    assert sum((r['strict'] for r in hold['v2'])) == 15312
    high = [r for r in hold['v1'] if r['probability_bucket'] == '>0.95']
    assert len(high) == 4653 and sum((r['strict'] for r in high)) == 4040
    assert set(reference.values()) <= set(BUCKETS)
    subsets = [('全部', jobs)] + [(f'A{a}', [j for j in jobs if j['ascension'] == a]) for a in (0, 5, 10)]
    subsets += [(f'{ROLES[r]}/A{a}', [j for j in jobs if j['character'] == r and j['ascension'] == a]) for r in ROLES for a in (0, 5, 10)]
    out = ['## 决策差异', '', '包括老师、第一版、过滤版末步与第 2.5 版的同600开局，以及同21,488次留出调用；奖励跳过沿用第一版的卡牌奖励口径，包括未打开选牌页便离开，不含金币或药水奖励。每个角色×进阶格40局，进阶档各200局。行为按各自实际轨迹统计，存活时间会改变机会数；“靠近”仅指与老师的统计距离缩小。', '', '### 商店、奖励与篝火', '', '次数分布依次为最小／P25／中位／P75／最大，包含该组全部开局中的零次局。移除、买牌与买遗物次数仅计商店实际执行；某血量桶没有篝火机会时明确记0次。移除比例的分母为入店时可以买得起且仍可用的移除机会；每局次数的分母为该组开局数。', '']
    names = ['可负担移除时实际移除', '每局移除次数', '每局买牌次数', '每局买遗物次数', '选牌奖励跳过'] + [f'休息/{b}' for b in HP]
    stats = []
    changes = []
    for label, group in subsets:
        keys = {j['key'] for j in group}
        selected = {v: [r for r in rows if r['key'] in keys] for v, rows in records.items()}
        rows = []
        for name in names:
            values = {v: metric(rows, group, name) for v, rows in selected.items()}
            rows.append([name, *[value(values[v]) for v in NAMES]])
            for v, (k, n, distribution) in values.items():
                stats.append({'group': label, 'metric': name, 'variant': v, 'numerator': int(k), 'denominator': n, 'five': distribution})
            tk, tn, _ = values['teacher']
            ak, an, _ = values['v1']
            bk, bn, _ = values['v2']
            if tn and an and bn:
                before = abs(ak / an - tk / tn)
                after = abs(bk / bn - tk / tn)
                direction = '靠近' if after < before - 1e-12 else ('数值不变' if abs(ak / an - bk / bn) < 1e-12 else '距离不变') if abs(after - before) < 1e-12 else '远离'
                ck, cn, _ = values['unfiltered']
                if cn:
                    latest = abs(ck / cn - tk / tn)
                    latest_direction = '靠近' if latest < after - 1e-12 else ('数值不变' if abs(bk / bn - ck / cn) < 1e-12 else '距离不变') if abs(latest - after) < 1e-12 else '远离'
                    latest_text = f'{after:.6f} → {latest:.6f}'
                else:
                    latest_direction = latest_text = '无该类样本（0次）'
                changes.append([label, name, value(values['teacher']), value(values['v1']), value(values['v2']), value(values['unfiltered']), f'{before:.6f} → {after:.6f}', direction, latest_text, latest_direction])
        out += [f'#### {label}', ''] + table(['指标', *NAMES.values()], rows)
    out += ['### 首次分歧所在界面', '', '同公开局面可对照的首次分歧按界面统计；自动结算导致原始公开状态未对齐的样例另列，不混作同局面策略分歧。所有分布均保留该组全部开局为分母。此分布说明分歧出现在哪里，不用单页次数下降判定向老师接近。', '']
    out += table(['版本', '同公开状态可对照', '自动奖励流程未对齐'], [[NAMES[v], rate(sum((r['strict_same_state'] for r in rows)), len(rows)), rate(sum((not r['strict_same_state'] for r in rows)), len(rows))] for v, rows in first.items()])
    for label, group in subsets:
        keys = {j['key'] for j in group}
        counts = {v: collections.Counter((r['page'] if r['strict_same_state'] else 'REWARDS_UNALIGNED' for r in rows if r['key'] in keys)) for v, rows in first.items()}
        pages = sorted(set().union(*(set(c) for c in counts.values())))
        out += [f'#### {label}', ''] + table(['界面', '老师（自身）', *[NAMES[v] for v in first]], [['奖励页（自动结算状态未对齐）' if p == 'REWARDS_UNALIGNED' else PAGE_LABELS.get(p, p), '基准', *[rate(c[p], len(group)) for c in counts.values()]] for p in pages])
    out += ['### 留出调用：净结果与老师置信度', '', '净结果只接受既有规范化规则或原生同前缀双分支证明；括号内同时保留严格工具调用一致数。置信度为老师所选动作联合概率，无原生概率单列。总表包含全11进阶的21,488调用；下面进阶／角色分表只列与600开局相同的A0／A5／A10，相应子表不覆盖总表的其它进阶。', '']
    agreement = []
    for label, group in subsets:
        selected = {v: holdout_group(rows, group, label) for v, rows in hold.items()}
        if label == '全部':
            assert all((len(rows) == 21488 for rows in selected.values()))
        rows = []
        for bucket in ('全部', *BUCKETS):
            groups = {v: [r for r in group if bucket == '全部' or r['probability_bucket'] == bucket] for v, group in selected.items()}
            n = len(groups['v1'])
            assert all((len(g) == n for g in groups.values()))
            rows.append([bucket, n, '基准', *[f'{rate(sum((r['equivalent'] for r in g)), len(g))}（严格{sum((r['strict'] for r in g))}/{len(g)}）' if g else '无该类样本（0次）' for g in groups.values()]])
            for v, g in groups.items():
                agreement.append({'group': label, 'bucket': bucket, 'variant': v, 'n': n, 'strict': sum((r['strict'] for r in g)), 'net': sum((r['equivalent'] for r in g))})
        out += [f'#### {label}', ''] + table(['老师联合概率', '调用数', *NAMES.values()], rows)
    out += ['### 过滤版对第一版：哪些向老师靠近、哪些不变', '', '比较同一统计指标与老师的绝对距离；比例使用各自实际机会分母，次数使用同组开局分母。首次分歧分布的实际变化见上表。', ''] + table(['分组', '指标', '老师', '第一版', '过滤版', '第 2.5 版', '绝对距离：第一版 → 过滤版', '过滤版方向', '绝对距离：过滤版 → 第 2.5 版', '第 2.5 版方向'], changes)
    for v in ('v1', 'v2', 'unfiltered'):
        rows = hold[v]
        out.append(f'- {NAMES[v]}：净结果{rate(sum((r['equivalent'] for r in rows)), len(rows))}；严格{rate(sum((r['strict'] for r in rows)), len(rows))}。')
    for older, newer in (('v1', 'v2'), ('v2', 'unfiltered')):
        parts = []
        for field, label in (('equivalent', '净结果'), ('strict', '严格')):
            delta = sum((r[field] for r in hold[newer])) - sum((r[field] for r in hold[older]))
            direction = '靠近老师' if delta > 0 else '数值不变' if delta == 0 else '远离老师'
            parts.append(f'{label}一致数{delta:+d}/21488（{direction}）')
        out.append(f'- {NAMES[newer]}相对{NAMES[older]}：' + '；'.join(parts) + '。')
    out += ['', '### 原件与核对', '', '只在自动／显式领取遗物后的公开状态、地图和候选完全相同时对齐该步，保留原动作与automatic_equivalences记录，未据此改示范标签。原始状态未对齐样例保留证据单列；整局原生动作逐步回放覆盖老师600局及三个模型各600局；老师重复轨迹只回放一次后复用。派生原件、分桶与统计核对见 `outputs/training-27b/unified-decision-v2/`。初期5个worker各带bwrap与dotnet，含等待shell曾测20进程，超过16上限；已仅暂停自身CPU任务并改为3个worker，进程计数另附复核，不影响原件与回放核对。', '']
    stage = LOCAL / 'delivery'
    stage.mkdir(exist_ok=True)
    section = '\n'.join(out)
    previous_section = (stage / '决策差异.md').read_bytes() if (stage / '决策差异.md').exists() else None
    precheck = LOCAL / 'three-way-precheck.json'
    if precheck.exists():
        expected = load(precheck)
        assert expected['not_unfiltered_model_results'] and expected['teacher_metrics_identical']
        for v, result in expected['agreement'].items():
            assert result == {'n': len(hold[v]), 'strict': sum((r['strict'] for r in hold[v])), 'net': sum((r['equivalent'] for r in hold[v]))}
        indexed = {(r['group'], r['metric'], r['variant']): r for r in stats}
        for item in expected['behavior']:
            for v, values in item['values'].items():
                actual = indexed[item['group'], item['metric'], v]
                assert [actual['numerator'], actual['denominator'], actual['five']] == values
        shutil.copyfile(precheck, stage / precheck.name)
    (stage / '决策差异.md').write_text(section)
    dump(stage / 'behavior.json', stats)
    dump(stage / 'agreement.json', agreement)
    with (stage / 'changes.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['分组', '指标', '老师', '第一版', '过滤版', '第 2.5 版', '过滤版绝对距离变化', '过滤版方向', '第 2.5 版绝对距离变化', '第 2.5 版方向'])
        writer.writerows(changes)
    report = Path('log/27B统一训练_第二版.md')
    before = LOCAL / 'filtered-report-before.md'
    if not before.exists():
        shutil.copyfile(report, before)
    prefix = before.read_bytes()
    current = report.read_bytes()
    if not current.startswith(prefix):
        raise ValueError('过滤版已验收报告原前缀变化，禁止覆写')
    staged_report = stage / report.name
    if previous_section is not None and current == prefix + b'\n' + previous_section:
        payload = prefix + b'\n' + section.encode()
    else:
        payload = current if current.endswith(section.encode()) else current + b'\n' + section.encode()
    staged_report.write_bytes(payload)
    shutil.copyfile(staged_report, report)
    assert report.read_bytes()[:len(prefix)] == prefix
    new_report = Path('log/27B统一训练_第2.5版.md')
    marker = '\n## 四方决策差异\n'
    new_text = new_report.read_text()
    if marker not in new_text:
        new_text += marker + '\n商店、奖励、篝火、首次分歧和净结果置信度分桶，见[同600开局的四方决策差异](27B统一训练_第二版.md#决策差异)。派生原件与SHA读回记录保存在 `outputs/training-27b/unified-decision-v2/`。\n'
    staged_new = stage / new_report.name
    staged_new.write_text(new_text)
    shutil.copyfile(staged_new, new_report)
    for path in (report, new_report):
        shutil.copyfile(path, stage / path.name)
    dump(stage / 'verification.json', {'status': 'verified', 'cases': 600, 'models': 3, 'teacher_replay_reused': True, 'holdout': 21488, 'original_report_prefix_sha256': hashlib.sha256(prefix).hexdigest(), 'original_report_prefix_bytes': len(prefix), 'new_filtered_report_sha256': hashlib.sha256(report.read_bytes()).hexdigest(), 'unfiltered_report_sha256': hashlib.sha256(Path('log/27B统一训练_第2.5版.md').read_bytes()).hexdigest()})
    coverage = {v: {'same_state': sum((r['strict_same_state'] for r in rows)), 'automatic_reward_unaligned': sum((not r['strict_same_state'] for r in rows)), 'n': len(rows)} for v, rows in first.items()}
    dump(stage / 'first-divergence-coverage.json', coverage)
    code = stage / 'code'
    code.mkdir(exist_ok=True)
    for source in Path('train/sft').glob('unified_diff_*.py'):
        shutil.copyfile(source, code / source.name)
    shutil.copyfile(Path('tests/test_unified_diff_compare.py'), code / 'test_unified_diff_compare.py')
    dump(stage / 'source-references.json', {'v1_model': str(V2 / 'eval/v1/live'), 'filtered_model': str(V2 / 'eval/final/live'), 'unfiltered_model': str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2-unfiltered/eval/final/live'), 'teacher': str(V2 / 'live/out/baseline'), 'manifest': str(V2 / 'live-jobs.json'), 'executed_stages': ['extract', 'holdout', 'engine', 'replay', 'live', 'batch', 'compare'], 'final_workers': 3, 'initial_workers': 5, 'initial_observed_processes_including_waiter': 20, 'cpu_only': True})
    for name in ('process-before-worker-reduction.json', 'process-worker-reduction-stopped.json', 'process-budget-final.json'):
        source = LOCAL / name
        if source.exists():
            shutil.copyfile(source, stage / name)
    archive(stage)
    hashes = publish(stage, Path('outputs/training-27b/unified-decision-v2'))
    dump(LOCAL / 'publication.json', {'status': 'verified', 'files': len(hashes), 'sha256': hashes})
if __name__ == '__main__':
    main()
