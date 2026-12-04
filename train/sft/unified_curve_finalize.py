"""曲线齐全后发布新报告版本；训练数据、权重及旧版报告归档不改。"""
from release_config import path as release_path
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from train.sft.checkpoint_publish import publish
from train.sft.combat_27b_data import digest
from train.sft.unified_curve_protocol import LOCAL, PUBLISH, V1, V2, dump, load
from train.sft.unified_curve_report import version_label
from train.sft.unified_data import lines
from train.sft.unified_report import rate
from train.sft.unified_v2_protocol import REPORT

def gap(model, start, teacher):
    if teacher <= start:
        raise ValueError('老师与起点差距非正，不能计算弥合比例')
    return rate(model - start, teacher - start)

def verify_subset_files(root: Path, models: list[dict[str, Any]]) -> dict[str, Any]:
    protocol = load(root / 'protocol.json')
    hashes = {'targets_sha256': digest(root / 'targets.jsonl'), 'combat_sha256': digest(root / 'combat-100.json')}
    if any((protocol[key] != value for key, value in hashes.items())):
        raise ValueError('冻结清单SHA变化')
    with (root / 'targets.jsonl').open() as stream:
        targets = [json.loads(line) for line in stream if line.strip()]
    expected = {(r['task'], r['id']) for r in targets}
    if len(expected) != len(targets):
        raise ValueError('冻结离线ID重复')
    jobs = {j['id']: j for j in load(root / 'combat-100.json')}
    checks = {}
    for ident in ['initial', *[m['id'] for m in models]]:
        with (root / ident / 'offline.jsonl').open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        actual = {(r['task'], r['id']) for r in rows}
        if actual != expected or len(rows) != len(expected):
            raise ValueError(f'离线ID不同或重复：{ident}')
        combats = load(root / ident / 'combat/summary.json')
        if {r['job']['id'] for r in combats} != set(jobs) or len(combats) != len(jobs):
            raise ValueError(f'局内ID不同：{ident}')
        fields = ('entry', 'world_seed', 'sampling_seed', 'max_tokens', 'max_turns', 'calls_per_turn', 'temperature', 'top_p', 'thinking', 'protocol', 'life_schema')
        for row in combats:
            actual_job = row['job']
            key = actual_job['id']
            if any((actual_job[field] != jobs[key][field] for field in fields)):
                raise ValueError(f'局内入场或采样参数不同：{ident}/{key}')
        checks[ident] = {'offline_ids': len(rows), 'combat_ids': len(combats)}
    return {'sha256': hashes, 'checked': checks}

def main():
    if not (LOCAL / 'ALL-DONE').exists():
        raise ValueError('全部存档尚未完成')
    summary = load(LOCAL / 'summary.json')
    if not summary['complete']:
        raise ValueError('曲线点不全')
    models = load(LOCAL / 'models.json')
    subset_checks = verify_subset_files(LOCAL, models)
    for model in models:
        rows = summary['records'][model['id']]['tasks']
        if [rows[k]['n'] for k in ('teacher', 'page', 'map', 'knowledge', 'combat')] != [21488, 500, 500, 500, 100]:
            raise ValueError('不同存档分母不一致')
    v2 = sorted((r for r in summary['records'].values() if r['version'] == 'v2'), key=lambda r: r['step'])
    last = v2[-1]
    first_last = max((r for r in summary['records'].values() if r['version'] == 'v1'), key=lambda r: r['step'])

    def full_score(root, task):
        rows = [r for r in lines(root / 'eval/final/offline.jsonl') if r['task'] == task]
        return rate(sum((r['correct'] for r in rows)), len(rows))
    intro = ['# 两版存档曲线补测结论', '']
    for version in ('v1', 'v2'):
        p = summary['plateau'].get(version)
        if p:
            intro.append(f'{version_label(version, LOCAL)}：最早观测到接近最高一致率平台的存档为step {p['step']}，累计输入{p['tokens']:,} token，严格一致{rate(p['correct'], p['n'])}。')
        else:
            intro.append(f'{version_label(version, LOCAL)}：截至末步未观察到满足预登记近平台标准的存档。')
    intro += ['', f'本次曲线为本数据版本训练后的统一补测，实际使用{last['tokens']:,}输入token。总预算320M及其余训练配置保持不变；预算判断以本数据版本自身曲线为主。', '']
    p = summary['plateau'].get('v2')
    if p:
        extra = last['tokens'] - p['tokens']
        gain = last['tasks']['teacher']['correct'] - p['correct']
        intro.append(f'从该平台存档到末步又使用{extra:,}输入token，严格一致净变{gain:+d}/21488条。')
        at_platform = next((r for r in v2 if r['step'] == p['step']))
        battle_gain = last['tasks']['combat']['correct'] - at_platform['tasks']['combat']['correct']
        knowledge_gain = last['tasks']['knowledge']['correct'] - at_platform['tasks']['knowledge']['correct']
        page_gain = last['tasks']['page']['correct'] - at_platform['tasks']['page']['correct']
        map_gain = last['tasks']['map']['correct'] - at_platform['tasks']['map']['correct']
        intro.append(f'同期读页净变{page_gain:+d}/500正确、读图净变{map_gain:+d}/500正确、局内净变{battle_gain:+d}/100胜、知识净变{knowledge_gain:+d}/500正确。')
        if p['tokens'] < 0.7 * last['tokens'] and battle_gain <= 0 and (knowledge_gain <= 0):
            intro.append('后段一致率收益已很小，局内与知识也无净增；下一轮沿用相同数据分布时，可把224M（相对320M减少30%）列为预算候选。')
        elif battle_gain > 0 or knowledge_gain > 0:
            intro.append('后段仍在局内或知识指标上取得净增，本轮保留320M总量；不单凭示范一致率平台削减预算。')
        else:
            intro.append('平台已接近训练末段，现有证据未显示原320M存在明显过量，本轮保持既有总量。')
    else:
        intro.append('当前曲线未确认近平台区间，本轮保持既有320M总量。')
    intro += ['', f'固定知识子集末步：第一版{rate(first_last['tasks']['knowledge']['correct'], 500)}、本版{rate(last['tasks']['knowledge']['correct'], 500)}；全量知识{full_score(V1, 'knowledge')}→{full_score(V2, 'knowledge')}。500题用于中间存档筛查，整体结论同时保留全量结果。固定局内末步{rate(first_last['tasks']['combat']['correct'], 100)}→{rate(last['tasks']['combat']['correct'], 100)}；全量通用回归{full_score(V1, 'general')}→{full_score(V2, 'general')}。', '', '平台定义及完整分界面曲线见本文末尾补测节。', '']
    report = REPORT
    old = report.read_bytes()
    old_hash = hashlib.sha256(old).hexdigest()
    if '# 两版存档曲线补测结论' in old.decode():
        raise ValueError('曲线结论已经写入，拒绝重复追加')
    jobs = load(V2 / 'live-jobs-original.json')
    roots = {'initial': V1 / 'eval/initial/live', 'v1': V1 / 'eval/final/live', 'v2': V2 / 'eval/final/live', 'teacher': V1 / 'live/out/baseline'}
    tail = ['', '## 整局差距弥合比例', '', '弥合比例＝（模型胜率−起点胜率）÷（老师胜率−起点胜率）。使用三方共用原300局，每档100局；以下比值可约为胜场差。老师为同批AlphaDefect，未混入未补测起点的扩展600局。', '', f'| 进阶 | 起点 | 老师 | 第一版 | {(version_label('v2', LOCAL) if 'unfiltered' in str(LOCAL) else '第二版')} | 第一版弥合 | {(version_label('v2', LOCAL) if 'unfiltered' in str(LOCAL) else '第二版')}弥合 |', '| --- | --- | --- | --- | --- | --- | --- |']
    gap_rows = []
    for a in (0, 5, 10):
        subset = [j for j in jobs if j['ascension'] == a]
        counts = {v: sum((load(root / j['key'] / 'result.json')['win'] for j in subset)) for v, root in roots.items()}
        first = gap(counts['v1'], counts['initial'], counts['teacher'])
        second = gap(counts['v2'], counts['initial'], counts['teacher'])
        tail.append('| ' + ' | '.join([f'A{a}', *[rate(counts[v], len(subset)) for v in ('initial', 'teacher', 'v1', 'v2')], first, second]) + ' |')
        gap_rows.append({'ascension': a, 'counts': counts, 'n': len(subset), 'v1': first, 'v2': second})
    tail += ['', '## 训练过程的固定清单补测曲线', '', '图中步数从统一训练起点step-001199计0；token为原组批重建的累计输入，匹配原plan SHA，不用线性估算。', '按当时空闲GPU启动TP1单卡副本；实际设备与副本分配见services-*.json。同波离线与局内同时评测，复用已完成的同清单第一版结果，不停止其它任务。题目、采样与评分协议不变。', '']
    curve = (LOCAL / 'curves.md').read_text()
    curve = curve.replace('(plots/', '(' + os.path.relpath(PUBLISH / 'plots', report.parent) + '/')
    previous = old.decode().replace('没有做中间存档评测。', '该次全量末步评测未包含中间存档；存档曲线已在本文补测节单独补齐。')
    new = '\n'.join(intro) + previous + '\n' + '\n'.join(tail) + '\n' + curve
    local_report = LOCAL / 'report-local' / report.name
    local_report.parent.mkdir(exist_ok=True)
    local_report.write_text(new)
    report.write_bytes(local_report.read_bytes())
    stage = LOCAL / 'report-stage'
    stage.mkdir(exist_ok=True)
    shutil.copyfile(report, stage / report.name)
    for name in ('protocol.json', 'summary.json', 'training-tokens.json', 'models.json'):
        shutil.copyfile(LOCAL / name, stage / name)
    dump(stage / 'verification.json', {'status': 'verified', 'original_report_sha256': old_hash, 'new_report_sha256': digest(report), 'gap': gap_rows, 'models': len(models), 'subsets_unchanged': subset_checks})
    if not (PUBLISH / 'plots').exists():
        shutil.copytree(LOCAL / 'plots', PUBLISH / 'plots')
    hashes = publish(stage, PUBLISH / 'report-curves')
    source_plots = {p.name: digest(p) for p in (LOCAL / 'plots').glob('*.svg')}
    target_plots = {p.name: digest(p) for p in (PUBLISH / 'plots').glob('*.svg')}
    if source_plots != target_plots:
        raise ValueError('图读回SHA不一致')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
    dump(LOCAL / 'DELIVERY-READY.json', {'report': str(report), 'published': str(PUBLISH / 'report-curves'), 'sha256': hashes, 'plots': source_plots, 'gpu_snapshot_pids': apps.strip(), 'finished': time.time()})
if __name__ == '__main__':
    main()
