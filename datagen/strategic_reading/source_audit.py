"""普查公开对话，核对整局评测种子；不从页面生成答案。

python -m datagen.strategic_reading.source_audit --output <新目录>
归档只流式读取 viewer.json，不解包或执行归档里的代码。
"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import json
import re
import tarfile
from collections import Counter
from pathlib import Path

WORKTREES = release_path('SOURCE_AUDIT_LOCAL_STS2_WT', 'local/sts2_wt')
DATA = release_path('SOURCE_AUDIT_LOCAL_DATA', 'local/data')
REVISION = WORKTREES / 'alphadefect/out/strategic-pages/revision7'

# 正则只统计表示记号，不用于题目答案。字段与记号分别统计。
MARKS = {
    '概要分隔符 |': r'\|',
    '遗物公开计数 _数字': r'_\d+',
    '牌组同属性数量 ×数字': r'×\d+',
    '升级牌面 +': r'\+',
    '药栏占用/容量': r'药水（\d+/\d+）',
    '药栏编号': r'(?:药水（\d+/\d+）: |, )\d+:',
    '稀有牌概率': r'稀有牌概率:',
    '药水掉落概率': r'药水掉落概率:',
    '战斗回合数': r'\|\d+回合',
    '战损': r'\|掉血\d+',
    '用药瓶数': r'\|用药\d+瓶',
    '已揭晓问号事件 ?事': r'\?事',
    '已揭晓问号战斗 ?战': r'\?战',
    '已揭晓问号宝箱 ?宝': r'\?宝',
    '未知问号房 ?': r'\?(?:\(|→|/)',
    '奖励卡牌组': r'卡牌（\d+选一）',
    '费用': r'(?:\d+|X)费',
    '商品价格': r'\$\d+',
    '买不起': r'买不起',
    '药栏已满': r'药栏已满|药水栏已满',
    '已售出': r'已售出',
    '不可购买': r'不可购买',
    '付费移除': r'移除一张牌,',
    '可升级牌面': r'可升级牌面',
    '可选牌面': r'可选牌面',
    '剩余选牌数': r'还需[^\n]*?\d+张',
    '路线箭头': r'→',
    '路线分岔': r'/',
    '候选引用替换': r'同第\d+条，',
    '候选引用后续': r'同第\d+条后续',
    '候选计数区间': r'[火精店问怪]\d+[–—-]\d+',
    '地图共享路段代号': r'\b[A-Z]{1,3}：',
    '飞鞋': r'羽翼之靴|飞鞋|飞行',
    '自动步': r'自动:',
    '工具停点': r'停点:',
    '工具已执行': r'已执行:',
    '工具下一项': r'下一项:',
    '工具变化': r'变化:',
    '工具错误': r'错误:',
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def evaluation_seeds(mixed: Path, xver: Path):
    """读取已实际用于评测的整局，不能把整个随机种子池当评测集。"""
    evidence = {}
    entries = load_json(mixed)
    evidence[str(mixed)] = sorted({str(row['seed']) for row in entries})
    for path in sorted(xver.glob('*/runs*.jsonl')):
        seeds = set()
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    seeds.add(str(json.loads(line)['seed']))
        evidence[str(path)] = sorted(seeds)
    if not evidence[str(mixed)] or len(evidence) == 1:
        raise ValueError('缺少 mixed 或 xver 实际评测种子，停止核对')
    excluded = {str(seed) for seed in range(20)}
    excluded.update(seed for seeds in evidence.values() for seed in seeds)
    return excluded, evidence


def archived_viewers(path: Path):
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            if member.isfile() and member.name.endswith('/viewer.json'):
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(member.name)
                with stream:
                    yield member.name, json.load(stream)


def census(viewer):
    counts = Counter()
    fields = Counter()
    stops = Counter()
    roles = Counter()
    for room in viewer['rooms']:
        for turn in room['turns']:
            text = turn.get('text', '')
            role = turn['role']
            roles[role] += 1
            if role not in {'user', 'tool', 'auto'}:
                continue
            for mark, pattern in MARKS.items():
                counts[mark] += len(re.findall(pattern, text))
            for line in text.splitlines():
                field = re.match(r'^\s*([^\s:：\d][^:：]{0,24})[:：]', line)
                if field:
                    fields[field[1]] += 1
            if role == 'tool':
                match = re.search(r'停点: ([^,}\n]+)', text)
                if match:
                    stops[match[1]] += 1
    return counts, fields, stops, roles


def audit(revision: Path, mixed: Path, xver: Path, production: Path):
    excluded, evidence = evaluation_seeds(mixed, xver)
    runs = []
    marks, fields, stops, roles = Counter(), Counter(), Counter(), Counter()
    for archive in ('execution150.tar.gz', 'execution40.tar.gz'):
        for member, viewer in archived_viewers(revision / 'validation' / archive):
            key = member.split('/')[-2]
            seed = key.rsplit('-', 1)[1]
            a, b, c, d = census(viewer)
            marks.update(a)
            fields.update(b)
            stops.update(c)
            roles.update(d)
            matches = [path for path, seeds in evidence.items() if seed in seeds]
            runs.append({'key': key, 'seed': seed, 'archive': archive,
                         'member': member, 'excluded': seed in excluded,
                         'evaluation_evidence': matches, 'rooms': len(viewer['rooms'])})
    return {
        'status': 'blocked' if all(run['excluded'] for run in runs) else 'sources_available',
        'runs': runs, 'run_count': len(runs),
        'excluded_runs': sum(run['excluded'] for run in runs),
        'eligible_runs': sum(not run['excluded'] for run in runs),
        'unique_source_seeds': len({run['seed'] for run in runs}),
        'evaluation_seeds': evidence,
        'production_directory': str(production), 'production_exists': production.exists(),
        'production_files': sorted(str(p.relative_to(production)) for p in production.rglob('*') if p.is_file()),
        'vocabulary': dict(sorted(marks.items())), 'fields': dict(sorted(fields.items())),
        'stops': dict(sorted(stops.items())), 'roles': dict(roles),
        'answer_verification_count': 0, 'published_questions': 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', type=Path, default=REVISION)
    parser.add_argument('--mixed', type=Path, default=WORKTREES / 'hybrid-policy/out/entries.json')
    parser.add_argument('--xver', type=Path, default=WORKTREES / 'alphadefect-xver/out/eval')
    parser.add_argument('--production', type=Path, default=DATA / 'strategic_teacher_v1')
    args = parser.parse_args()
    result = audit(args.revision, args.mixed, args.xver, args.production)
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / 'source_audit.json'
    if dest.exists():
        raise FileExistsError(f'禁止覆盖已有审计：{dest}')
    blob = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    dest.write_text(blob, encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('status', 'run_count', 'excluded_runs', 'eligible_runs', 'production_exists')}, ensure_ascii=False))
    print('sha256=' + hashlib.sha256(blob.encode()).hexdigest())


if __name__ == '__main__':
    main()
