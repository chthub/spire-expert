"""只提取真实百科调用的参数；重放基线与当前版，不保存模型上下文。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns
from types import ModuleType

from sim import combat_encyclopedia as book

BASELINE = 'e8c159f'
FIXTURE = Path('tests/fixtures/encyclopedia_queries.json')
PLACEHOLDER = re.compile(r'\{[^{}]*\}|描述未收录|无额外描述|生命未收录|待核实|未核实|未确认|未观测|未覆盖|未收录')
EXPLICIT = ('小雾', '先进毒气', '闪电', '闪电充能球', '易伤', '黑暗仪式')
TARGETS = {'小雾': ['气态炸弹'], '闪电充能球': ['闪电'], '冰霜充能球': ['冰霜'],
           '黑暗充能球': ['黑暗'], '等离子充能球': ['等离子'], '玻璃充能球': ['玻璃'], '虚弱状态': ['虚弱']}


def collect(root: Path) -> dict:
    files: Counter = Counter()
    calls: dict[str, Counter] = defaultdict(Counter)
    malformed = 0
    for scope in ('external', 'r5'):
        assert (root / scope).is_dir(), root / scope
        for path in sorted((root / scope).rglob('*')):
            if path.suffix not in {'.jsonl', '.partial'} or not path.is_file():
                continue
            group = '/'.join(path.relative_to(root).parts[:2])
            files[group] += 1
            with path.open(encoding='utf-8') as handle:
                for line in handle:
                    if '百科' not in line and '\\u767e\\u79d1' not in line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        malformed += 1
                        continue
                    if row.get('type') != 'request':
                        continue
                    call = row.get('call')
                    if isinstance(call, list) and len(call) == 2 and call[0] == '百科':
                        args = call[1]
                        if isinstance(args, dict) and isinstance(args.get('关键词'), str):
                            calls[args['关键词'].strip().casefold()][group] += 1
    for explicit in EXPLICIT:
        calls.setdefault(explicit, Counter())
    return {'files': dict(sorted(files.items())), 'malformed_lines_containing_tool_name': malformed,
            'queries': dict(sorted(calls.items())), 'targets': TARGETS}


def load_baseline() -> ModuleType:
    source = subprocess.check_output(['git', 'show', f'{BASELINE}:sim/combat_encyclopedia.py'], text=True)
    old = ModuleType('encyclopedia_baseline')
    old.__file__ = book.__file__
    sys.modules[old.__name__] = old
    # 执行固定提交中本仓库自己的静态查询函数。
    exec(compile(source, f'{BASELINE}:sim/combat_encyclopedia.py', 'exec'), old.__dict__)  # noqa: S102
    return old


def blocks(result: str) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for line in result.splitlines():
        if line.startswith('  ') and out:
            name, kind, text = out[-1]
            out[-1] = name, kind, text + '\n' + line.strip()
        elif (fields := line.split('|', 2)) and len(fields) == 3:
            out.append((fields[0], fields[1], fields[2]))
    return out


def assess(result: str, names: set[str], *, baseline: bool = False) -> tuple[str, str]:
    if result == '无匹配':
        return '无匹配', '无可返回的条目'
    if result.startswith('无完全匹配，相近条目：') and not blocks(result):
        return '有匹配但不完整', '只返回相近名称，没有目标效果'
    found = [(n, k, t) for n, k, t in blocks(result) if n.casefold() in names]
    if not found:
        return '有匹配但不完整', '没有返回所查名词的条目'
    if any(PLACEHOLDER.search(text) for _, _, text in found):
        return '有匹配但不完整', '有占位符或标注未核实的效果'
    if baseline and any(kind == '敌人' for _, kind, _ in found):
        return '有匹配但不完整', '生命与招式名称／伤害不包含完整机制'
    return '可答', ''


def target_names(fixture: dict, query: str) -> set[str]:
    if query in fixture.get('targets', {}):
        return set(fixture['targets'][query])
    canonical = canonical_target(query, query_notes())
    return {query, canonical} if canonical else {query}


@cache
def query_notes() -> dict:
    return book.load('encyclopedia_notes')


def canonical_target(query: str, notes: dict) -> str:
    index = book.make_index(book.entries())
    if query in index.exact:
        return query
    if query in notes.get('aliases', {}):
        return notes['aliases'][query]
    short = re.split(r'\s|[+＋|（(×]|(?<=\D)\d', query, maxsplit=1)[0]
    normal = index.aliases.get(short, short)
    return normal if normal in index.exact else ''


def group_results(fixture: dict) -> dict:
    notes = query_notes()
    guesses = {**notes.get('hints', {}), **fixture.get('guesses', {}), '小雾': ['气态炸弹']}
    index = book.make_index(book.entries())
    by_category: dict = defaultdict(Counter)
    failures = []
    guess_rows = []
    for query in fixture['queries']:
        canonical = canonical_target(query, notes)
        targets = guesses.get(query) if not canonical else [canonical]
        expected = targets or []
        categories = {index.rows[i].category for name in expected for i in index.exact.get(name.casefold(), ())}
        kind = next((k for k in ['敌人', '招式', '能力与状态', '遗物', '卡牌']
                     if any(s.split('·')[0] == k for s in categories)), '其他')
        result = book.encyclopedia(query)
        if canonical:
            status, reason = assess(result, {canonical.casefold()})
            verdict = '目标已回答' if status == '可答' else '目标效果缺失'
        elif targets:
            items = {line.split('|', 1)[0] for line in result.splitlines() if '|' in line}
            verdict = '近邻引导通过' if items.intersection(targets) else '近邻引导未通过'
            reason = '可见候选包含目标条目' if verdict == '近邻引导通过' else '可见候选没有目标名称'
            guess_rows.append([query, targets, verdict])
        else:
            verdict = '目标不明'
            reason = '输入不是已确认的游戏实体名，文本片段不足以确定唯一目标'
        by_category[kind][verdict] += 1
        if verdict in {'目标效果缺失', '近邻引导未通过', '目标不明'}:
            failures.append([query, kind, verdict, reason])
    return {'groups': {k: dict(v) for k, v in by_category.items()}, 'failures': failures, 'guesses': guess_rows}


def replay(fixture: dict) -> dict:
    old = load_baseline()
    out: dict = {}
    for label, lookup in (('旧版', old.encyclopedia), ('新版', book.encyclopedia)):
        stats: Counter = Counter()
        assessment: dict = {}
        times = []
        lookup('先进毒气')
        for query in fixture['queries']:
            result = lookup(query)
            status, reason = assess(result, target_names(fixture, query), baseline=label == '旧版')
            stats[status] += 1
            assessment[query] = [status, reason]
        for _ in range(8):
            for query in fixture['queries']:
                start = perf_counter_ns()
                lookup(query)
                times.append((perf_counter_ns() - start) / 1e6)
        q = quantiles(times, n=100, method='inclusive')
        out[label] = {'counts': dict(stats), 'assessment': assessment,
                      'ms': {'n': len(times), 'min': min(times), 'p05': q[4], 'p50': median(times),
                             'p95': q[94], 'p99': q[98], 'max': max(times),
                             'over_1ms': sum(t > 1 for t in times)}}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path)
    parser.add_argument('--freeze', action='store_true', help='更新回归夹具的新版判定')
    parser.add_argument('--output', type=Path, default=release_path('REPLAY_COMBAT_ENCYCLOPEDIA_OUTPUTS_ENCYCLOPEDIA_QUERY_REPLAY_JSON', 'outputs/encyclopedia/query_replay.json'))
    args = parser.parse_args()
    if args.traces:
        data = collect(args.traces)
        if FIXTURE.exists():
            data.update({k: v for k, v in json.loads(FIXTURE.read_text()).items() if k in {'targets', 'expected'}})
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    else:
        data = json.loads(FIXTURE.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = replay(data)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    args.output.with_name('query_groups.json').write_text(json.dumps(group_results(data), ensure_ascii=False, indent=2) + '\n')
    if args.freeze:
        data['expected'] = {query: verdict[0] for query, verdict in result['新版']['assessment'].items()}
        FIXTURE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
