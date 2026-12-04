"""按房型汇总配对轨迹：保留调用分母、成功出牌数与典型错误原文。"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from datagen.combat_tools.collect import KEYS, rows
from harness.combat import bridge, engine, enter
from harness.compare_knowledge import SEEDS, pick
from harness.run_combat import entry_hash
from scripts.combat_decision_trace import read_entries
from train.sft.combat_tools_train import stat

QUERIES = {'查看', '百科'}


def tag(r):
    if r.get('model_error'):
        return '模型请求失败'
    if r['call'] is None:
        return '截断' if r.get('finish_reason') == 'length' else '格式或多调用'
    line = next((line for line in r['return'].splitlines() if '项不合法：' in line), '')
    if line:
        return re.sub(r'^.*?项不合法：', '', line).split('（')[0].split('；')[0].split('，')[0]
    return '其他非法'


def enemy_loss(row, seed, records, final):
    rm = enter(row, seed)
    initial = {m['uid']: m['hp'] for m in engine.state_to_dict(rm.combat_state())['encounter']}
    for record in records:
        actions = record.get('applied', []) if record['type'] == 'request' else [record['action']]
        for action in actions:
            key = (action[0], tuple(action[1])) if action[0] == 'choose' else tuple(action)
            selected = next((a for a in rm.available_actions() if bridge(a)[0] == key), None)
            if selected is None or rm.take_action(selected) not in {'advanced', 'run_over'}:
                raise ValueError(f'不能重放评测动作：{row["key"]} {seed} {key}')
    raw = engine.state_to_dict(rm.combat_state())
    if raw['player']['hp'] != final['hp_end']:
        raise ValueError('评测动作重放后玩家生命不一致')
    after = {m['uid']: m['hp'] for m in raw['encounter']}
    return sum(max(0, hp - max(0, after.get(uid, hp))) for uid, hp in initial.items())


def metrics(records):
    counts = Counter()
    queries = Counter()
    segments = defaultdict(list)
    errors = Counter()
    examples = {}
    plays = []
    previous_query = False
    prev_segment = None
    for r in records:
        if r['type'] != 'request':
            continue
        segments[r['segment']].append(r)
        counts['requests'] += 1
        call = r.get('call')
        name, args = call if call is not None else ('', {})
        legal = bool(call and r['stop'] not in {'下一项不合法', '模型请求失败'})
        counts['legal'] += legal
        if previous_query and r['segment'] == prev_segment and legal and name not in QUERIES and r.get('applied'):
            counts['query_then_legal'] += 1
        previous_query = legal and name in QUERIES
        prev_segment = r['segment']
        if name in QUERIES:
            counts[name] += 1
            if isinstance(args, dict):
                query = name, str(args.get('关键词', args.get('对象', ''))).strip().casefold()
                counts['repeat_query'] += queries[query] > 0
                queries[query] += 1
        if name == '出牌':
            plays.append(sum(k[0] == 'play' for k in r.get('applied', ())))
        if not legal:
            label = tag(r)
            errors[label] += 1
            examples.setdefault(label, {'raw': (r.get('wire') or {}).get('response_content'), 'call': call,
                                        'return': r.get('return'), 'number': r['number']})
    return counts, [len(s) for s in segments.values()], plays, errors, examples


def summarize(panel, entries, dirs, output):
    summaries = {}
    per_fight = {}
    for name, source in dirs:
        directory = Path(source)
        out = defaultdict(list)
        for key, seed in panel:
            path = directory / f'{seed}-{key}.jsonl'
            if not path.exists():
                continue
            header, *records, final = list(rows(path))
            row = entries[key][0]
            if header['entry_hash'] != entry_hash(row) or final['type'] != 'result' or (header['entry'], header['world_seed']) != (key, seed):
                raise ValueError(f'评测轨迹配置或结尾不符：{path}')
            counts, calls, plays, errors, examples = metrics(records)
            finished = Counter(r['segment'] for r in records if r['type'] == 'request'
                               and (r['segment'] < final['rounds'] or final['terminal']))
            complete, ones = len(finished), sum(n == 1 for n in finished.values())
            val = {'path': str(path), 'counts': counts, 'calls': calls, 'plays': plays,
                   'errors': errors, 'examples': examples, 'complete': complete, 'one': ones,
                   'outcome': final['outcome'] if final['terminal'] else '未打完', 'stop': final['stop'],
                   'enemy_net_loss': enemy_loss(row, seed, records, final), 'rounds': final['rounds']}
            out[row['room_type']].append(val)
            per_fight.setdefault(name, {})[key, seed] = val['outcome'] == 'win'
        summaries[name] = {}
        for room, records in out.items():
            counts, errors, raw = Counter(), Counter(), {}
            calls, plays, hp = [], [], []
            for r in records:
                counts.update(r['counts'])
                errors.update(r['errors'])
                raw.update({k: {'path': r['path'], **v} for k, v in r['examples'].items() if k not in raw})
                calls.extend(r['calls'])
                plays.extend(r['plays'])
                hp.append(r['enemy_net_loss'])
            summaries[name][room] = {
                'n': len(records), 'outcome': Counter(r['outcome'] for r in records),
                'enemy_loss': stat(hp), 'enemy_loss_zero': hp.count(0), 'counts': counts,
                'calls_per_turn': stat(calls), 'calls_mean': sum(calls)/len(calls) if calls else None,
                'played_per_call': stat(plays), 'played_mean': sum(plays)/len(plays) if plays else None,
                'played_distribution': Counter(plays), 'one_call': [sum(r[k] for r in records) for k in ('one', 'complete')],
                'queries_per_fight': {k: stat([r['counts'][k] for r in records]) for k in ('查看', '百科', 'repeat_query')},
                'errors': errors, 'top_errors': {k: raw[k] for k, _ in errors.most_common(5)},
                'rounds': sum(r['rounds'] for r in records), 'completed_rounds': sum(r['complete'] for r in records),
            }
        timing = directory / 'timing.ndjson'
        if timing.exists():
            total = sum(x['n'] for x in summaries[name].values())
            timing_record = next((r for r in reversed(list(rows(timing)))
                                  if r['expected'] == total and r.get('cached') == 0), None)
            if timing_record:
                summaries[name]['completed_rounds_per_hour'] = 3600 * sum(
                    x['completed_rounds'] for x in summaries[name].values()) / timing_record['wall_seconds']
    if '4B同协议' in per_fight:
        from scripts.combat_prior_report import mcnemar_exact

        base = per_fight['4B同协议']
        pairs = {}
        for name, arm in per_fight.items():
            if name not in {'A', 'B', 'C'}:
                continue
            joint = arm.keys() & base.keys()
            gain = sum(arm[k] and not base[k] for k in joint)
            loss = sum(base[k] and not arm[k] for k in joint)
            pairs[name] = {'pairs': len(joint), 'gains': gain, 'losses': loss, 'p': mcnemar_exact(gain, loss)}
        summaries['配对胜负'] = pairs
    output.write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('directories', nargs='+', help='名称=日志目录')
    args = p.parse_args()
    keys = KEYS.read_text().split()
    entries = read_entries(KEYS.parent / 'entries', keys)
    panel = [(k, s) for k in pick(entries) for s in SEEDS]
    summarize(panel, entries, [x.split('=', 1) for x in args.directories], args.output)


if __name__ == '__main__':
    main()
