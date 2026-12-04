"""第三版组装：纠偏各一次、老师等token、既有安全回放占25%。"""
from release_config import path as release_path
import hashlib
import json
import pickle
import random
from collections import Counter, defaultdict
import numpy as np
from train.sft.combat_27b_data import digest
from train.sft.combat_tools_stable_data import grouped_plan
from train.sft.unified_train import complete_micro_batches
from train.sft.unified_v2_data import pick, repeat_quotas, size
from train.sft.unified_v3_protocol import CONFIG, DATA, INITIAL, OUT, V2, V25, dump, load

def read_pickle(path):
    with path.open('rb') as f:
        return pickle.load(f)

def save_pickle(path, obj):
    temporary = path.with_suffix(path.suffix + '.partial')
    with temporary.open('wb') as f:
        pickle.dump(obj, f, protocol=5)
    temporary.replace(path)

def category(meta, row):
    return str(meta.get('category') or row.get('subtype') or row.get('category') or row.get('kind') or '全部')

def funnel(source, stage, items):
    counts = Counter()
    tokens = Counter()
    for meta, row, vec in items:
        c = category(meta, row)
        counts[c] += 1
        tokens[c] += len(vec['input_ids'])
    return [{'source': source, 'stage': stage, 'category': c, 'rows': counts[c], 'tokens': tokens[c]} for c in sorted(counts)]

def unique(pairs):
    found = {}
    for row, vec in pairs:
        key = row['id']
        if key in found:
            old = found[key]
            if old[0] != row or not np.array_equal(old[1]['input_ids'], vec['input_ids']) or (not np.array_equal(old[1]['completion_mask'], vec['completion_mask'])):
                raise ValueError(f'重复ID内容不一致：{key}')
        else:
            found[key] = (row, vec)
    return list(found.values())

def exact_tokens(selected, pool, target, group_targets=None):
    """只在最后几条做整条增补／等类别替换，使token等量，不截断样本。"""
    selected = list(selected)
    total = size(selected)
    by_length = {}
    for item in pool:
        if not item[0].get('long'):
            by_length.setdefault(len(item[-1]['input_ids']), item)
    if not by_length:
        raise ValueError('没有可调整的非首次地图样本')
    maximum = max(by_length)
    actual = Counter()

    def key(item):
        m = item[0]
        return (m.get('character'), m.get('ascension'), m.get('category'))
    for item in selected:
        actual[key(item)] += len(item[-1]['input_ids'])
    pools = defaultdict(dict)
    for item in pool:
        if not item[0].get('long'):
            pools[key(item)].setdefault(len(item[-1]['input_ids']), item)
    while total - target > maximum:
        removable = [(i, x) for i, x in enumerate(selected) if not x[0].get('long') and len(x[-1]['input_ids']) <= total - target]
        if not removable:
            raise ValueError('无法在保留首次地图的前提下减去超配token')
        if group_targets is None:
            i, item = max(removable, key=lambda pair: len(pair[1][-1]['input_ids']))
        else:
            i, item = max(removable, key=lambda pair: actual[key(pair[1])] - group_targets.get(key(pair[1]), 0))
        length = len(item[-1]['input_ids'])
        selected.pop(i)
        total -= length
        actual[key(item)] -= length
    while target - total > maximum:
        if group_targets is None:
            length = max((k for k in by_length if k <= target - total))
            item = by_length[length]
        else:
            group = max(pools, key=lambda k: group_targets.get(k, 0) - actual[k])
            length = max((k for k in pools[group] if k <= target - total))
            item = pools[group][length]
        selected.append(item)
        total += length
        actual[key(item)] += length
    delta = target - total
    if delta == 0:
        return selected
    if delta in by_length:
        selected.append(by_length[delta])
        return selected
    grouped = {}
    for item in pool:
        if not item[0].get('long'):
            m = item[0]
            identity = (m.get('character'), m.get('ascension'), m.get('category'))
            grouped.setdefault(identity, {}).setdefault(len(item[-1]['input_ids']), item)
    for i, item in enumerate(selected):
        if item[0].get('long'):
            continue
        identity = key(item)
        replacement = grouped.get(identity, {}).get(len(item[-1]['input_ids']) + delta)
        if replacement is not None:
            selected[i] = replacement
            return selected
        if len(item[-1]['input_ids']) == -delta:
            selected.pop(i)
            return selected
    positions = defaultdict(list)
    for i, item in enumerate(selected):
        if not item[0].get('long'):
            positions[key(item)].append(i)
    for identity, indices in positions.items():
        if len(indices) < 2:
            continue
        order = sorted(indices, key=lambda i: len(selected[i][-1]['input_ids']), reverse=delta < 0)
        i, j = order[:2]
        wanted = len(selected[i][-1]['input_ids']) + len(selected[j][-1]['input_ids']) + delta
        choices = grouped[identity]
        for length, left in choices.items():
            right = choices.get(wanted - length)
            if right is not None:
                selected[i] = left
                selected[j] = right
                return selected
    raise ValueError(f'无法通过同格整条替换匹配token：{delta}')

def teacher_pick(pool, budget, weights, rng):
    cells = defaultdict(list)
    for item in pool:
        cells[item[0]['character'], item[0]['ascension']].append(item)
    if len(cells) != 55:
        raise ValueError('老师安全池未覆盖55格')
    chosen = []
    stats = {}
    group_targets = {}
    for (role, a), items in sorted(cells.items()):
        target = budget / 5 / 15 * (2 if a >= 7 else 1)
        forced = [x for x in items if x[0]['long']]
        rest = defaultdict(list)
        for x in items:
            if not x[0]['long']:
                rest[x[0]['category']].append(x)
        remaining = target - size(forced)
        if remaining < 0:
            raise ValueError(f'全部首次地图超过配额：{role}/{a}')
        caps = {c: size(v) for c, v in rest.items()}
        w = {c: max((weights[k]['weight'] for k in c.split('+'))) for c in rest}
        quotas, cycles = repeat_quotas(caps, w, remaining)
        part = list(forced)
        for c, q in quotas.items():
            group_targets[role, a, c] = q + size([x for x in forced if x[0]['category'] == c])
        for c, rows in sorted(rest.items()):
            part.extend(pick(rows, quotas[c], rng, repeat=quotas[c] > caps[c]))
        chosen.extend(part)
        stats[f'{role}/A{a:02d}'] = {'target_tokens': target, 'actual_tokens': size(part), 'first_maps': len(forced), 'repeat_cycles': cycles, 'category_targets': quotas}
    chosen = exact_tokens(chosen, pool, budget, group_targets)
    if sum((x[0]['long'] for x in chosen)) != sum((x[0]['long'] for x in pool)):
        raise ValueError('首次地图未全部纳入或被重复')
    for key, cell in stats.items():
        role, a = key.split('/')
        cell['actual_tokens'] = size([x for x in chosen if x[0]['character'] == role and x[0]['ascension'] == int(a[1:])])
    return (chosen, stats)

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if (DATA / 'DATA-FROZEN').exists():
        raise FileExistsError('数据冻结后不原地重建')
    rng = random.Random(20261129)
    stages = []
    inputs = {}
    dagger = []
    for path in sorted((DATA / 'dagger-encoded').glob('*.pkl')):
        dagger.extend(read_pickle(path))
    summary = load(DATA / 'dagger-summary.json')
    if len(dagger) != 102363 or len({x[1]['id'] for x in dagger}) != 102363:
        raise ValueError('纠偏须各用一次')
    d = size(dagger)
    assert d == summary['tokens']
    stages += funnel('纠偏', '原始入口／编码完成', dagger)
    stages += funnel('纠偏', '进入训练（各一次）', dagger)
    for path in sorted((V25 / 'encoded').glob('*.pkl')):
        batch = read_pickle(path)
        stages += funnel('老师示范', '第二版概率过滤前安全候选', batch)
    candidates, _ = read_pickle(V2 / 'candidates.pkl')
    allowed = {(m['path'], m['room_index']) for m in candidates}
    pool = []
    for path in sorted((V2 / 'encoded').glob('*.pkl')):
        batch = read_pickle(path)
        if any((x[0]['min_probability'] is not None and x[0]['min_probability'] < 0.2 for x in batch)):
            raise ValueError('第二版候选缓存不符合单步概率规则')
        pool.extend(batch)
        inputs[str(path)] = digest(path)
    if {(x[0]['path'], x[0]['room_index']) for x in pool} != allowed:
        raise ValueError('第二版候选与编码未对齐')
    stages += funnel('老师示范', '第二版单步概率过滤后安全池', pool)
    teachers, cells = teacher_pick(pool, d, load(V2 / 'category-weights.json'), rng)
    stages += funnel('老师示范', '进入训练', teachers)
    selected = {'纠偏': dagger, '老师示范': teachers}
    replay_target = round(2 * d / 3)
    targets = {'读图': round(replay_target * 0.24), '局外读页': round(replay_target * 0.12), '规则知识': round(replay_target * 0.28)}
    combat_target = replay_target - sum(targets.values())
    old_vectors, pad = read_pickle(V2 / 'features.pkl')
    old_raw = read_pickle(V2 / 'raw.pkl')
    audit = load(V2 / 'isolation.json')
    if any(audit['overlap'].values()) or digest(V2 / 'features.pkl') != audit['features_sha256']:
        raise ValueError('第二版安全池证明不符')
    assert pad == summary['pad_token_id']
    combat_names = [name for name in old_vectors if name.startswith('局内/')]
    combat_size = sum((sum((len(v['input_ids']) for v in old_vectors[name])) for name in combat_names))
    for name in combat_names:
        targets[name] = round(combat_target * sum((len(v['input_ids']) for v in old_vectors[name])) / combat_size)
    targets[combat_names[-1]] += combat_target - sum((targets[name] for name in combat_names))
    replay_provenance = {}
    for name, target in targets.items():
        if name in ('读图', '局外读页'):
            path = V2 / f'{name}-encoded.pkl'
            pairs = read_pickle(path)
            inputs[str(path)] = digest(path)
        else:
            pairs = unique(zip(old_raw[name], old_vectors[name], strict=True))
        group = [({'category': category({}, r)}, r, v) for r, v in pairs]
        stages += funnel(name, '第二版原始安全池', group)
        if name == '读图':
            by_type = defaultdict(list)
            for item in group:
                by_type[item[1]['subtype']].append(item)
            weights = load(V2 / 'reading-weights.json')
            masses = {k: size(v) * weights[k]['weight'] for k, v in by_type.items()}
            part = []
            for k, items in sorted(by_type.items()):
                part.extend(pick(items, target * masses[k] / sum(masses.values()), rng, repeat=True))
        else:
            part = pick(group, target, rng, repeat=True)
        part = exact_tokens(part, group, target)
        selected[name] = part
        stages += funnel(name, '进入训练', part)
        replay_provenance[name] = {'pool_rows': len(group), 'pool_unique_ids': len({r['id'] for _, r, _ in group}), 'target_tokens': target, 'actual_tokens': size(part), 'weight_rule': '沿用第二版弱读图题型×2' if name == '读图' else '安全池内均匀整条抽样，不足时重复'}
    if size(selected['老师示范']) != d or sum((size(v) for k, v in selected.items() if k not in ('纠偏', '老师示范'))) != replay_target:
        raise ValueError('1:1或回放配额不匹配')
    raw = {name: [r for _, r, _ in rows] for name, rows in selected.items()}
    vectors = {name: [{'input_ids': np.asarray(v['input_ids'], dtype='<i4'), 'completion_mask': np.asarray(v['completion_mask'], dtype='u1')} for _, _, v in rows] for name, rows in selected.items()}
    metadata = {name: [m for m, _, _ in rows] for name, rows in selected.items()}
    save_pickle(DATA / 'features.pkl', (vectors, pad))
    save_pickle(DATA / 'raw.pkl', raw)
    save_pickle(DATA / 'metadata.pkl', metadata)
    lengths = [len(v['input_ids']) for group in vectors.values() for v in group]
    if max(lengths) > 16384:
        raise ValueError('安全回放出现超出既定16384上限的片段')
    plan = complete_micro_batches((part for step in grouped_plan(lengths, 1) for part in step))
    seen = [i for step in plan for part in step for i in part]
    assert sorted(seen) == list(range(len(lengths)))
    plan_sha = hashlib.sha256(json.dumps(plan, separators=(',', ':')).encode()).hexdigest()
    save_pickle(DATA / 'plan.pkl', plan)
    aggregation = {}
    for r in stages:
        key = (r['source'], r['stage'], r['category'])
        cell = aggregation.setdefault(key, r | {'rows': 0, 'tokens': 0})
        cell['rows'] += r['rows']
        cell['tokens'] += r['tokens']
    dump(OUT / 'funnel.json', list(aggregation.values()))
    dump(DATA / 'teacher-sampling.json', cells)
    dump(DATA / 'replay-provenance.json', replay_provenance)
    sources = {n: {'rows': len(v), 'unique_ids': len({r['id'] for r in raw[n]}), 'tokens': sum((len(x['input_ids']) for x in v)), 'supervised_tokens': sum((int(np.sum(x['completion_mask'][1:])) for x in v)), 'over_4096_rows': sum((len(x['input_ids']) > 4096 for x in v)), 'max_length': max((len(x['input_ids']) for x in v))} for n, v in vectors.items()}
    planned = {'sources': sources, 'input_tokens': sum(lengths), 'rows': len(lengths), 'updates': len(plan), 'warmup': max(1, round(len(plan) * 0.05)), 'plan_sha256': plan_sha, 'features_sha256': digest(DATA / 'features.pkl'), 'target_dagger_tokens': d, 'target_teacher_tokens': d, 'target_replay_tokens': replay_target, 'teacher_first_maps': sum((x[0]['long'] for x in teachers)), 'teacher_first_maps_available': sum((x[0]['long'] for x in pool)), 'config': CONFIG, 'long_sequence_policy': '沿用第二版：4096是装批目标，超过4096的完整片段独占一个微批，上限16384；不截断，不丢监督，不拆碎片段'}
    dump(DATA / 'planned.json', planned)
    dump(DATA / 'inputs/cache-sha256.json', inputs)
    dump(DATA / 'initial.json', {'source': str(INITIAL), 'adapter_sha256': digest(INITIAL / 'adapter_model.safetensors'), 'adapter_config_sha256': digest(INITIAL / 'adapter_config.json'), 'load_optimizer_state': False, 'reset_scheduler': True})
    print(json.dumps({'stage': 'assembled', 'updates': len(plan), 'tokens': sum(lengths), 'sources': sources}, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
