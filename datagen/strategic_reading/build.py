"""局外读页与读图生成入口；CPU单进程、种子及公开地图隔离。"""

from release_config import path as release_path
import argparse
import gzip
import hashlib
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datagen.strategic_reading import maps, pages
from datagen.strategic_reading.source_audit import census
from sim.native_strategic import NativeStrategicAdapter


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def allocate_splits(groups, per_role, locked=None):
    """扩充数据时保留既有整局归属，只从新增种子补足考试配额。"""
    assigned = dict(locked or {})
    for seeds in groups.values():
        ordered = sorted(set(seeds), key=digest)
        existing_exam = sum(assigned.get(seed) == 'exam' for seed in ordered)
        needed = max(0, per_role - existing_exam)
        fresh = [seed for seed in ordered if seed not in assigned]
        for i, seed in enumerate(fresh):
            assigned[seed] = 'exam' if i < needed else 'train'
    return assigned


class Pool:
    def __init__(self, cap=1600):
        self.rows = defaultdict(list)
        self.seen = Counter()
        self.sampling_seen = Counter()
        self.failures = Counter()
        self.identities = set()
        self.rng = random.Random(20261126)
        self.cap = cap

    def add(self, split, meta, question):
        text, kind, prompt, value, independent, difficulty = question
        self.seen[kind] += 1
        if value != independent:
            self.failures[kind] += 1
            return
        ident = digest((text, prompt))
        canonical_question = prompt
        prompt = pages.variants(prompt)[int(ident[:8], 16) % 3]
        if ident in self.identities:
            return
        self.identities.add(ident)
        self.sampling_seen[split, kind] += 1
        answer = pages.answer(value)
        row = {'id': ident, 'subtype': kind, 'split': split, 'difficulty': difficulty, 'question': canonical_question,
               **meta, 'tools': [], 'supervise': [1],
               'messages': [{'role': 'user', 'content': text + '\n' + prompt},
                            {'role': 'assistant', 'content': answer}]}
        bucket = self.rows[split, kind]
        # 按类型做蓄水池，避免高频直接读取吞掉稀有类型。
        if len(bucket) < self.cap:
            bucket.append(row)
        else:
            i = self.rng.randrange(self.sampling_seen[split, kind])
            if i < self.cap:
                bucket[i] = row

    def pick(self, split, count, weights, balance=False):
        if count <= 0 or any(not isinstance(v, int) or v <= 0 for v in weights.values()):
            raise ValueError('题量与题型权重必须为正整数')
        buckets = {kind: sorted(rows, key=lambda r: r['id']) for (s, kind), rows in self.rows.items() if s == split}
        output = []
        quotas = {}
        cell_counts = Counter()
        if balance:
            roles = sorted({r['character'] for rows in buckets.values() for r in rows})
            for act in (1, 2, 3):
                total = count // 3 + int(act <= count % 3)
                for i, role in enumerate(roles):
                    quotas[act, role] = total // len(roles) + int(i < total % len(roles))
        while len(output) < count and any(buckets.values()):
            progress = False
            for kind in sorted(buckets):
                for _ in range(weights.get(kind, 1)):
                    if buckets[kind] and len(output) < count:
                        index = len(buckets[kind]) - 1
                        if balance:
                            candidates = [(cell_counts[r['act'], r['character']] / quotas[r['act'], r['character']], -i, i) for i, r in enumerate(buckets[kind]) if cell_counts[r['act'], r['character']] < quotas[r['act'], r['character']]]
                            if not candidates:
                                continue
                            index = min(candidates)[2]
                        row = buckets[kind].pop(index)
                        output.append(row)
                        cell_counts[row['act'], row['character']] += 1
                        progress = True
            if not progress:
                break
        if len(output) != count:
            raise ValueError(f'{split}题量不足：{len(output)}/{count}')
        self.rng.shuffle(output)
        return output


def graph_digest(graph):
    return digest([(p, n.kind, sorted(n.children)) for p, n in sorted(graph.nodes.items())])


def publish(pool, name, output, train, exam, weights, tokenizer):
    import numpy as np
    from tokenizers import Tokenizer
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    tok = Tokenizer.from_file(str(tokenizer))
    stats = {}
    ids = {}
    examples = []
    for split, target in [('exam', exam), ('train', train)]:
        rows = pool.pick(split, target, weights, balance=name == 'map')
        ids[split] = {r['id'] for r in rows}
        destination = output / f'{name}_{split}.jsonl'
        with destination.open('x') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        lengths = []
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            lengths.extend(len(v.ids) for v in tok.encode_batch(['\n'.join(m['content'] for m in r['messages']) for r in batch]))
        stats[split] = {'count': len(rows), 'types': dict(Counter(r['subtype'] for r in rows)),
                        'characters': dict(Counter(r['character'] for r in rows)),
                        'acts': dict(Counter(r['act'] for r in rows)),
                        'difficulty': dict(Counter(r['difficulty'] for r in rows)),
                        'seeds': sorted({r['seed'] for r in rows}),
                        'map_ids': sorted({mid for r in rows for mid in r.get('map_ids', [r['map_id']] if r.get('map_id') else [])}),
                        'tokens_min_p25_p50_p75_p95_max': np.quantile(lengths, [0, .25, .5, .75, .95, 1]).tolist(),
                        'tokens_over4096': sum(x > 4096 for x in lengths)}
        examples.extend(random.Random(48).sample(rows, min(25, len(rows))))
    assert not ids['train'] & ids['exam']
    assert not set(stats['train']['seeds']) & set(stats['exam']['seeds'])
    assert not set(stats['train']['map_ids']) & set(stats['exam']['map_ids'])
    return {'splits': stats, 'verified_candidates': dict(pool.seen), 'mismatches': dict(pool.failures)}, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=release_path('BUILD_LOCAL_STRATEGIC_TEACHER_V1', 'local/strategic_teacher_v1'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--exclusions', type=Path)
    parser.add_argument('--split-manifest', type=Path, help='沿用先前summary.json中的整局及地图归属')
    parser.add_argument('--train', type=int, default=20000)
    parser.add_argument('--exam', type=int, default=2000)
    parser.add_argument('--exam-per-role', type=int, default=4)
    parser.add_argument('--generated-seed-start', type=int, default=810000)
    parser.add_argument('--generated-maps', type=int, default=150)
    parser.add_argument('--page-stride', type=int, default=2)
    parser.add_argument('--execution-per-role-split', type=int, default=1)
    parser.add_argument('--limit-runs', type=int, default=0, help='只用于小规模回归，0为全部')
    parser.add_argument('--weights', type=Path, help='题型名称到正整数权重的JSON')
    parser.add_argument('--tokenizer', type=Path, default=release_path('BUILD_LOCAL_TOKENIZER_JSON', 'local/tokenizer.json'))
    args = parser.parse_args()
    if args.page_stride <= 0 or args.exam_per_role <= 0:
        parser.error('page-stride和exam-per-role必须为正整数')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'page_train.jsonl').exists():
        raise FileExistsError('已有发布文件，必须使用新目录')
    weights = load(args.weights) if args.weights else {}
    excluded = set(map(str, load(args.exclusions or args.source / 'exclusions.json')['excluded_seeds'])) | set(map(str, range(20)))
    files = sorted((args.source / 'runs').glob('*/*/*/dialogue.json'))
    if args.limit_runs:
        files = files[:args.limit_runs]
    grouped = defaultdict(list)
    for file in files:
        if file.parent.name not in excluded:
            grouped[file.parts[-4]].append(file)
    prior = load(args.split_manifest) if args.split_manifest else {}
    locked = {r['seed']: r['split'] for r in prior.get('sources', [])}
    for name in ('page', 'map'):
        for split in ('train', 'exam'):
            for seed in prior.get(name, {}).get('splits', {}).get(split, {}).get('seeds', []):
                if seed in locked and locked[seed] != split:
                    raise ValueError('旧版本种子归属互相冲突')
                locked[seed] = split
    assignments = allocate_splits({role: {f.parent.name for f in group} for role, group in grouped.items()}, args.exam_per_role, locked)
    exam_seeds = {seed for seed, split in assignments.items() if split == 'exam'}
    adapter = NativeStrategicAdapter(release_path('BUILD_LOCAL_ENG', 'local/eng'))
    page_pool, map_pool = Pool(), Pool()
    vocabulary = Counter()
    fields = Counter()
    stop_counts = Counter()
    errors = []
    blocked_rooms = []
    sources = []
    map_splits = {}
    for name in ('page', 'map'):
        for split in ('train', 'exam'):
            for identifier in prior.get(name, {}).get('splits', {}).get(split, {}).get('map_ids', []):
                if identifier in map_splits and map_splits[identifier] != split:
                    raise ValueError('旧版本地图归属互相冲突')
                map_splits[identifier] = split
    real_maps = []
    started = time.monotonic()
    execution_counts = Counter()
    for index, file in enumerate(files):
        seed = file.parent.name
        if seed in excluded:
            continue
        split = 'exam' if seed in exam_seeds else 'train'
        viewer = load(file)
        key = viewer['meta']['key']
        character = file.parts[-4]
        from datagen.strategic_reading.sources import freeze
        try:
            diag = freeze(args.source, key, args.output / 'input-cache')
        except FileNotFoundError:
            errors.append([key, '缺少原生快照'])
            continue
        raw_path = diag / 'decisions.jsonl.gz'
        a, b, c, _ = census(viewer)
        vocabulary.update(a)
        fields.update(b)
        stop_counts.update(c)
        # 两处已知缺陷按整个房间跳过；同一房间全部原生步一并排除。
        bad_steps = set()
        for room in viewer['rooms']:
            if pages.bad_room(key, room):
                blocked_rooms.append([key, room['room']])
                bad_steps.update(step for turn in room['turns'] for step in turn.get('native_steps', []))
        with gzip.open(raw_path, 'rt') as stream:
            raw_by_step = {row['step']: row for row in map(json.loads, stream)}
        for q in pages.dialogue_questions(viewer, raw_by_step):
            page_pool.add(split, {'seed': seed, 'character': character, 'act': 0, 'source': str(file)}, q)
        if execution_counts[character, split] < args.execution_per_role_split:
            from datagen.strategic_reading.execution import questions
            try:
                for q in questions(args.source, viewer, adapter, args.output / 'clone-hosts', diagnostics=diag):
                    page_pool.add(split, {'seed': seed, 'character': character, 'act': 1, 'source': str(raw_path)}, q)
                execution_counts[character, split] += 1
            except (ValueError, RuntimeError, KeyError, AttributeError) as exc:
                errors.append([key, '克隆执行', type(exc).__name__, str(exc)])
        acts_seen = set()
        with gzip.open(raw_path, 'rt') as stream:
            for ri, line in enumerate(stream):
                row = json.loads(line)
                if row.get('in_combat') or row.get('step') in bad_steps or pages.bad_raw(row):
                    continue
                act = row['map']['act'] + 1
                graph = adapter.graph(row, set())
                mid = graph_digest(graph)
                previous = map_splits.setdefault(mid, split)
                if previous != split:
                    errors.append([key, row['step'], '与另一侧重复地图，跳过'])
                    continue
                if act not in acts_seen:
                    acts_seen.add(act)
                    real_maps.append((split, graph, {'seed': seed, 'character': character, 'act': act, 'map_id': mid, 'origin': 'real'}))
                if ri % args.page_stride and row['decision'] in {'EVENT', 'MAP'}:
                    continue
                meta = {'seed': seed, 'character': character, 'act': act, 'source': str(raw_path), 'step': row['step'], 'map_id': mid}
                try:
                    for q in pages.page_questions(adapter, row):
                        page_pool.add(split, meta, q)
                except (ValueError, KeyError, TypeError, AssertionError) as exc:
                    errors.append([key, row['step'], type(exc).__name__, str(exc)])
        sources.append({'key': key, 'seed': seed, 'split': split, 'character': character, 'sha256': hashlib.sha256(file.read_bytes()).hexdigest()})
        print(f'读页 {index + 1}/{len(files)} 候选{sum(page_pool.seen.values())} 耗时{time.monotonic()-started:.0f}s', flush=True)
    for split, graph, meta in real_maps:
        try:
            for q in maps.questions(graph):
                map_pool.add(split, meta, q)
        except (ValueError, KeyError, TypeError, AssertionError) as exc:
            errors.append([meta['seed'], '真实地图', type(exc).__name__, str(exc)])
    roles = ['Ironclad', 'Silent', 'Defect', 'Regent', 'Necrobinder']
    synthetic = []
    for i in range(args.generated_maps):
        # 15张为一轮：五角色×三幕；每第十轮用独立种子给考试。
        act = i % 3 + 1
        role = roles[i // 3 % 5]
        seed = args.generated_seed_start + i
        if str(seed) in excluded:
            continue
        split = assignments.get(str(seed), 'exam' if i // 15 % 10 == 0 else 'train')
        assignments[str(seed)] = split
        graph = maps.generated(seed, role, act)
        mid = graph_digest(graph)
        if mid in map_splits and map_splits[mid] != split:
            continue
        map_splits[mid] = split
        meta = {'seed': str(seed), 'character': role.upper(), 'act': act, 'map_id': mid, 'origin': 'generated'}
        synthetic.append({**meta, 'split': split})
        try:
            for q in maps.questions(graph):
                map_pool.add(split, meta, q)
        except (ValueError, KeyError, TypeError, AssertionError) as exc:
            errors.append([str(seed), '生成地图', type(exc).__name__, str(exc)])
        print(f'读图 {i + 1}/{args.generated_maps} 候选{sum(map_pool.seen.values())}', flush=True)
    audit: dict[str, Any] = {'split_manifest': str(args.split_manifest) if args.split_manifest else None, 'seed_assignments': assignments, 'sources': sources, 'synthetic_maps': synthetic, 'excluded_rooms': blocked_rooms,
             'vocabulary': dict(vocabulary), 'fields': dict(fields), 'stops': dict(stop_counts), 'errors': errors}
    (args.output / 'development_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    examples = []
    for name, pool in [('page', page_pool), ('map', map_pool)]:
        stats, ex = publish(pool, name, args.output, args.train, args.exam, weights, args.tokenizer)
        audit[name] = stats
        examples.extend(ex)
    (args.output / 'summary.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    (args.output / 'samples100.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2))
    print(json.dumps({name: {split: audit[name]['splits'][split]['count'] for split in ('train', 'exam')} for name in ('page', 'map')}), flush=True)


if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    main()
