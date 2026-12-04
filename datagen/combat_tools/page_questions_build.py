"""按整局留出，按答案分层，从公开回合页构建读页题。"""
import argparse
import gzip
import heapq
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.build import digest, replay
from datagen.combat_tools.collect import init_worker, rows, write_line
from datagen.combat_tools.page_questions_preview import KINDS, questions
from datagen.combat_tools.v1 import fingerprint


def cache_run(job):
    src, dest = job
    stamp = fingerprint(src) | {'questions_schema': 1}
    if dest.exists():
        with gzip.open(dest, 'rt', encoding='utf-8') as stream:
            if json.loads(next(stream)) == stamp:
                return dest, None
    part = dest.with_suffix('.partial')
    try:
        with gzip.open(part, 'wt', encoding='utf-8', compresslevel=2) as out:
            out.write(json.dumps(stamp) + '\n')
            for _, game, raw in replay(src, refresh=True):
                offered = list(questions(game, raw))
                if not offered:
                    continue
                opening = 'opening' in raw
                page = game.board.page.text(game.label(), opening=opening)
                ident = f'{src.stem}/{game.row["fight"]}/{raw["segment"]}/{raw["number"]}'
                out.write(json.dumps((ident, page, offered), ensure_ascii=False, separators=(',', ':')) + '\n')
    except ValueError as exc:
        part.unlink(missing_ok=True)
        return None, f'{src.name}：{exc}'
    part.replace(dest)
    return dest, None


def limits(kind, answer, target):
    if kind == 3 and answer == '能':
        return target // 2
    if kind == 7 and answer == '1/0/可能':
        return target * 2 // 5
    return target


def select(pools, target, *, all_pincer=False):
    """最多两题指同一公开页；稀少的夹击优先占位。"""
    pages, counts = Counter(), Counter()
    selections = []
    for kind in (6, 5, 1, 8, 2, 4, 3, 7):
        queues = {a: sorted(bucket) for (k, a), bucket in pools.items() if k == kind}
        quota = sum(map(len, queues.values())) if kind == 6 and all_pincer else target
        counts[kind] = 0
        chosen = Counter()

        def take(answer, queues=queues, chosen=chosen, kind=kind):
            queue = queues[answer]
            while queue:
                _, ident, key, q = heapq.heappop(queue)
                if pages[key] >= 2:
                    continue
                pages[key] += 1
                counts[kind] += 1
                chosen[answer] += 1
                selections.append((kind, answer, ident, key, q))
                return True
            return False

        # 二元可打性先保留一半正例；负例再按缺量或限制均衡。
        if kind == 3 and '能' in queues:
            for _ in range(target // 2):
                if not take('能'):
                    break
        while counts[kind] < quota:
            progress = False
            for answer in sorted(queues):
                if chosen[answer] < limits(kind, answer, quota) and take(answer):
                    progress = True
                if counts[kind] == quota:
                    break
            if not progress:
                break
    return selections, counts


def build(dataset, cache, roots, output, workers, target, holdout):
    sources = json.loads((dataset / 'sources.json').read_text())
    sets = {'train': set(sources['runs']), 'holdout': set(sources['holdout_runs'])}
    if sets['train'] & sets['holdout']:
        raise ValueError('读页题两侧整局文件重叠')
    files = {p.name: p for base in roots for p in base.glob('*.jsonl')}
    cache.mkdir(parents=True, exist_ok=True)
    collected = {}
    jobs = [(files[name], cache / (name + '.gz')) for name in sorted(sets['train'] | sets['holdout'])]
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'), initializer=init_worker) as pool:
        for i, (path, error) in enumerate(pool.map(cache_run, jobs), 1):
            if error:
                raise ValueError(error)
            collected[path.name.removesuffix('.gz')] = path
            if i % 25 == 0 or i == len(jobs):
                print(f'读页题通过 {i}/{len(jobs)} 局', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    indexes = {}
    examples = {}
    holdout_pages = set()
    reviewed = set(sources.get('review_rounds', ()))
    for split, n in [('holdout', holdout), ('train', target)]:
        pools = defaultdict(list)
        all_pages = {}
        for source in sorted(sets[split]):
            with gzip.open(collected[source], 'rt', encoding='utf-8') as stream:
                next(stream)
                for line in stream:
                    ident, page, offered = json.loads(line)
                    if ident.rsplit('/', 1)[0] in reviewed:
                        continue
                    page_id = digest(page)
                    if page_id in holdout_pages:
                        continue
                    all_pages[page_id] = page
                    for kind, q, a, _ in offered:
                        bucket = pools[kind, a]
                        # 每个答案保留随机优先级最好的若干候选，避免常见答案吞掉内存。
                        item = (-digest(f'{ident}/{kind}/{q}'), ident, page_id, q)
                        cap = (n * 3 if kind in (3, 6, 7) else max(240, n // 2))
                        if len(bucket) < cap:
                            heapq.heappush(bucket, item)
                        elif item > bucket[0]:
                            heapq.heapreplace(bucket, item)
        picked, counts = select(pools, n, all_pincer=split == 'train')
        if any(c != n for k, c in counts.items() if split == 'holdout' or k != 6) or not counts[6]:
            raise ValueError(f'{split} 题量不足：{counts}')
        dest = output / f'{split}.jsonl'
        answers = defaultdict(Counter)
        part = dest.with_suffix('.partial')
        with part.open('w', encoding='utf-8') as out:
            for kind, a, ident, key, q in picked:
                title = KINDS[kind-1]
                answer = {'id': f'{ident}/{kind}/{digest(q):016x}', 'kind': 'page_qa', 'subtype': title, 'split': split,
                          'tools': [], 'supervise': [1], 'messages': [{'role': 'user', 'content': all_pages[key] + '\n' + q},
                                                                     {'role': 'assistant', 'content': a}]}
                write_line(out, answer)
                answers[title][a] += 1
        part.replace(dest)
        indexes[split] = {title: {'n': hist.total(), 'answers': hist} for title, hist in answers.items()}
        if split == 'holdout':
            holdout_pages.update(key for _, _, _, key, _ in picked)
            for row in rows(dest):
                group = examples.setdefault(row['subtype'], [])
                if len(group) < 2:
                    group.append(row['messages'])
    summary = {'counts': indexes, 'examples': examples, 'source_runs': {k: sorted(s) for k, s in sets.items()}}
    (output / 'summary.partial').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / 'summary.partial').replace(output / 'summary.json')
    print({k: {t: v['n'] for t, v in info.items()} for k, info in indexes.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('roots', type=Path, nargs='+')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--target', type=int, default=3000)
    p.add_argument('--holdout', type=int, default=200)
    a = p.parse_args()
    build(a.dataset, a.cache, a.roots, a.output, a.workers, a.target, a.holdout)


if __name__ == '__main__':
    main()
