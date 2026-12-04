"""从冻结整局量产后果题；按答案和角色进阶轮换，同页限两题。"""
import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.build import digest, replay
from datagen.combat_tools.collect import init_worker, rows, write_line
from datagen.combat_tools.page_consequences import (
    TITLES,
    actual,
    end_game,
    played,
    potions,
    route,
)
from datagen.combat_tools.page_vocab import extract

FAMILIES = set(range(1, 13))
MARKERS = {9: r'金币\d+→\d+', 10: '敌方行动:|未执行:|停在: 抽到新牌', 12: '触发 .+?：'}


def collect(job):
    path, cache, reviewed = job
    dest = cache / (path.stem + '.jsonl.gz')
    if dest.exists():
        return dest
    part = dest.with_suffix('.partial')
    with gzip.open(part, 'wt', compresslevel=2, encoding='utf-8') as stream:
        for meta, game, raw in replay(path, refresh=True):
            rid = f'{path.stem}/{game.row["fight"]}/{raw["segment"]}'
            if rid in reviewed:
                continue
            board = game.board
            plain = board.page.text(game.label(), opening='opening' in raw)
            families = {k for k, pat in MARKERS.items() if re.search(pat, raw['return'])}
            candidates = [(q, q.rendered or raw['return']) for q in actual(game, raw, families)] if families else []
            if not board.choice_kind and not board.suspended:
                # 一页只枚举一次反事实；过程中保留少量复合效果，避免某个手牌独占。
                offered = list(played(game, {1, 2, 3, 4}))
                candidates.extend((q, plain) for q in offered)
                candidates.extend((q, plain) for q in end_game(game, {3, 4, 5, 6, 7}))
                candidates.extend((q, plain) for q in potions(game))
                if 'opening' in raw:
                    candidates.extend((q, plain) for q in route(plain))
            if not candidates:
                continue
            by_page = defaultdict(set)
            for q, page in candidates:
                if q.family == 8 and '满栏' in q.words:
                    continue  # 尚无核验通过的满栏再获药水样例。
                question = q.question
                if '/' in q.answer and q.family in {1, 2, 3, 4, 6, 7, 10, 11, 12} and '作答' not in question and q.family != 8:
                    question += '按提问顺序作答。'
                by_page[page].add((q.family, q.words, question, q.answer))
            for page, questions in by_page.items():
                ident = f'{rid}/{raw["number"]}/{digest(page):016x}'
                stream.write(json.dumps([ident, meta['character'], meta['ascension'], page, sorted(questions)], ensure_ascii=False) + '\n')
    part.replace(dest)
    return dest


def sample(items, used, target, forbidden, *, train):
    """稀少词优先占位，再按题型内角色×进阶与答案的已取数量轮换。"""
    buckets = defaultdict(list)
    available = defaultdict(set)
    for family, page, q, a, words, stratum, ident in items:
        if page in forbidden:
            continue
        buckets[family, stratum, a].append((page, q, words, ident))
        for w in words:
            available[w].add((page, q))
    for key, bucket in buckets.items():
        bucket.sort(key=lambda x: digest(f'{x[3]}/{x[1]}'), reverse=True)
    counts, words, strata, answers = Counter(), Counter(), Counter(), Counter()
    kept = []
    seen = set()
    ambiguous = Counter()
    conflicting = {}
    for f, page, q, a, *_ in items:
        key = (page, q)
        if key in conflicting and conflicting[key] != a:
            ambiguous[key] += 1
        conflicting[key] = a
    for f in sorted(FAMILIES, key=lambda x: sum(len(v) for k, v in buckets.items() if k[0] == x)):
        keys = [k for k in buckets if k[0] == f]
        while counts[f] < target and keys:
            key = min(keys, key=lambda k: (strata[f, k[1]], answers[f, k[2]], digest(repr(k))))
            bucket = buckets[key]
            page, q, tags, ident = bucket.pop()
            if not bucket:
                keys.remove(key)
            if used[page] >= 2 or (page, q) in seen or (page, q) in ambiguous:
                continue
            kept.append((f, page, q, key[2], tags, ident))
            seen.add((page, q))
            counts[f] += 1
            strata[f, key[1]] += 1
            answers[f, key[2]] += 1
            words.update(tags)
            used[page] += 1
    if train:
        for key, bucket in buckets.items():
            for page, q, tags, ident in bucket:
                if used[page] >= 2 or (page, q) in seen or (page, q) in ambiguous or not any(words[w] < min(200, len(available[w])) for w in tags):
                    continue
                kept.append((key[0], page, q, key[2], tags, ident))
                seen.add((page, q))
                words.update(tags)
                used[page] += 1
    return kept, {w: len(v) for w, v in available.items()}


def page_of(row):
    # v1 由公开页加单行问题组成。
    return row['messages'][0]['content'].rsplit('\n', 1)[0]


def load_candidates(paths):
    pages = {}
    items = []
    for path in paths:
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                i, role, asc, text, qs = json.loads(line)
                key = digest(text)
                pages[key] = text
                items.extend((f, key, q, a, tuple(ws), f'{role}/A{asc}', i) for f, ws, q, a in qs)
    return pages, items


def build(args):
    sources = json.loads((args.tools / 'sources.json').read_text())
    files = {p.name: p for root in args.roots for p in root.glob('*.jsonl')}
    groups = {s: sources[k] for s, k in [('train', 'runs'), ('holdout', 'holdout_runs')]}
    if set(groups['train']) & set(groups['holdout']):
        raise ValueError('来源整局重叠')
    review = set(sources.get('review_rounds', ()))
    args.cache.mkdir(parents=True, exist_ok=True)
    jobs = [(files[name], args.cache, review) for names in groups.values() for name in names]
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn'), initializer=init_worker) as p:
        for i, _ in enumerate(p.map(collect, jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print(f'后果题已核对 {i}/{len(jobs)} 局', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    seen_pages = set()
    legacy = {s: list(rows(args.previous / f'{s}.jsonl')) for s in groups}
    for s in ('holdout', 'train'):
        pages, candidates = load_candidates([args.cache / (Path(n).stem + '.jsonl.gz') for n in groups[s]])
        # 旧题原样合入；同页剩下的配额才用于新题。
        assigned = Counter(digest(page_of(row)) for row in legacy[s])
        picked, available = sample(candidates, assigned, args.target if s == 'train' else args.holdout, seen_pages, train=s == 'train')
        count, coverage, frequency = Counter(), Counter(), Counter()
        family_answers = defaultdict(Counter)
        dest = args.output / f'{s}.jsonl'
        part = dest.with_suffix('.partial')
        with part.open('w', encoding='utf-8') as out:
            for row in legacy[s]:
                write_line(out, row)
            for f, page, q, a, words, i in picked:
                d = i.split('/')[0].split('-')
                count[TITLES[f-1]] += 1
                coverage.update(words)
                frequency[f'{d[1]}/{d[2]}'] += 1
                family_answers[TITLES[f-1]][a] += 1
                write_line(out, {'id': f'{i}/后果/{digest(q):016x}', 'kind': 'page_qa', 'subtype': TITLES[f-1], 'split': s,
                                 'tools': [], 'supervise': [1], 'words': words,
                                 'messages': [{'role': 'user', 'content': pages[page] + '\n' + q}, {'role': 'assistant', 'content': a}]})
        if s == 'holdout':
            seen_pages.update(assigned)
        part.replace(dest)
        vocabulary = Counter()
        for text in pages.values():
            vocabulary.update(extract(text))
        summaries[s] = {'旧题': len(legacy[s]), '后果题': count, '词覆盖': coverage, '可用候选词上限': available,
                        '页中结构词': vocabulary, '角色进阶': frequency, '答案频数': family_answers,
                        '低于200': {w: [coverage[w], available.get(w, 0)] for w in sorted(vocabulary.keys() | available.keys()) if coverage[w] < 200}}
        print(s, dict(count), flush=True)
    (args.output / 'summary.json').write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('tools', 'previous', 'cache', 'output'):
        p.add_argument(key, type=Path)
    p.add_argument('roots', type=Path, nargs='+')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--target', type=int, default=2500)
    p.add_argument('--holdout', type=int, default=200)
    build(p.parse_args())


if __name__ == '__main__':
    main()
