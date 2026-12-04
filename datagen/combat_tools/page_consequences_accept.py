"""验收合并后的读页题，按直接考查词提供留出索引。"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from datagen.combat_tools.build import digest
from datagen.combat_tools.collect import rows
from datagen.combat_tools.page_consequences import TITLES
from datagen.combat_tools.page_consequences_build import page_of


def verify(tools, qa):
    sources = json.loads((tools / 'sources.json').read_text())
    train_runs, holdout_runs = (set(sources[k]) for k in ('runs', 'holdout_runs'))
    if train_runs & holdout_runs:
        raise ValueError('训练和留出含同一整局')
    seen, indexes, taken_runs, reports = set(), defaultdict(list), defaultdict(set), {}
    for split, runs in (('holdout', holdout_runs), ('train', train_runs)):
        keys, pages, counts, tags = set(), Counter(), Counter(), Counter()
        strata = defaultdict(Counter)
        for r in rows(qa / f'{split}.jsonl'):
            key = r['id']
            run = key.split('/')[0] + '.jsonl'
            if run not in runs or key in keys or r['split'] != split:
                raise ValueError(f'{key} 重复或切分不一致')
            keys.add(key)
            taken_runs[split].add(run)
            page = digest(page_of(r))
            pages[page] += 1
            if pages[page] > 2 or page in seen:
                raise ValueError(f'{key} 同页题数超限或跨切分')
            if '/后果/' not in key:
                continue
            counts[r['subtype']] += 1
            strata[r['subtype']][run.split('-', 1)[1].removesuffix('.jsonl')] += 1
            tags.update(r['words'])
            if split == 'holdout':
                for word in r['words']:
                    indexes[word].append(key)
        seen.update(pages)
        target = 200 if split == 'holdout' else 2500
        reports[split] = {'后果题': dict(counts), '直接考查词': dict(tags), '角色进阶': strata,
                          '题型不足': {k: counts[k] for k in TITLES if counts[k] < target},
                          '页数': len(pages), '使用整局数': len(taken_runs[split])}
    (qa / 'holdout_by_word.json').write_text(json.dumps(indexes, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (qa / 'acceptance.json').write_text(json.dumps(reports, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tools', type=Path)
    p.add_argument('qa', type=Path)
    a = p.parse_args()
    verify(a.tools, a.qa)


if __name__ == '__main__':
    main()
