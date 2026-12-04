"""清点百科空壳、GPT 查询和知识导出增量；不输出原始对话。"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from scripts.export_combat_encyclopedia import PATH, data_rows
from scripts.replay_combat_encyclopedia import blocks
from sim import combat_encyclopedia as book

BASE = '5def571'
PLACEHOLDER = re.compile(r'^(?:无描述|描述未收录|暂无描述|未收录|TODO|[？?]+|只有列出的关键词效果|'
                         r'.+的能力|.+的状态|这是一个头环|这个生物有点不太对劲…+|死亡时，召唤…+某种东西|'
                         r'不能被打出的牌无法被打出)[。！]?$')
GENERIC_MOVE = '本次行动不攻击；睡眠或眩晕等状态的变化另行结算'


def is_shell(name: str, body: str) -> bool:
    plain = body.replace('【', '').replace('】', '').strip()
    return (not plain or plain.rstrip('。') == name or bool(PLACEHOLDER.fullmatch(plain))
            or bool(re.fullmatch(r'(?:见|参见|同)?【[^】]+】[。]?', body.strip())))


def shells(rows: list[dict]) -> list[tuple[str, str, str]]:
    found = []
    for row in rows:
        label, category, body = row['text'].split('|', 2)
        if category == '敌人':
            lines = body.splitlines()
            for line in lines[1:]:
                key, _, value = line.strip().partition('：')
                if key in ('开场', '被动机制'):
                    status, _, text = value.partition('：')
                    if key == '开场' and re.search(r'\d层$', status):
                        value = text
                    if is_shell(label, value):
                        found.append(('敌人' + key, label, line.strip()))
            continue
        if category == '卡牌':
            body = body.splitlines()[0].partition('；')[2]
        if is_shell(label, body) or (row['category'] == '招式' and body.replace('【', '').replace('】', '') == GENERIC_MOVE):
            owner = row['fields'].get('enemy')
            found.append((row['category'], f'{label}（{owner}）' if owner else label, body))
    return found


def queries(root: Path) -> tuple[dict[str, Counter], Counter, list]:
    batches: dict[str, Counter] = {}
    fights: Counter = Counter()
    repeated = []
    for path in sorted(root.rglob('*.jsonl')):
        batch = path.relative_to(root).parts[0]
        with path.open(encoding='utf-8') as f:
            header = json.loads(next(f))
            if not str(header.get('model', '')).startswith('gpt-'):
                continue
            fights[batch] += 1
            total = batches.setdefault(batch, Counter())
            turns: Counter = Counter()
            for line in f:
                row = json.loads(line)
                call = row.get('call')
                if row['type'] == 'request' and call and call[0] in {'百科', 'encyclopedia'}:
                    word = str(call[1].get('关键词', call[1].get('keyword', ''))).strip()
                    if word:
                        total[word] += 1
                        turns[row.get('segment'), row.get('round'), word] += 1
            repeated.extend((batch, str(path.relative_to(root)), segment, round_, word, n)
                            for (segment, round_, word), n in turns.items() if n >= 3)
    return batches, fights, repeated


def indexed(rows: list[dict]) -> dict[tuple, dict]:
    result = {}
    counts: Counter = Counter()
    for row in rows:
        key = (row['category'], row['fields'].get('id'), row['name'])
        counts[key] += 1
        result[(*key, counts[key])] = row
    return result


def ranked(counter: Counter) -> list[tuple[str, int]]:
    return sorted(counter.items(), key=lambda pair: (-pair[1], pair[0]))[:50]


def inspect(root: Path) -> dict:
    old = [json.loads(line) for line in subprocess.check_output(
        ['git', 'show', f'{BASE}:{PATH.relative_to(book.DB.parents[1])}'], text=True).splitlines()]
    new = data_rows()
    before, after = indexed(old), indexed(new)
    added = after.keys() - before.keys()
    removed = before.keys() - after.keys()
    changed = {k for k in before.keys() & after.keys() if before[k] != after[k]}
    batches, fights, repeated = queries(root)
    overall: Counter = Counter()
    for words in batches.values():
        overall.update(words)
    tops = {group: ranked(counter) for group, counter in {'合计': overall, **batches}.items()}
    union = {q for rows in tops.values() for q, _ in rows} | {row[-2] for row in repeated}
    return {'counts': [len(old), len(new)], 'added': [after[k] for k in sorted(added, key=str)],
            'removed': [before[k] for k in sorted(removed, key=str)],
            'changed': [[before[k], after[k]] for k in sorted(changed, key=str)],
            'shells_before': shells(old), 'shells_after': shells(new),
            'batches': {k: [fights[k], sum(v.values()), len(v)] for k, v in batches.items()},
            'top': tops, 'repeated': repeated,
            'replay': {q: blocks(book.encyclopedia(q)) for q in sorted(union)},
            'candidates': {q: book.encyclopedia(q).splitlines()[1:] for q in sorted(union)
                           if book.encyclopedia(q).startswith('无完全匹配')}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(args.root), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
