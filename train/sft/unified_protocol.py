"""27B 统一训练和评测共用的局外 system 与整局留出规则。"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import TypedDict


class SplitSummary(TypedDict):
    rooms: dict[str, int]
    seeds: dict[str, int]
    seed_overlap: int
    strategic_system: str
    rule: str

STRATEGIC_SYSTEM = '你在打《杀戮尖塔2》，用工具行动。\n每次调用一个工具，读结果再继续。'


def held_out(seed: str) -> bool:
    """使用数据中原样的种子字符串，不加角色、进阶，不改写大小写。"""
    if not isinstance(seed, str) or not seed:
        raise ValueError('需要非空的对局种子字符串')
    return int(hashlib.sha256(seed.encode('utf-8')).hexdigest(), 16) % 20 == 0


def reading_split_key(row):
    """独立生成地图使用地图 ID；真实对局题使用原始种子。"""
    return row['map_id'] if row.get('origin') == 'generated' else row['seed']


def reading_training_row(row):
    """读页与读图共用 SHA256 留出；考试集无条件排除。"""
    return row['split'] == 'train' and not held_out(reading_split_key(row))


def teacher_seed(index):
    """索引路径 runs/角色/进阶/种子/dialogue.json 中的种子。"""
    parts = Path(index['dialogue']).parts
    if len(parts) != 5 or parts[0] != 'runs' or parts[-1] != 'dialogue.json':
        raise ValueError(f'无法读取对局种子：{index}')
    return parts[-2]


def split_index(source: Path, output: Path) -> SplitSummary:
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    seeds = {'train': set(), 'holdout': set()}
    with source.open() as stream, (output / 'train-rooms.jsonl').open('w') as train, (
        output / 'holdout-rooms.jsonl'
    ).open('w') as validation:
        for line in stream:
            row = json.loads(line)
            if row['training_usable'] is not True:
                raise ValueError('训练入口包含不可用房间')
            seed = teacher_seed(row)
            split = 'holdout' if held_out(seed) else 'train'
            seeds[split].add(seed)
            counts[split] += 1
            (validation if split == 'holdout' else train).write(line)
    overlap = seeds['train'] & seeds['holdout']
    if overlap:
        raise ValueError(f'对局跨切分：{overlap}')
    summary: SplitSummary = {'rooms': dict(counts), 'seeds': {k: len(v) for k, v in seeds.items()},
               'seed_overlap': len(overlap), 'strategic_system': STRATEGIC_SYSTEM,
               'rule': 'int(SHA256(seed.encode("utf-8")).hexdigest(), 16) % 20 == 0'}
    (output / 'split.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(split_index(args.source, args.output), ensure_ascii=False))


if __name__ == '__main__':
    main()
