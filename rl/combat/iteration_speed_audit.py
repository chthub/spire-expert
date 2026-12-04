"""只读第 1 轮落盘数据，估计配比、上下文及 K 的边际。"""
import argparse
import json
import pickle
import random
from pathlib import Path
from statistics import mean, quantiles

from rl.combat.iteration_score import outcome, pick
from train.sft.combat_tools_stable_data import grouped_plan


def distribution(values):
    q1, med, q3 = quantiles(values, n=4, method='inclusive')
    return {'n': len(values), 'mean': mean(values), 'min': min(values), 'q1': q1, 'median': med, 'q3': q3, 'max': max(values)}


def training(directory):
    meta = json.loads((directory / 'training-data.json').read_text())
    with (directory / 'features.pkl').open('rb') as stream:
        vectors, _ = pickle.load(stream)  # 同机训练缓存，仅用于统计。
    rl, mcts = meta['rows']['RL'], meta['rows']['MCTS']
    lengths = [len(v['input_ids']) for v in vectors]
    masks = [v['completion_mask'] for v in vectors]
    supervised = [sum(mask[1:]) for mask in masks]
    trimmed = [next((i + 1 for i in range(len(mask)-1, 0, -1) if mask[i]), len(mask)) for mask in masks]
    plan = list(grouped_plan(lengths, 1))
    batches = [ids for group in plan for ids in group]
    padded = sum(len(ids)*max(lengths[i] for i in ids) for ids in batches)
    selectors = {'RL': slice(0, rl), 'MCTS': slice(rl, rl + mcts), '读页题': slice(rl + mcts, None)}
    stats = {name: {'rows': len(lengths[span]), 'tokens': sum(lengths[span]), 'supervised': sum(supervised[span]),
                    'tail_tokens': sum(lengths[span])-sum(trimmed[span])} for name, span in selectors.items()}
    alternative = {}
    for fraction in (0, .5, 1):
        # 按原示范抽取顺序保留约指定监督量，只估步数，不生成训练集。
        subset = []
        seen = 0
        for j in range(rl, rl+mcts):
            if seen >= meta['supervised']['MCTS'] * fraction:
                break
            subset.append(lengths[j])
            seen += supervised[j]
        for qa in (False, True):
            subset_plan = list(grouped_plan(lengths[:rl] + subset + (lengths[rl+mcts:] if qa else []), 1))
            alternative[f'{fraction}-{qa}'] = {'steps': len(subset_plan), 'mcts_supervised': seen}
    return {'by_source': stats, 'variants': alternative, 'steps': len(plan), 'padded': padded, 'real': sum(lengths),
            'trimmed_same_batch_padded': sum(len(ids)*max(trimmed[i] for i in ids) for ids in batches),
            'supervised': sum(supervised), 'long_microbatches': sum(len(ids)*max(lengths[i] for i in ids) > 4096 for ids in batches),
            'longest_microbatch': max(len(ids)*max(lengths[i] for i in ids) for ids in batches),
            'padded_per_microbatch': distribution([len(ids)*max(lengths[i] for i in ids) for ids in batches])}


def sampling(directory, repeats=20):
    groups = json.loads((directory / 'sample-plan.json').read_text())['groups']
    runs = [[json.loads((directory / 'sample' / 'metrics' / f'{g["id"]}-r{i}.json').read_text()) for i in range(8)] for g in groups]
    result = {}
    for k in (4, 6, 8):
        deltas, common_deltas, counts, selected_groups, deaths, zero = [], [], [], [], 0, 0
        for seed in range(repeats if k < 8 else 1):
            rng = random.Random(seed)
            mark = len(deltas)
            covered = 0
            for group in runs:
                candidates = rng.sample(group, k) if k < 8 else group
                mid = mean(r['parts']['enemy_loss'] for r in candidates)
                base = mean(r['parts']['enemy_loss'] for r in group)
                _, _, selected = pick(candidates)
                covered += bool(selected)
                for _, r in selected:
                    hp = r['parts']['enemy_loss']
                    deltas.append(mid - hp)
                    common_deltas.append(base - hp)
                    deaths += outcome(r['result']) == 'loss'
                    zero += hp == 0
            counts.append(len(deltas) - mark)
            selected_groups.append(covered)
        result[k] = {'counts': counts, 'covered': selected_groups, 'damage_saved': distribution(deltas),
                     'vs_k8_group_mean': distribution(common_deltas), 'deaths': deaths, 'zero_damage': zero}
    request_counts = [r['result']['requests'] for group in runs for r in group]
    return {'resampling': result, 'requests': distribution(request_counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round_path', type=Path)
    p = parser.parse_args().round_path
    print(json.dumps({'training': training(p / 'train'), 'sampling': sampling(p)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
