"""独立核对冻结入场签名、梯度等效和批次分配。"""
import argparse
import hashlib
import math
from pathlib import Path
from statistics import mean

from datagen.combat_tools.collect import KEYS, rows
from eval.combat_tools_stage1 import seven
from harness.compare_knowledge import pick
from scripts.combat_decision_trace import read_entries
from train.sft.combat_27b_data import KNOW, ROOT, read
from train.sft.combat_27b_train import assign, micro_cost
from train.sft.combat_mixed_data import dump, load, make_plan


def entrances():
    import sts2_rs

    from scripts.combat_turn_preview import Preview, run_action

    entries = read_entries(KEYS.parent / 'entries', KEYS.read_text().split())
    signs = set()
    for key in pick(entries):
        row = entries[key][0]
        info = row['rm']
        rm = sts2_rs.RunManager(seed=info['seed'], character=row['character'], ascension_level=info['ascension'],
                                game_version=info['game_version'])
        rm.debug_enter_combat(sts2_rs.state_from_dict(row['state']), row['room_type'])
        board = Preview(row).board(rm.combat_state(), [run_action(a) for a in rm.available_actions()])
        page = board.page.text(f'第{board.view["turn"]}回合', opening=True).partition('\n')[2]
        signs.add(hashlib.sha256(page.encode()).hexdigest())
    training = {r['metadata']['entrance'] for r in rows(KNOW / 'qa.jsonl') if 'entrance' in r['metadata']}
    result = {'frozen': len(pick(entries)), 'frozen_signatures': len(signs), 'training_signatures': len(training),
              'overlap': len(signs & training)}
    if result != {'frozen': 35, 'frozen_signatures': 35, 'training_signatures': 501, 'overlap': 0}:
        raise ValueError(f'冻结战斗的公开入场隔离未通过：{result}')
    return result


def projections(root):
    data, _, _ = load(root / 'features.pkl')
    spec = read(root / 'plan.json')['recipes']
    result = {}
    for epoch, options in spec.items():
        mixed, plan, _ = make_plan(data, options['recipe'])
        lengths = [len(r['input_ids']) for r in mixed]
        costs = [[micro_cost(m, lengths) for m in step] for step in plan]
        for world in (4, 6, 7, 8):
            for method in ('balanced', 'cyclic'):
                critical = [max(sum(step[i] for i in g) for g in assign(step, world, method)) for step in costs]
                result[f'{epoch}-{world}-{method}'] = {'mean': mean(critical), 'seven': seven(critical)}
    return result


def delta(a, b):
    import torch

    av, bv = (torch.load(p, weights_only=True, map_location='cpu', mmap=True) for p in (a, b))
    norm_a = norm_b = dot = diff = 0.
    for a0, b0 in zip(av.split(2**20), bv.split(2**20), strict=True):
        u, v = a0.double(), b0.double()
        norm_a += float(u.dot(u))
        norm_b += float(v.dot(v))
        dot += float(u.dot(v))
        d = u - v
        diff += float(d.dot(d))
    return {'relative_l2': math.sqrt(diff / norm_a), 'cosine': dot / math.sqrt(norm_a * norm_b)}


def gradients(root):
    base = root / 'repeat-1'
    checked = (1, 3)
    refs = {step: sorted(base.glob(f'grad-{step}-*.pt')) for step in checked}
    repeat = {step: delta(*ref) for step, ref in refs.items() if len(ref) == 2}
    metrics = {}
    accepted = {'1': len(repeat) == len(checked)}
    for world in (4, 6, 7, 8):
        compare = {}
        check = []
        for step in checked:
            folder = root / f'fixed-{world}'
            files = sorted(folder.glob(f'grad-{step}-*.pt')) or [folder / f'grad-{step}.pt']
            if step not in repeat or not files[0].exists() or not (folder / 'done.json').exists():
                continue
            compare[step] = delta(refs[step][0], files[0])
            # “噪声量级”按同批单卡重算的两倍为上限；完整报告误差原值。
            check.append(compare[step]['relative_l2'] <= 2 * repeat[step]['relative_l2'])
        metrics[str(world)] = compare
        accepted[str(world)] = len(check) == len(checked) and all(check)
    return {'accepted': accepted, 'single_repeat': repeat, 'cross_card': metrics}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('check', choices=('entrances', 'projections', 'gradients'))
    p.add_argument('--root', type=Path, default=ROOT)
    cfg = p.parse_args()
    result = {'entrances': lambda: entrances(), 'projections': lambda: projections(cfg.root),
              'gradients': lambda: gradients(cfg.root)}[cfg.check]()
    dump(cfg.root / ('gradient-acceptance.json' if cfg.check == 'gradients' else f'{cfg.check}.json'), result)
    print(result)
