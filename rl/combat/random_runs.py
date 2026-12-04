"""保留现成整局采集，只在局外牌相关候选中均匀采样。"""
import argparse
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from datagen.combat_tools import collect
from rl.combat.pool import seed_of
from sim.env import Teacher

KINDS = {'pick_card_reward', 'shop_buy_card', 'shop_remove_card', 'remove_deck_card', 'upgrade_deck_card', 'smith_card'}


def randomized_action(preferred, legal, rng):
    kind = preferred['action']
    if kind not in KINDS or (kind == 'smith_card' and preferred.get('idx') is None):
        return preferred
    choices = [a for a in legal if a['action'] == kind and (kind != 'smith_card' or a.get('idx') is not None)]
    return rng.choice(choices) if choices else preferred


def run(job):
    destination, seed, character, ascension = job
    rng = random.Random(seed_of('random-run', seed, character, ascension))

    class RandomTeacher(Teacher):
        def step(self, env):
            # 在副本里取得同一战略的动作类别；实局只执行选定的动作。
            import copy

            trial = copy.copy(env)
            trial.rm = env.rm.clone()
            rec = super().step(trial)
            if rec is None:
                return None
            action = randomized_action(rec['action'], env.legal_actions(), rng)
            env.rm.set_record_combat_triggers(False)
            if env.step(action) not in {'advanced', 'run_over'}:
                raise ValueError(f'局外动作拒绝执行：{action["action"]}')
            return {'action': action}

    with patch('sim.env.Teacher', RandomTeacher):
        return collect.collect((destination, seed, character, ascension, True, False), turn_protocol=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--workers', type=int, default=18)
    args = p.parse_args()
    out = args.root / 'random-runs'
    out.mkdir(exist_ok=True)
    excluded, _, _ = collect.exclusion()
    jobs = [(out, seed, c, a) for seed in range(3500, 3508) for a in collect.ASCENSIONS
            for c in collect.CHARACTERS if (c, seed) not in excluded]
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn'), initializer=collect.init_worker) as pool:
        futures = {pool.submit(run, job): job[1:] for job in jobs}
        for fut in as_completed(futures):
            try:
                print(fut.result(), flush=True)
            except Exception as exc:  # noqa: BLE001  单局失败不阻塞其他来源整局。
                print(f'{futures[fut]} {type(exc).__name__}：{exc}', flush=True)


if __name__ == '__main__':
    main()
