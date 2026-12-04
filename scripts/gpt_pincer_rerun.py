"""按冻结入场重打帝皇蟹及五个小样；只经官方适配器发送公开局面。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path

from harness.combat import Combat, enter
from harness.external_eval import ENTRIES, battle
from harness.loop import Config
from harness.openai_official import MODEL, public_check
from harness.policies import ascii_schemas
from harness.run_combat import entry_hash, read_trace
from harness.tools import REGISTRY
from scripts.combat_decision_trace import configure, read_entries
from scripts.combat_turn_preview import MAX_CALLS_PER_TURN, SYSTEM

ROOT = release_path('GPT_PINCER_RERUN_LOCAL_EXTERNAL', 'local/external')
BOSS = 'A_Defect_00_16'
SEEDS = (913, 914)
PILOT = ('A_Defect_08_04', 'A_Ironclad_09_16', 'A_Necrobinder_02_08', 'A_Regent_01_00', 'A_Silent_02_04')
OLD_LINE = '敌方攻击合计未扣格挡。'
NEW_LINE = '敌方攻击合计未扣格挡；夹击时按当前朝向显示。'


def frozen_registry() -> dict:
    registry = dict(REGISTRY)
    schema, call = registry['百科']
    schema = deepcopy(schema)
    schema['function']['description'] = schema['function']['description'].removesuffix('【】内的词可继续查询。')
    registry['百科'] = schema, call
    return registry


def replay_battle(task: tuple) -> dict:
    # 单场进程内沿用原 API 工具说明；应用层百科仍返回新版正文。
    original = dict(REGISTRY)
    try:
        REGISTRY.update(frozen_registry())
        return battle(task)
    finally:
        REGISTRY.update(original)


def tasks(root: Path) -> list[tuple]:
    rows = read_entries(ENTRIES, [BOSS, *PILOT])
    config = Config(ascii_names=True)
    if config.calls_per_turn != 30:
        raise ValueError('回合上限不是30次')
    system = SYSTEM.replace(f'最多调用{MAX_CALLS_PER_TURN}次', '最多调用30次')
    tools = ascii_schemas([schema for schema, _ in frozen_registry().values()])
    for group, seed, entry in [('high', s, BOSS) for s in SEEDS] + [('pilot', 913, e) for e in PILOT]:
        raw = rows[entry][0]
        header, first, *_ = read_trace(root / group / f'{seed}-{entry}.jsonl')
        if (header['entry_hash'], header['model'], header['reasoning_effort'], header['reasoning_summary']) != (
            entry_hash(raw), MODEL, 'high', 'auto',
        ):
            raise ValueError(f'冻结入场或模型配置不一致：{entry}／{seed}')
        if first['messages'][0]['content'].replace(OLD_LINE, NEW_LINE) != system:
            raise ValueError('本轮 system 有未登记的改动')
        if first['tools'] != tools:
            raise ValueError('本轮工具定义与原批次不同')
        game = Combat(enter(raw, seed), raw)
        public_check([system, game.board.page.text(game.label(), opening=True), tools])
    return [
        (root / 'pincer-v2' / f'第{rep}遍', rows[BOSS][0], seed, 'high')
        for rep in range(1, 4) for seed in SEEDS
    ] + [(root / 'pilot-v2', rows[entry][0], 913, 'high') for entry in PILOT]


def run(root: Path, workers: int) -> int:
    configure()
    queued = iter(tasks(root))
    print('冻结入场、system、工具定义与公开开场校验通过', flush=True)
    failed = False
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        running = {}

        def fill() -> None:
            while not failed and len(running) < workers and (task := next(queued, None)) is not None:
                directory, row, seed, _ = task
                label = f'{directory.relative_to(root)}/{seed}-{row["key"]}'
                print(f'开始 {label}', flush=True)
                running[pool.submit(replay_battle, task)] = label

        fill()
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                label = running.pop(future)
                result = future.result()
                print(f'结束 {label}：{result["stop"]}；{result.get("outcome")}；请求{result.get("requests", 0)}', flush=True)
                failed |= result['stop'] == '接口失败'
            fill()
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    return run(args.root, args.workers)


if __name__ == '__main__':
    raise SystemExit(main())
