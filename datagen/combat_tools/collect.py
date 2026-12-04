"""从正常整局采集 harness 工具轨迹；按整局原子完成，可用局外动作和工具调用离线重放。"""

from release_config import path as release_path
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from harness.protocol import TURN_PROTOCOL_VERSION
from scripts.combat_decision_trace import OVERRIDES, configure

CHARACTERS = ('Ironclad', 'Silent', 'Defect', 'Regent', 'Necrobinder')
ASCENSIONS = (0, 5, 10)
SIMS, BOSS_SIMS = 1000, 4000
MAX_STEPS = 10000
KEYS = release_path('COLLECT_DATA_COMBAT_PRIOR_SWEEP_CLEAN_KEYS_TXT', 'data/combat_prior/sweep_clean_keys.txt')
V1_ENGINE = 'f79571bdc1e03746'


def write_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    stream.flush()


def rows(path):
    with path.open(encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def exclusion():
    from harness.compare_knowledge import pick
    from scripts.combat_decision_trace import read_entries

    keys = KEYS.read_text().split()
    if len(set(keys)) != 131 or len(keys) != 131:
        raise ValueError('评测清单须有 131 个不同入场')
    entries = read_entries(KEYS.parent / 'entries', keys)
    panel = pick(entries)
    if len(panel) != 35:
        raise ValueError('四模型对照须有 35 个入场')
    return {(row['character'], int(row['seed'])) for row, _ in entries.values()}, keys, panel


def init_worker():
    configure()
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'


def start(header):
    from sim.env import SpireEnv

    env = SpireEnv().reset(header['seed'], header['character'], header['ascension'], header['version'], mode='agent')
    env.rm.set_record_combat_log(True)
    env.rm.set_record_combat_triggers(True)
    return env


def plan_route(env):
    """先从公开地图提交一路线组；后续走图遵循它允许的首步。"""
    if env.phase != 'map_choice' or env.route_group_actions():
        return None
    if not any(a['action'] == 'move' for a in env.legal_actions()):
        return None
    previous = env.route_group
    try:
        env.set_route_group(1)
    except ValueError:
        return None
    if not env.route_group_actions():
        env.route_group = previous
        return None
    return 1


def archived_turn_protocol(header):
    version, schema = header.get('turn_protocol', 1), header['schema']
    if (schema, version) not in {(1, 1), (2, 1), (3, TURN_PROTOCOL_VERSION)}:
        raise ValueError('整局轨迹的 schema 与回合协议不匹配')
    return version


def check_output_protocol(root, version):
    for path in root.glob('*-*-A*.jsonl'):
        if archived_turn_protocol(next(rows(path))) != version:
            raise ValueError(f'输出目录已有其他回合协议：{path}；请换目录')


def combat(env, index, *, protocol=TURN_PROTOCOL_VERSION):
    from harness.combat import Combat

    return Combat(env.rm, {
        'fight': index, 'floor': env.floor, 'act': int(env.rm.act_index),
        'room_type': env.rm.current_room()['room_type'],
        'rm': {'seed': env.seed, 'ascension': env.ascension, 'game_version': env.version},
    }, env=env, legacy_turns=protocol == 1)


def compact(record):
    row = {k: record[k] for k in ('number', 'segment', 'call', 'return', 'stop', 'applied')}
    if len(record['messages']) == 2:
        row['opening'] = record['messages'][1]['content']
    return {'type': 'call', **row}


def collect(job, *, turn_protocol=TURN_PROTOCOL_VERSION):
    from harness.combat import engine
    from harness.loop import Config, combat_loop
    from harness.policies import MCTS
    from sim.env import Teacher

    root, seed, character, ascension, v1, route = job
    modern = turn_protocol == TURN_PROTOCOL_VERSION
    if modern and v1:
        raise ValueError('冻结 --v1 采集须显式选择回合协议 1')
    strict = v1 or modern
    config = Config() if strict else Config(calls_per_turn=12)
    path = root / f'{seed}-{character}-A{ascension}.jsonl'
    header = {'type': 'header', 'schema': 1, 'engine': engine.src_hash(), 'seed': seed, 'character': character,
                  'ascension': ascension, 'version': 'v0.111.0', 'search': 'beliefdraw', 'overrides': OVERRIDES,
                  'sims': SIMS, 'boss_sims': BOSS_SIMS}
    if strict:
        if header['engine'] != V1_ENGINE:
            raise ValueError(f'需要隔离引擎 {V1_ENGINE}，实际 {header["engine"]}')
        header.update(schema=3 if modern else 2, calls_per_turn=config.calls_per_turn)
        if route:
            header['route_plan'] = True
        if modern:
            header['turn_protocol'] = turn_protocol
    if path.exists():
        with path.open() as stream:
            if json.loads(next(stream)) != header:
                raise ValueError(f'采集配置变化：{path}')
        return {'file': str(path), 'cached': True}
    teacher = Teacher(seed=0, sims=SIMS, boss_sims=BOSS_SIMS)
    env = start(header)
    fight = steps = turns = 0
    begin = time.monotonic()
    part = path.with_suffix('.partial')
    with part.open('w') as stream:
        write_line(stream, header)
        while not env.is_over and steps < MAX_STEPS:
            if not env.in_combat:
                if route and (choice := plan_route(env)) is not None:
                    write_line(stream, {'type': 'route_plan', 'choice': choice})
                moves = env.route_group_actions() if route else []
                if moves:
                    action = min(moves, key=lambda a: a['col'])
                    if env.step(action) != 'advanced':
                        raise ValueError('计划首步执行失败')
                    rec = {'action': action}
                else:
                    rec = teacher.step(env)
                if rec is None:
                    raise RuntimeError(f'PPO 停在 {env.phase}')
                write_line(stream, {'type': 'strategic', 'action': rec['action']})
                steps += 1
                continue
            game = combat(env, fight, protocol=turn_protocol)
            write_line(stream, {'type': 'fight', **game.row})
            policy = MCTS(game, 0, BOSS_SIMS if game.row['room_type'] == 'boss' else SIMS)
            def record(row, fight_number=fight):
                write_line(stream, compact(row))
                if strict and row['stop'] == '下一项不合法':
                    reason = next(line for line in row['return'].splitlines() if line.startswith('停在: '))
                    raise ValueError(f'战斗 {fight_number} 第{row["number"]}次调用与老师分叉：{reason}')

            result = combat_loop(game, policy, record, config)
            write_line(stream, {'type': 'end_fight', **result})
            if not result['direct_match']:
                raise RuntimeError(f'战斗 {fight} 合并后不一致：{result["stop"]}；{result["direct_snapshot_diff"]}')
            turns += result['rounds']
            steps += result['actions']
            fight += 1
        if not env.is_over:
            raise RuntimeError('整局超过步数预算')
        summary = {'type': 'done', 'fights': fight, 'turns': turns, 'won': env.won, 'floor': env.floor,
                       'wall': round(time.monotonic()-begin, 2)}
        write_line(stream, summary)
    part.replace(path)
    return {'file': str(path), **summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--turn-protocol', type=int, choices=(1, TURN_PROTOCOL_VERSION), default=TURN_PROTOCOL_VERSION,
                   help='默认使用当前回合边界；1 仅用于旧流程复现')
    p.add_argument('--v1', action='store_true', help='复现冻结 SFT v1 采集格式（须指定 --turn-protocol 1）')
    p.add_argument('--route-plan', action='store_true', help='先提交公开路线计划并沿计划行动')
    p.add_argument('--seed-start', type=int, default=100)
    p.add_argument('--seed-stop', type=int, required=True, help='不含上界')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--characters', nargs='+', choices=CHARACTERS, default=CHARACTERS)
    p.add_argument('--ascensions', type=int, nargs='+', choices=ASCENSIONS, default=ASCENSIONS)
    args = p.parse_args()
    modern = args.turn_protocol == TURN_PROTOCOL_VERSION
    if args.v1 and modern:
        p.error('冻结 --v1 采集须显式指定 --turn-protocol 1')
    if args.route_plan and not (args.v1 or modern):
        p.error('回合协议 1 的路线计划采集须指定 --v1')
    check_output_protocol(args.output, args.turn_protocol)
    if not 100 <= args.seed_start < args.seed_stop:
        p.error('只采种子 100 起的新局')
    excluded, keys, panel = exclusion()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {'sweep': keys, 'panel': panel, 'excluded': sorted(map(list, excluded))}
    worlds = ()
    if args.v1 or modern:
        from harness.combat import engine
        from harness.compare_knowledge import SEEDS

        if engine.src_hash() != V1_ENGINE:
            p.error(f'需要隔离引擎 {V1_ENGINE}，按 scripts/test_combat_harness.sh 设置 PYTHONPATH')
        worlds = SEEDS
        manifest.update(world_seeds=list(worlds), reserved_seeds=list(range(20)))
    if modern:
        manifest['turn_protocol'] = args.turn_protocol
    manifest_path = args.output / 'exclusion.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('评测隔离清单或回合协议不同；请换输出目录')
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    jobs = [(args.output, seed, c, a, args.v1, args.route_plan) for seed in range(args.seed_start, args.seed_stop)
            if seed not in worlds for a in args.ascensions for c in args.characters if (c, seed) not in excluded]
    failed = False
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn'), initializer=init_worker) as pool:
        pending = {pool.submit(collect, job, turn_protocol=args.turn_protocol): job for job in jobs}
        with (args.output / 'progress.ndjson').open('a') as progress:
            for f in as_completed(pending):
                try:
                    row = f.result()
                except Exception as exc:  # noqa: BLE001  单局失败独立记账，保留其他已完成局。
                    row = {'job': list(pending[f][1:]), 'error': repr(exc)}
                    failed = True
                print(json.dumps(row, ensure_ascii=False), flush=True)
                write_line(progress, row)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
