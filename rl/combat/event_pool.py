"""真实事件入口、限时目标与训练／验证隔离；不改回合页。"""
import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.collect import (
    CHARACTERS,
    archived_turn_protocol,
    combat,
    rows,
    start,
)
from harness.combat import Combat
from harness.loop import combat_loop
from harness.policies import vllm_raw_policy
from harness.tools import dispatch
from rl.combat import sample
from rl.combat.coverage import norm
from rl.combat.encounters import EVENTS
from rl.combat.pool import anchor, check_source, public, seed_of, sha, store
from rl.combat.rl_pools import read_training_sources, run_id, safe
from scripts.combat_decision_trace import configure
from scripts.combat_turn_preview import replay_stop_matches

DUMMIES = tuple(f'BATTLEWORNDUMMYEVENTV{i}ENCOUNTER' for i in (1, 2, 3))
KNIGHT = 'MYSTERIOUSKNIGHTEVENTENCOUNTER'
MERCHANT = 'FAKEMERCHANTEVENTENCOUNTER'
PUNCH = 'PUNCHOFFEVENTENCOUNTER'
NATURAL = {*DUMMIES, 'DENSEVEGETATIONEVENTENCOUNTER', KNIGHT}


def event_path(rm, key):
    todo = [(rm.clone(), [])]
    while todo:
        state, path = todo.pop()
        if state.phase() == 'combat' and norm(state.combat_state().encounter_id or '') == key:
            return state, path
        if len(path) >= 4 or state.phase() != 'event':
            continue
        state.materialize_event()
        for action in reversed(state.available_actions()):
            if action['action'] == 'event_choice':
                branch = state.clone()
                if branch.take_action(action) == 'advanced':
                    todo.append((branch, [*path, action]))
    return None, []


def strategic(env, header, row):
    if header.get('route_plan'):
        env.rm.set_record_combat_triggers(row['action'] in env.route_group_actions())
    if env.step(row['action']) not in ('advanced', 'run_over'):
        raise ValueError('局外轨迹不一致')


def replay_visits(source, stop_line=None):
    seq = iter(rows(Path(source)))
    header = next(seq)
    version = archived_turn_protocol(header)
    env = start(header)
    rm = env.rm
    if rm is None:
        raise RuntimeError('整局未初始化')
    rm.set_record_combat_triggers(False)
    game = None
    for i, row in enumerate(seq, 2):
        match row['type']:
            case 'route_plan':
                env.set_route_group(row['choice'])
            case 'strategic':
                if row['action']['action'] == 'event_choice' and env.phase == 'event':
                    rm.materialize_event()
                    if (stop_line is None or i == stop_line) and rm.current_event_name() is not None:
                        yield i, env, rm, row['action']
                    if i == stop_line:
                        return
                strategic(env, header, row)
            case 'fight':
                game = combat(env, row['fight'], protocol=version)
            case 'call':
                _, stop, applied = dispatch(game, *row['call'])
                if json.loads(json.dumps(applied)) != row['applied'] or not replay_stop_matches(stop, row['stop']):
                    raise ValueError('局内轨迹不一致')


def meta_of(entry):
    return {'room_type': 'event', 'floor': entry['floor'], 'act': entry['act'],
            'rm': {'seed': entry['run_seed'], 'ascension': entry['ascension'], 'game_version': 'v0.111.0'}}


def find_knight(entry):
    seen = Counter()
    found = []
    try:
        for i, env, rm, action in replay_visits(entry['source']):
            if norm(rm.current_event_name() or '') != 'THELANTERNKEY':
                continue
            options = rm.event_options()
            if options is None:
                raise ValueError('灯火钥匙选项缺失')
            seen[options[action['idx']][0]] += 1
            state, steps = event_path(rm, KNIGHT)
            if state is None:
                continue
            branch = entry | {'key': f'{Path(entry["source"]).stem}-event-{i}', 'encounter': KNIGHT,
                              'event_line': i, 'event_steps': steps, 'floor': env.floor, 'act': 2,
                              'room': 'event', 'entry_origin': '自然事件房改选战斗'}
            if Combat(state, meta_of(branch)).actions:
                found.append(branch)
    except (ValueError, RuntimeError, StopIteration):
        seen['replay_error'] += 1
    return found, seen


def reopen(entry, world=None):
    if 'event_line' in entry:
        check_source(entry['source'], entry['source_sha256'])
        _, _, rm, _ = next(replay_visits(entry['source'], entry['event_line']))
        for move in entry['event_steps']:
            rm.materialize_event()
            if move not in rm.available_actions() or rm.take_action(move) != 'advanced':
                raise ValueError('事件动作不再合法')
        row = meta_of(entry)
    else:
        rm, row = anchor(entry['source'], entry['source_sha256'], entry['fight'])
        rm = rm.clone()
    if norm(rm.combat_state().encounter_id or '') != entry['encounter']:
        raise ValueError('事件遭遇不一致')
    if world is not None:
        # 已有事件房及其结算请求留在整局里；绑定仅用普通战作缺省房型。
        rm.debug_enter_combat(rm.combat_state().belief_view(world), 'monster')
    return Combat(rm, row)


def verify(entry):
    try:
        world = 20 + seed_of('event-world', entry['key']) % ((1 << 31)-20)
        if world in (913, 914):
            world += 2
        original = public(reopen(entry))
        if original != public(reopen(entry, world)):
            raise ValueError('重抽后事件公开指纹不同')
        return entry | {'worlds': [world], 'public_sha256': sha(original)}
    except (RuntimeError, ValueError, StopIteration):
        return None


def timer(board):
    return next((p['amount'] for e in board.raw['encounter'] for p in e['powers']
                 if norm(p['name']) == 'BATTLEWORNDUMMYTIMELIMIT'), None)


def timed_kill_score(result):
    """用于 RL 奖励和配对评测：击杀优先，同为击杀则更少回合更好。"""
    if type(result.get('killed_in_time')) is not bool or type(result.get('rounds_used')) is not int:
        raise ValueError('限时击杀评分须使用已结算的专用结果字段')
    if result['rounds_used'] < 1:
        raise ValueError('已结算的挑战至少使用一个回合')
    return (1, -result['rounds_used']) if result['killed_in_time'] else (0, 0)


def timed_kill_reward(result):
    """限时击杀标量奖励；未击杀为零，越早击杀越高。"""
    killed, negative_rounds = timed_kill_score(result)
    return 1 / (-negative_rounds) if killed else 0.0


def timeout_result(game):
    result = game.outcome()
    return {'killed_in_time': result.get('killed_in_time'), 'rounds_used': result.get('rounds_used'),
            'enemy_loss': result['enemy_loss'], 'self_loss': result['self_loss'],
            'timed_out': result.get('timed_out'), 'engine_outcome': {'Victory': 'win', 'Defeat': 'loss'}.get(game.board.raw['phase']),
            'scoring': 2}


def mechanics(entry, key):
    # 技术夹具只改入事件页；商人战额外预置一瓶药，绝不进入数据池。
    rm, _ = anchor(entry['source'], entry['source_sha256'], entry['fight'])
    trial = rm.clone()
    if key == MERCHANT:
        trial.debug_set_potion_state(['FOUL_POTION'])
    trial.debug_enter_event(EVENTS[key][0])
    trial.materialize_event()
    branch, path = event_path(trial, key)
    row = {'target': key, 'character': entry['character'], 'seed': entry['run_seed'], 'entered': branch is not None,
           'steps': path, 'option_1': trial.event_options()[0][0] if trial.event_options() else None}
    if key == PUNCH:
        actions = [a for a in trial.available_actions() if a['action'] == 'event_choice']
        if actions:
            trial.take_action(actions[-1])
            row['fight_option_phase'] = trial.phase()
    return row


def page_audit(entries):
    out = []
    for k in DUMMIES:
        e = next(x for x in entries if x['encounter'] == k)
        g = reopen(e, e['worlds'][0])
        pages, timers = [], []
        for _ in range(3):
            if g.terminal:
                break
            pages.append(g.board.page.text(g.label(), opening=True))
            timers.append(timer(g.board))
            g.advance(('end_turn',))
        out.append({'encounter': k, 'opening_pages': pages, 'timers': timers, 'timeout': timeout_result(g),
                    'declared_numeric': [f'时间限制-{t}' in p or f'时间限制+{t}' in p or f'时间限制{t}' in p
                                         for p, t in zip(pages, timers, strict=True)]})
    return out


def prepare(root, workers):
    base = root / 'encounters' / 'event-pool'
    inv = json.loads((base.parent / 'inventory.json').read_text())['entries']
    val = json.loads((base.parent / 'rl-split' / 'validation-v1.json').read_text())
    held = set(map(tuple, val['permanent_holdout_runs']))
    blocked, _ = read_training_sources()
    eligible = safe(inv)
    by_source = {e['source']: e for e in eligible if e['act'] == 2}
    sanity = []
    for k, act in ((MERCHANT, 2), (PUNCH, 1), (KNIGHT, 2)):
        for role in CHARACTERS:
            e = next(x for x in eligible if x['act'] == act and x['character'] == role and x['floor'] >= 7)
            sanity.append(mechanics(e, k))
    store(base / 'mechanics.json', sanity)
    print('事件选项技术验证完成。', flush=True)
    visits = Counter()
    branches = []
    # 先覆盖全部已冻结留出整局，再抽查一批训练候选整局。
    candidates = sorted(by_source.values(), key=lambda e: (run_id(e) not in held, seed_of('event-visit', e['key'])))
    candidates = [e for e in candidates if run_id(e) in held] + [e for e in candidates if run_id(e) not in held][:150]
    ctx = get_context('spawn')
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=configure) as pool:
        cached = base / 'knight-branches.json'
        if cached.exists():
            saved = json.loads(cached.read_text())
            branches, visits = saved['branches'], Counter(saved['counts'])
        else:
            for found, seen in pool.map(find_knight, candidates):
                visits.update(seen)
                branches.extend(found)
            store(cached, {'branches': branches, 'counts': visits, 'sources': len(candidates)})
        store(base / 'knight-visits.json', {'counts': visits, 'sources': len(candidates), 'branches': len(branches)})
        natural = [e | {'entry_origin': '原轨迹自然开战'} for e in eligible if e['encounter'] in NATURAL]
        groups = defaultdict(list)
        for e in [*natural, *branches]:
            split = 'validation' if run_id(e) in held and run_id(e) not in blocked else 'train'
            if run_id(e) in held and split != 'validation':
                continue
            groups[split, e['encounter'], e['character']].append(e)
        jobs = []
        for (split, _, _), es in sorted(groups.items()):
            ranked = sorted(es, key=lambda e: seed_of('event-pool', e['key']))
            uniq = {}
            for e in ranked:
                uniq.setdefault(run_id(e), e)
            jobs.extend((split, x) for x in list(uniq.values())[:(4 if split == 'validation' else 8)])
        outputs = defaultdict(list)
        for (split, _), e in zip(jobs, pool.map(verify, [e for _, e in jobs]), strict=True):
            if e:
                outputs[split].append(e)
    for split in ('train', 'validation'):
        store(base / f'{split}-v1.json', {'entries': outputs[split], 'split': split})
    write_task_registry(base)
    assert not {run_id(e) for e in outputs['train']} & {run_id(e) for e in outputs['validation']}
    assert all(run_id(e) in held and run_id(e) not in blocked for e in outputs['validation'])
    store(base / 'page-audit.json', page_audit(outputs['train']))
    print(f'事件小池：训练 {len(outputs["train"])}；验证 {len(outputs["validation"])}。', flush=True)
    panel = []
    for k in DUMMIES:
        es = [e for e in outputs['validation'] if e['encounter'] == k]
        for role in CHARACTERS:
            # 检查点泛化面板仅采用验证侧；不从训练补样本。
            panel.extend([e for e in es if e['character'] == role][:2])
    store(base / 'dummy-panel.json', {'entries': panel})


def write_task_registry(base):
    tasks = {}
    for split in ('train', 'validation'):
        entries = json.loads((base / f'{split}-v1.json').read_text())['entries']
        tasks[split] = [e['key'] for e in entries if e['encounter'] in DUMMIES]
    store(base / 'timed-kill-v1.json', {'objective': 'timed_kill', 'result_fields': ['killed_in_time', 'rounds_used'],
          'score_function': 'rl.combat.event_pool.timed_kill_score',
          'reward_function': 'rl.combat.event_pool.timed_kill_reward', 'entries_by_split': tasks})


def rollout(job, method, endpoint, key_file):
    base, entry = job
    target = base / method / f'{entry["key"]}.json'
    if target.exists():
        prev = json.loads(target.read_text())
        if prev.get('scoring') == 2 and not prev.get('io_error'):
            return
    configure()
    world = entry['worlds'][0]
    game = reopen(entry, world)
    if sha(public(game)) != entry['public_sha256']:
        raise ValueError('公开指纹不符')
    trace = []
    if method == 'model':
        sample.worker_init(endpoint, key_file)
        policy = vllm_raw_policy(sample.CLIENT, temperature=.2, top_p=.95, seed=seed_of('dummy-policy', entry['key']))
        result = combat_loop(game, policy, trace.append)
    else:
        result = sample.mcts(game, {'search_seed': 0, 'budget': 1000}, trace.append)
    output = {'entry': entry['key'], 'encounter': entry['encounter'], 'world': world, **timeout_result(game),
              'io_error': result['stop'] == '模型请求失败', 'trace': trace}
    store(target, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('mode', choices=('prepare', 'register', 'mcts', 'model'))
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--endpoint')
    parser.add_argument('--key-file', type=Path)
    a = parser.parse_args()
    base = a.root / 'encounters' / 'event-pool'
    base.mkdir(exist_ok=True)
    configure()
    if a.mode == 'prepare':
        prepare(a.root, a.workers)
        return
    if a.mode == 'register':
        write_task_registry(base)
        return
    if a.mode == 'model':
        sample.check_endpoint(a.endpoint)
        for k in list(os.environ):
            if k.lower().endswith('_proxy'):
                del os.environ[k]
        if a.key_file is None:
            parser.error('需要本机服务凭据文件')
    panel = json.loads((base / 'dummy-panel.json').read_text())['entries']
    (base / a.mode).mkdir(exist_ok=True)
    work = partial(rollout, method=a.mode, endpoint=a.endpoint, key_file=a.key_file)
    with ProcessPoolExecutor(a.workers, mp_context=get_context('spawn')) as pool:
        list(pool.map(work, [(base, e) for e in panel]))
    print(f'{a.mode} 结束：{len(panel)} 场。', flush=True)


if __name__ == '__main__':
    main()
