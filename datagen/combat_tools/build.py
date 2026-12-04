"""离线重放整局，重建并分层抽取对话；训练与留出按整局分开。"""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.collect import (
    archived_turn_protocol,
    combat,
    exclusion,
    init_worker,
    rows,
    start,
    write_line,
)
from datagen.combat_tools.examples import (
    audit_page,
    duplicate_at,
    interaction,
    invalid_at,
    invalid_candidates,
    lookup_candidates,
    page_questions,
    predicted,
    read_result,
)
from harness.combat import engine
from harness.tools import REGISTRY, dispatch
from scripts.combat_turn_preview import (
    DUMMY_TIMEOUT,
    INVALID,
    SYSTEM,
    replay_stop_matches,
)

TOOLS = [schema for schema, _ in REGISTRY.values()]
QA_SYSTEM = '根据局内回合页和工具规则作答，只给题目要求的答案。' + '\n\n' + SYSTEM


def digest(value):
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8])


def replay(path, *, refresh=False):
    seq = iter(rows(path))
    header = next(seq)
    if header['engine'] != engine.src_hash():
        raise ValueError('重放使用的引擎与采集不同')
    version = archived_turn_protocol(header)
    env = start(header)
    # PPO 的局外步会关闭触发归因记录；重放直接提交动作时复现该模式。
    env.rm.set_record_combat_triggers(False)
    game = None
    meta = {k: header[k] for k in ('character', 'ascension', 'seed')}
    meta['split'] = 'holdout' if digest(f'{header["character"]}/{header["seed"]}') % 10 == 0 else 'train'
    done = False
    for row in seq:
        match row['type']:
            case 'route_plan':
                env.set_route_group(row['choice'])
            case 'strategic':
                if header.get('route_plan'):
                    # 计划首步由环境提交，保留入口处的触发归因；局外老师步沿用关闭模式。
                    planned_move = row['action'] in env.route_group_actions()
                    env.rm.set_record_combat_triggers(planned_move)
                if env.step(row['action']) not in {'advanced', 'run_over'}:
                    raise ValueError(f'局外动作重放失败：{row}')
            case 'fight':
                game = combat(env, row['fight'], protocol=version)
                if game.row != {k: v for k, v in row.items() if k != 'type'}:
                    raise ValueError('战斗入场重放不一致')
            case 'call':
                if game is None or row['segment'] != game.segment:
                    raise ValueError('回合边界不一致')
                if 'opening' in row:
                    actual = game.board.page.text(game.label(), opening=True)
                    if not refresh and row['opening'].encode() != actual.encode():
                        from difflib import unified_diff

                        diff = '\n'.join(unified_diff(row['opening'].splitlines(), actual.splitlines()))
                        raise ValueError(f'{path} 第{row["number"]}步开场页不一致：\n{diff}')
                    audit_page(actual)
                yield meta, game, row
                payload, stop, applied = dispatch(game, *row['call'])
                canonical = json.loads(json.dumps(applied))
                archived = row['return']
                if (game.challenge or {}).get('timed_out'):
                    # 老轨迹只在这一终局误写胜利；复验允许此处的显示迁移，出牌、停点及账本仍须一致。
                    archived = archived.replace('停在: 战斗结束：胜利', '停在: ' + DUMMY_TIMEOUT, 1)
                    comparable = '\n'.join(s for s in payload.split('\n') if not s.startswith('挑战结果: ')) if '挑战结果: ' not in archived else payload
                else:
                    comparable = payload
                if ((not refresh and comparable.encode() != archived.encode()) or not replay_stop_matches(stop, row['stop'])
                        or canonical != row['applied'] or stop == INVALID):
                    from difflib import unified_diff

                    diff = '\n'.join(unified_diff(row['return'].splitlines(), payload.splitlines()))
                    raise ValueError(f'工具返回逐字节复验失败：{path} {row["number"]} {row["stop"]}/{stop}\n{diff}')
            case 'end_fight':
                if game is None or not row['direct_match'] or not game.terminal:
                    raise ValueError('战斗终局重放不一致')
                expected = row
                if 'timed_out' not in row and (game.challenge or {}).get('timed_out') and row['outcome'] == 'win':
                    expected = row | {'outcome': 'timeout'}
                if any(expected[k] != v for k, v in game.outcome().items() if k in expected or k not in (game.challenge or {})):
                    raise ValueError('战斗终局重放不一致')
                game = None
            case 'done':
                done = env.is_over and env.won == row['won'] and env.floor == row['floor']
            case 'smoke_prefix':
                done = game is None and path.parent.name == 'smoke-prefix'
    if not done:
        raise ValueError('缺少整局终局')


def as_qa(meta, kind, question, answer):
    return dict(meta, kind='qa', subtype=kind, tools=[], supervise=[2], messages=[
        {'role': 'system', 'content': QA_SYSTEM}, {'role': 'user', 'content': question},
        {'role': 'assistant', 'content': answer}])


def as_demo(meta, opening, actions, kind='demo', subtype='无需查询', skip=-1):
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': opening}]
    supervise = []
    for i, (call, payload) in enumerate(actions):
        if i > skip:
            supervise.append(len(messages))
        interaction(messages, call, payload)
    return dict(meta, kind=kind, subtype=subtype, tools=TOOLS, messages=messages, supervise=supervise,
                calls=len(actions))


def make_variants(meta, opening, actions, errors, questions, lookup):
    base = as_demo(meta, opening, actions)
    yield base
    for kind, (i, call, payload, replace) in errors.items():
        current = actions[:i] + [(call, payload)] + actions[i+int(replace):]
        yield as_demo(meta, opening, current, 'correction', kind, skip=i)
    for kind, (question, answer) in questions.items():
        yield as_qa(meta, kind, question, answer)
    if lookup is not None:
        keyword, result = lookup
        messages = [{'role': 'system', 'content': SYSTEM},
                    {'role': 'user', 'content': opening + f'\n\n请先通过百科说明当前页面中的{keyword}是什么。'}]
        interaction(messages, ('百科', {'关键词': keyword}), result)
        messages.append({'role': 'assistant', 'content': result.splitlines()[0]})
        yield dict(meta, kind='query', subtype='百科', calls=1, tools=TOOLS, supervise=[2, 4], messages=messages)


def finish_segment(meta, opening, actions, errors, questions, lookup):
    if errors.get('已打出', (-1,))[0] == len(actions) - 1:
        del errors['已打出']
    if len(actions) >= 12:
        errors = {k: v for k, v in errors.items() if v[-1]}
    yield from make_variants(meta, opening, actions, errors, questions, lookup)


def generate(path):
    opening, meta, actions, errors, questions, lookup = None, {}, [], {}, {}, None
    for run, game, row in replay(path):
        if 'opening' in row:
            if opening is not None:
                yield from finish_segment(meta, opening, actions, errors, questions, lookup)
            opening = row['opening']
            meta = dict(run, id=f'{path.stem}/{game.row["fight"]}/{row["segment"]}',
                        room=game.row['room_type'], act=game.row['act'], floor=game.row['floor'],
                        segment=row['segment'])
            actions, errors, questions = [], {}, {}
            for kind, q, answer in page_questions(game):
                questions.setdefault(kind, (opening + '\n\n' + q, answer))
            keyword = next(iter(lookup_candidates(game, opening)), None)
            lookup = None
            if keyword:
                result, _, _ = dispatch(game, '百科', {'关键词': keyword})
                if result.startswith(keyword) and '描述未收录' not in result.splitlines()[0]:
                    lookup = keyword, result
        assert opening is not None
        i = len(actions)
        candidates = list(invalid_candidates(game))
        for kind, call in candidates:
            if kind not in errors and i < 11:
                payload = invalid_at(game, kind, call)
                errors[kind] = i, call, payload, False
                if i == 0 and kind == '能量不足':
                    for qkind, q, answer in predicted(game, call, opening):
                        questions.setdefault(qkind, (q, answer))
        call = tuple(row['call'])
        if '已打出' not in errors and (duplicate := duplicate_at(game, call, row)):
            errors['已打出'] = i, *duplicate, True
        if i == 0 and '预测返回' not in questions:
            for qkind, q, answer in predicted(game, call, opening):
                questions.setdefault(qkind, (q, answer))
        if read := read_result(row['return'], opening, call, row['stop'] == '需要选择'):
            kind, question, answer = read
            questions.setdefault(kind, (question, answer))
        audit_page(row['return'])
        actions.append((call, row['return']))
    if opening is not None:
        yield from finish_segment(meta, opening, actions, errors, questions, lookup)


def stage(job):
    raw, dest = job
    if dest.exists():
        return dest
    part = dest.with_suffix('.partial')
    with part.open('w', encoding='utf-8') as stream:
        for sample in generate(raw):
            sample['id'] += f'/{sample["kind"]}/{sample["subtype"]}'
            write_line(stream, sample)
    part.replace(dest)
    return dest


def choose_samples(samples, target, rng):
    """每种轨迹只选一次；优先为稀有样本保留位置，各房型内轮询角色。"""
    used = set()
    result = []
    room_target = {'boss': target // 5, 'elite': target // 5}
    room_target['monster'] = target - sum(room_target.values())
    pools = defaultdict(list)
    for row in samples:
        pools[row['room'], row['kind'], row['subtype'], row['character']].append(row)
    for pool in pools.values():
        rng.shuffle(pool)
    for room, n in room_target.items():
        variants = {'query': round(n * .05), 'correction': round(n * .125), 'qa': round(n * .15)}
        remaining = n
        for kind, quota in [*variants.items(), ('demo', n)]:
            keys = sorted(k for k in pools if k[:2] == (room, kind))
            while keys and quota and remaining:
                for key in keys[:]:
                    pool = pools[key]
                    while pool and pool[-1]['id'].rsplit('/', 2)[0] in used:
                        pool.pop()
                    if not pool:
                        keys.remove(key)
                        continue
                    row = pool.pop()
                    used.add(row['id'].rsplit('/', 2)[0])
                    result.append(row)
                    remaining -= 1
                    quota -= 1
                    if not (quota and remaining):
                        break
    rng.shuffle(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('stage', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--target', type=int, default=30000)
    p.add_argument('--extra-raw', type=Path, action='append', default=[], help='另外采集的整局轨迹目录')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--pilot', action='store_true', help='允许数量、比例及房型覆盖不足；另建目录')
    args = p.parse_args()
    paths = sorted(p for directory in [args.raw, *args.extra_raw] for p in directory.glob('*.jsonl'))
    if len({p.name for p in paths}) != len(paths):
        p.error('同一整局只能输入一次')
    if not paths or args.output.exists():
        p.error('没有完整采集文件，或输出目录已存在')
    if any(archived_turn_protocol(next(rows(path))) != 1 for path in paths):
        p.error('旧 SFT 构建器只接受回合协议 1；新版轨迹须使用独立数据版本')
    args.stage.mkdir(parents=True, exist_ok=True)
    excluded, keys, panel = exclusion()
    jobs = [(path, args.stage / path.name) for path in paths]
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn'), initializer=init_worker) as pool:
        files = list(pool.map(stage, jobs))
    samples = [row for path in files for row in rows(path)]
    if any(row['seed'] < 100 or (row['character'], row['seed']) in excluded for row in samples):
        raise ValueError('训练与评测整局重叠')
    rng = random.Random(42)
    train = choose_samples((r for r in samples if r['split'] == 'train'), args.target, rng)
    train_types = Counter(r['kind'] for r in train)
    holdout_qa = defaultdict(list)
    imitation = []
    for r in samples:
        if r['split'] == 'holdout':
            if r['kind'] == 'qa':
                holdout_qa[r['subtype']].append(r)
            elif r['kind'] == 'demo':
                imitation.append(r)
    quiz = []
    quiz_target = round(train_types['qa'] / 9)
    while len(quiz) < quiz_target and any(holdout_qa.values()):
        for k in sorted(holdout_qa):
            pool = holdout_qa[k]
            if pool:
                quiz.append(pool.pop(rng.randrange(len(pool))))
                if len(quiz) == quiz_target:
                    break
    rooms = Counter(r['room'] for r in train)
    if not train or (not args.pilot and (len(train) != args.target or rooms['boss'] < .20*len(train)
            or rooms['elite'] < .20*len(train) or not .10 <= train_types['correction']/len(train) <= .15
            or not .13 <= train_types['qa']/len(train) <= .17 or not .04 <= train_types['query']/len(train) <= .06
            or len(quiz) < quiz_target or not imitation)):
        raise ValueError(f'数据数量、配比或留出不足：{len(train)} {rooms} {train_types} 题库={len(quiz)}')
    args.output.mkdir(parents=True)
    for name, data in [('train', train), ('quiz', quiz), ('imitation', imitation)]:
        with (args.output / f'{name}.jsonl').open('x', encoding='utf-8') as stream:
            for row in data:
                write_line(stream, row)
    tally = {'train': len(train), 'quiz': len(quiz), 'imitation': len(imitation), 'types': train_types, 'rooms': rooms,
                 'characters': Counter(r['character'] for r in train), 'ascensions': Counter(r['ascension'] for r in train),
                 'subtypes': Counter(r['subtype'] for r in train), 'quiz_types': Counter(r['subtype'] for r in quiz),
                 'calls': Counter(r.get('calls', 0) for r in train), 'files': len(files), 'overlap': 0, 'sweep': len(keys), 'panel': len(panel)}
    (args.output / 'counts.json').write_text(json.dumps(tally, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(tally, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
