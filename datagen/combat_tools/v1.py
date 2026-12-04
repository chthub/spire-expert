"""从定稿 harness 轨迹构造每回合一条工具对话，不载入模型权重。"""
import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.build import TOOLS, replay
from datagen.combat_tools.collect import (
    ASCENSIONS,
    CHARACTERS,
    V1_ENGINE,
    exclusion,
    init_worker,
    rows,
    write_line,
)
from datagen.combat_tools.examples import audit_page, clone, interaction
from datagen.combat_tools.v1_render import overshoot, play_audit, rematerialize
from datagen.combat_tools.v1_review import round_mark, signature, step_signature
from harness.loop import MAX_CALLS_PER_TURN
from harness.tools import dispatch
from scripts.combat_turn_preview import (
    CHOICE,
    INVALID,
    NEW_TURN,
    RANDOM_REVEAL,
    REVEAL,
    SYSTEM,
    bind,
    card_name,
)
from sim.combat_encyclopedia import entries

PROMPT = SYSTEM
ERRORS = {'漏目标': '需要指定目标', '能量不足': '能量不足', '牌号越界': '牌号不在最近一次显示的手牌中',
          '不可打出的牌': '当前状态不允许执行该动作'}
# 只对当前结算有直接影响的活跃状态开放；常见状态由知识训练覆盖。
ATTACK_EFFECTS = {'玩家': {'缩小'}, '敌': {'荆棘', '飞行', '缓慢', '无实体'}}
OUTPUT_SCHEMA = 9
REVIEW_ROUNDS = frozenset(Path(__file__).with_name('review_rounds.txt').read_text(encoding='utf-8').split())
FIXED_FACES = re.compile(r'^\d+\. (?:痛殴|击掌|光子切割)\+?（.*', re.MULTILINE)


def fingerprint(path):
    header = next(rows(path))
    stat = path.stat()
    if (header['schema'], header['engine'], header['calls_per_turn']) != (2, V1_ENGINE, MAX_CALLS_PER_TURN):
        raise ValueError(f'不是定稿轨迹：{path}')
    return {'header': header, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'schema': OUTPUT_SCHEMA}


def correction_calls(game):
    b = game.board
    if b.choice_kind or not b.page.hand:
        return
    yield '牌号越界', ('出牌', {'序列': [len(b.page.hand) + 1]})
    seen = set()
    for i, line in enumerate(b.page.hand, 1):
        try:
            bind(b, '出牌', i, b.page.hand_ids, set())
        except ValueError as exc:
            for kind, text in ERRORS.items():
                if kind in seen or text not in str(exc):
                    continue
                if kind == '不可打出的牌' and '不可打出' not in line.split('）', 1)[0]:
                    continue
                seen.add(kind)
                yield kind, ('出牌', {'序列': [i]})


def lookup_and_contrast(game, visible, call, db):
    """只在最新公开页上判断；百科返回与页面已有牌面互斥。"""
    b = game.board
    name, args = call
    if name == '药水' and args.get('动作', '使用') == '使用':
        pot = b.view['player']['potions'][args['药水'] - 1]['name']
        line = next(line for line in visible.splitlines() if line.startswith('药水（'))
        if ('药水', pot) in db and line.split(': ', 1)[1].split(', ')[args['药水'] - 1] == f'{args["药水"]}.{pot}':
            return pot, None
    if name != '出牌' or not args['序列']:
        return None, None
    offered = [item[0] if isinstance(item, list) else item for item in args['序列']]
    contrast = None
    for n in offered:
        card = b.view['hand'][n - 1]
        key = card['name']
        entry = db.get(('卡牌', key))
        line = b.page.hand[n - 1]
        if entry and '稀有' in entry.description.split('；', 1)[0] and line.partition('）')[2].split('｜')[0].strip():
            contrast = key
            break
    attacks = [item for item, n in zip(args['序列'], offered, strict=True) if b.view['hand'][n - 1]['type'] == '攻击']
    targets = {item[1] for item in attacks if isinstance(item, list) and type(item[1]) is int}
    single_enemy = len([e for e in b.view['enemies'] if not e['out_of_combat']]) == 1
    if attacks:
        for line in visible.splitlines():
            actor = re.match(r'^(玩家|敌)(?:(\d+) [^:|]+)?: ([^|]+)\|[^|]+\|([^|]+)', line)
            if not actor or '（' in actor[4]:
                continue
            if actor[1] == '敌' and (actor[3].startswith('0/') or (not single_enemy and int(actor[2]) not in targets)):
                continue
            for effect in sorted(ATTACK_EFFECTS[actor[1]]):
                entry = db.get(('能力与状态', effect))
                if (entry and effect in actor[4] and visible.count(effect) == 1 and entry.description not in visible):
                    return effect, contrast
    return None, contrast


def compact_action(call, payload, stop, applied):
    return {'call': call, 'return': payload, 'stop': stop, 'cards': sum(key[0] == 'play' for key in applied)}


def segments(path):
    db = {(e.category, e.name): e for e in entries() if e.description != '描述未收录'}
    turn = None
    pending = {}
    turn_entry_extra = False
    extra_before = 0
    for run, game, raw in replay(path, refresh=True):
        if 'opening' in raw:
            if turn is not None:
                yield turn
            identifier = f'{path.stem}/{game.row["fight"]}/{raw["segment"]}'
            b = game.board
            extra_now = b.raw['player'].get('extra_turns_taken_this_combat', 0)
            turn_entry_extra = raw['segment'] > 1 and extra_now > extra_before
            extra_before = extra_now
            turn = {**run, 'id': identifier, 'room': game.row['room_type'], 'floor': game.row['floor'],
                    'act': game.row['act'], 'segment': raw['segment'],
                    'opening': game.board.page.text(game.label(), opening=True),
                    'actions': [], 'corrections': {}, 'lookup': None, 'contrast': None, 'overshoot': None,
                    'stats': Counter(), 'choice_pairs': [], 'teacher_items': [],
                    'hand_names': sorted(card_name(c) for c in b.view['hand']),
                    'enemy_names': sorted(e['name'] for e in b.view['enemies'] if not e['out_of_combat'])}
            turn['stats'].update(round_mark(b, turn['opening'], turn_entry_extra, opening=True))
            turn['stats']['修订三牌页面'] += int(FIXED_FACES.findall(turn['opening']) != FIXED_FACES.findall(raw['opening']))
            pending = {}
        if turn is None:
            raise ValueError('轨迹没有回合开场')
        call, payload, stop, applied, steps, trial = rematerialize(game, raw)
        turn['stats'].update(play_audit(call, steps))
        turn['teacher_items'].extend(step_signature(s) for s in steps)
        b = trial.board
        after_extra = b.raw['player'].get('extra_turns_taken_this_combat', 0)
        expected_extra = after_extra > extra_before or (turn_entry_extra and b.view['turn'] == steps[0].before.view['turn'])
        turn['stats'].update(round_mark(b, payload, expected_extra))
        turn['stats']['修订三牌页面'] += int(FIXED_FACES.findall(payload) != FIXED_FACES.findall(raw['return']))
        if stop == CHOICE:
            turn['choice_pairs'].append((raw['return'], len(turn['actions'])))
            turn['stats']['回合开始待选择'] += int(trial.board.turn_start_choice and trial.board.suspended)
        if not turn['overshoot']:
            for step in steps:
                if step.key[0] != 'play':
                    continue
                uid = step.before.page.hand_ids[step.key[1]]
                if uid in pending and uid in game.board.page.hand_ids:
                    old_number, index, action = pending[uid]
                    if game.board.page.hand_ids.index(uid) + 1 != old_number:
                        turn['overshoot'] = index, action
                        break
            if not turn['overshoot']:
                for uid, number, extra_call, extra_reply in overshoot(game, call, stop, applied, trial):
                    pending.setdefault(uid, (number, len(turn['actions']), compact_action(extra_call, extra_reply, stop, applied)))
        visible = turn['actions'][-1]['return'] if turn['actions'] else turn['opening']
        i = len(turn['actions'])
        for kind, error in correction_calls(game):
            if kind not in turn['corrections']:
                reply, error_stop, error_applied = dispatch(clone(game), *error)
                if error_stop != INVALID or error_applied or ERRORS[kind] not in reply:
                    raise ValueError(f'{turn["id"]} 未得到预期报错：{kind}')
                turn['corrections'][kind] = i, compact_action(error, reply, error_stop, error_applied)
        keyword, contrast = lookup_and_contrast(game, visible, call, db)
        if not turn['lookup'] and keyword:
            query = ('百科', {'关键词': keyword})
            reply, query_stop, query_applied = dispatch(game, *query)
            if reply.startswith(keyword + '|') and '描述未收录' not in reply:
                turn['lookup'] = i, compact_action(query, reply, query_stop, query_applied)
        turn['contrast'] = turn['contrast'] or contrast
        audit_page(payload)
        turn['actions'].append(compact_action(call, payload, stop, applied))
    if turn is not None:
        yield turn


def stage(job):
    path, target = job
    stamp = fingerprint(path)
    if target.exists() and next(rows(target)) == stamp:
        return target
    part = target.with_suffix('.partial')
    with part.open('w', encoding='utf-8') as stream:
        write_line(stream, stamp)
        for turn in segments(path):
            write_line(stream, turn)
    part.replace(target)
    return target


def stage_checked(job):
    try:
        return stage(job), None
    except ValueError as exc:
        return None, f'{job[0].name}: {exc}'


def assign(index, seed=42):
    """每回合只选一个版本；在全体上压低查询并平衡纠错类型。"""
    rng = random.Random(seed)
    shuffled = list(index)
    rng.shuffle(shuffled)
    variants = {}
    correction = {kind: [key for key in shuffled if kind in index[key]['correction']] for kind in ERRORS}
    count = 0
    while any(correction.values()) and count < round(.07 * len(index)):
        for kind, pool in correction.items():
            while pool and pool[-1] in variants:
                pool.pop()
            if pool:
                variants[pool.pop()] = 'correction', kind
                count += 1
                if count >= round(.07 * len(index)):
                    break
    for kind, quota in [('overshoot', round(.04 * len(index))), ('lookup', len(index) // 50)]:
        eligible = (key for key in shuffled if key not in variants and index[key][kind])
        for _, key in zip(range(quota), eligible):
            variants[key] = kind, ''
    return variants


def dialogue(turn, variant):
    kind, subtype = variant
    actions = list(turn['actions'])
    error_at = -1
    if kind == 'overshoot':
        i, action = turn['overshoot']
        actions[i] = action
    elif kind in {'correction', 'lookup'}:
        i, action = turn['corrections'][subtype] if kind == 'correction' else turn['lookup']
        actions.insert(i, action)
        if kind == 'correction':
            error_at = i
    messages = [{'role': 'system', 'content': PROMPT}, {'role': 'user', 'content': turn['opening']}]
    supervise = []
    for i, action in enumerate(actions):
        if i > error_at:
            supervise.append(len(messages))
        interaction(messages, action['call'], action['return'])
    if not 1 <= len(actions) <= MAX_CALLS_PER_TURN or not supervise:
        raise ValueError(f'{turn["id"]} 调用数或掩码不合法')
    for message in messages:
        if 'content' in message:
            audit_page(message['content'])
    labels = set()
    for i, action in enumerate(actions):
        name, args = action['call']
        stop = action['stop']
        if i < len(actions) - 1 and stop in (REVEAL, CHOICE, RANDOM_REVEAL):
            labels.add(f'{stop}后续接')
        if name == '选择':
            labels.add('选择屏')
        if name == '药水':
            labels.add('丢弃药水' if args.get('动作') == '丢弃' else '使用药水')
        if stop == NEW_TURN:
            labels.add('新回合另开')
    labels.add({'demo': '正常示范', 'correction': '纠错', 'lookup': '查询示范', 'overshoot': '停点截断续接'}[kind])
    if turn['contrast'] and kind == 'demo':
        labels.add('已给稀有牌描述，直接行动')
    return {k: turn[k] for k in ('id', 'character', 'ascension', 'room', 'seed', 'act', 'floor', 'segment')} | {
        'split': 'train', 'kind': kind, 'subtype': subtype or {'demo': '直接行动', 'lookup': '百科', 'overshoot': '未执行'}[kind],
        'calls': len(actions), 'tags': sorted(labels), 'stops': [a['stop'] for a in actions],
        'cards': [a['cards'] for a in actions], 'tools': TOOLS, 'messages': messages, 'supervise': supervise,
        'checks': turn.get('stats', {}), 'original_choice_returns': [text for text, _ in turn.get('choice_pairs', ())],
        'signature': signature(turn) if 'teacher_items' in turn else None,
    }


def staged_turns(paths):
    for path in paths:
        seq = iter(rows(path))
        next(seq)
        yield from seq


def build(raw, cache, output, workers, minimum, extra_raw=(), route_share=None):
    manifest = json.loads((raw / 'exclusion.json').read_text())
    excluded, keys, panel = exclusion()
    from harness.compare_knowledge import SEEDS

    if (manifest['sweep'], manifest['panel'], manifest['world_seeds'], manifest['reserved_seeds'], manifest['excluded']) != (
        keys, panel, list(SEEDS), list(range(20)), sorted(map(list, excluded))
    ):
        raise ValueError('无法核对评测隔离清单')
    paths = sorted(p for root in (raw, *extra_raw) for p in root.glob('*.jsonl'))
    if len({p.name for p in paths}) != len(paths):
        raise ValueError('采集目录存在同名整局')
    for root in extra_raw:
        if json.loads((root / 'exclusion.json').read_text()) != manifest:
            raise ValueError('分批评测隔离清单不同')
    if output.exists() or not paths:
        raise ValueError('输出目录已存在或没有完整采集局')
    cache.mkdir(parents=True, exist_ok=True)
    rejected = []
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'), initializer=init_worker) as pool:
        stages = []
        for accepted, error in pool.map(stage_checked, ((path, cache / path.name) for path in paths)):
            if error is None:
                stages.append(accepted)
            else:
                print(f'隔离无法复验的整局：{error}', flush=True)
                rejected.append(error)
    # 闭卷留出按角色＋种子隔离，连不同进阶的工具对话也不入训。
    from datagen.combat_tools.build import digest

    holdout = []
    paths = []
    for path in stages:
        h = next(rows(path))['header']
        (holdout if digest(f'{h["character"]}/{h["seed"]}') % 10 == 0 else paths).append(path)
    index, strata = {}, Counter()
    if route_share is not None:
        planned, unplanned = [], []
        for path in paths:
            with path.open(encoding='utf-8') as stream:
                planned_run = json.loads(next(stream))['header'].get('route_plan')
                entry = (path, sum(1 for _ in stream))
            (planned if planned_run else unplanned).append(entry)
        routes = sum(n for _, n in planned)
        target = round(sum(n for _, n in unplanned) * route_share / (1 - route_share))
        if routes < target * .9:
            raise ValueError(f'路线计划回合不足：{routes}，目标约 {target}')
        selected = []
        random.Random(442).shuffle(planned)
        for path, n in planned:
            if target <= 0:
                break
            selected.append(path)
            target -= n
        paths = sorted([path for path, _ in unplanned] + selected)
    for row in staged_turns(paths):
        if row['seed'] < 100 or row['seed'] in SEEDS or (row['character'], row['seed']) in excluded:
            raise ValueError(f'训练与评测整局重叠：{row["id"]}')
        if row['id'] in REVIEW_ROUNDS:
            continue
        if row['id'] in index:
            raise ValueError(f'回合重复：{row["id"]}')
        strata[row['character'], row['ascension'], row['room']] += 1
        expandable = len(row['actions']) < MAX_CALLS_PER_TURN
        index[row['id']] = {'correction': list(row['corrections']) if expandable else [],
                            'lookup': expandable and row['lookup'] is not None, 'overshoot': bool(row['overshoot'])}
    if len(index) < minimum:
        raise ValueError(f'只有 {len(index)} 回合，需至少 {minimum}')
    variants = assign(index)
    ratio = Counter(kind for kind, _ in variants.values())
    if minimum >= 30000:
        required = {(c, a, r) for c in CHARACTERS for a in ASCENSIONS for r in ('monster', 'elite', 'boss')}
        if missing := required - strata.keys():
            raise ValueError(f'分层缺少覆盖：{sorted(missing)}')
        if (not .05 <= ratio['correction'] / len(index) <= .08 or not ratio['lookup']
                or not .03 <= ratio['overshoot'] / len(index) <= .05):
            raise ValueError(f'数据配比未达标：{ratio}')
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(output.name + '.partial')
    part.mkdir()
    with (part / 'train.jsonl').open('w', encoding='utf-8') as stream:
        for row in staged_turns(paths):
            if row['id'] in index:
                write_line(stream, dialogue(row, variants.get(row['id'], ('demo', ''))))
    sources = {'runs': [path.name for path in paths], 'holdout_runs': [path.name for path in holdout],
               'exclusion': manifest, 'rejected': rejected, 'review_rounds': sorted(REVIEW_ROUNDS)}
    (part / 'sources.json').write_text(json.dumps(sources, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    part.rename(output)
    print(f'{len(paths)} 局，{len(index)} 回合；变体 {dict(ratio)}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('cache', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--minimum', type=int, default=30000)
    p.add_argument('--extra-raw', type=Path, action='append', default=[])
    p.add_argument('--route-share', type=float)
    args = p.parse_args()
    build(args.raw, args.cache, args.output, args.workers, args.minimum, args.extra_raw, args.route_share)


if __name__ == '__main__':
    main()
