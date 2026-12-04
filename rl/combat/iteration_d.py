"""试验 D：冻结新世界、采样、回放模型轨迹并逐回合标注。"""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

from datagen.combat_tools.examples import audit_page, clone, interaction
from harness.tools import REGISTRY, dispatch
from rl.combat.iteration_plan import freeze, load
from rl.combat.iteration_rollout import enter, jobs, run_batch
from rl.combat.iteration_select import MAX_CONTEXT, supervised
from rl.combat.iteration_train import prepare
from rl.combat.pool import sha, store
from scripts.combat_decision_trace import configure
from scripts.combat_turn_preview import (
    INVALID,
    SYSTEM,
    bind,
    grouped,
    stop_reason,
    tool_arguments,
)
from sim.env import CombatTeacher
from train.sft.combat_tools_train import BASE, encode_row, init_encoder

TARGET = 1_000_000
MIN_TOKENS = 950_000
REPS = 2
CHECK_MIN_TURNS = 100
VALIDATION_PREFIX = '校验失败：'
NAMES = ('普通弱', '普通强', '精英', '首领', '事件战斗')
TOOLS = [schema for schema, _ in REGISTRY.values()]


def budget(job):
    return 4000 if job['category'] == '首领' else 1000


def sampled_jobs(plan, adapter):
    return [j for j in jobs(plan['groups'], plan['round'], model='iteration-round-002', digest=sha(adapter.read_bytes()),
                            sampling=True) if j['rep'] < REPS]


def key(a):
    return tuple(tuple(x) if isinstance(x, list) else x for x in a)


class FightDataError(ValueError):
    def __init__(self, reason, detail=''):
        super().__init__(detail or reason)
        self.reason = reason


def canonical_rest(payload):
    prefix = '未执行: '
    return '\n'.join(prefix + json.dumps(json.loads(line[len(prefix):]), ensure_ascii=False, sort_keys=True)
                     if line.startswith(prefix) else line for line in payload.split('\n'))


def replay_call(game, row):
    if row.get('call') is None:
        if not row.get('applied'):
            return []
        raise FightDataError('无调用却执行动作')
    payload, stop, actions = dispatch(game, *row['call'])
    request = f'第 {row.get("number")} 次调用'
    if actions != [key(a) for a in row['applied']]:
        raise FightDataError('模型重放动作不符', request)
    if stop != row['stop']:
        raise FightDataError('模型重放停点不符', request)
    # 采样文件递归排序 JSON 键；「未执行」回显保留调用入参的对象键顺序。
    if payload != row['return'] and canonical_rest(payload) != canonical_rest(row['return']):
        raise FightDataError('模型重放返回不符', request)
    return actions


def potion_triggered(ledger):
    return any(p['mode'] in ('used', 'automatic') for p in ledger['potions'])


class TurnValidationError(ValueError):
    def __init__(self, reason, detail, first=None):
        super().__init__(detail)
        self.reason = reason
        self.first = first


def teacher_advance(game, teacher):
    """MCTS 选公开选项；折叠同牌面时在正轨执行工具实际指向的那一张。"""
    board = game.board
    if not any(len(group) > 1 for group in board.choice_groups):
        return game.advance(None, direct=teacher.step)
    picked = clone(game).advance(None, direct=teacher.step)
    try:
        if picked.key[0] != 'choose':
            raise ValueError(f'待选择时老师返回了{picked.key}')
        name, args, _ = tool_arguments([picked])
        action = bind(board, name, args, board.page.hand_ids, set())
    except (ValueError, StopIteration) as exc:
        raise TurnValidationError('选项绑定', str(exc)) from exc
    return game.advance(action)


def demonstration(game, teacher, ident):
    """搜索和工具渲染分别在独立副本；真实世界只由引擎结算已选动作。"""
    direct = clone(game)
    steps = []
    for _ in range(300):
        first = len(direct.ledger)
        try:
            step = teacher_advance(direct, teacher)
        except TurnValidationError as exc:
            if steps:
                exc.first = steps[0].key
            raise
        steps.append(step)
        if step.key[0] == 'potion' or any(potion_triggered(r) for r in direct.ledger[first:]):
            return '用药', steps[0].key, None, 0
        if direct.terminal or direct.segment != game.segment:
            break
    else:
        return '原子动作上限', steps[0].key, None, 0
    renderer = clone(game)
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': game.board.page.text(game.label(), opening=True)}]
    indices = []
    first_key = steps[0].key
    for block in grouped(steps):
        try:
            name, args, _ = tool_arguments(block)
        except (ValueError, StopIteration) as exc:
            raise TurnValidationError('工具参数', str(exc), first_key) from exc
        payload, stop, applied = dispatch(renderer, name, args)
        expected = [s.key for s in block]
        if stop == INVALID:
            raise TurnValidationError('工具调用非法', f'{name} {args}', first_key)
        if applied != expected:
            raise TurnValidationError('执行动作不符', f'{name} {args}：{applied} != {expected}', first_key)
        if stop != stop_reason(block[-1]):
            raise TurnValidationError('停点不符', f'{name} {args}：{stop} != {stop_reason(block[-1])}', first_key)
        indices.append(len(messages))
        interaction(messages, (name, args), payload)
    if not 0 < len(indices) <= 30:
        return '工具调用上限', first_key, None, 0
    if renderer.outcome() != direct.outcome() or renderer.board.raw != direct.board.raw:
        raise TurnValidationError('结算不符', '合并工具调用与老师的结算不符', first_key)
    try:
        for m in messages:
            if 'content' in m:
                audit_page(m['content'])
    except ValueError as exc:
        raise TurnValidationError('公开页审计', str(exc), first_key) from exc
    row = {'id': ident, 'split': 'train', 'kind': 'correction-mcts', 'messages': messages, 'tools': TOOLS, 'supervise': indices}
    vec = encode_row(row)
    if len(vec['input_ids']) > MAX_CONTEXT:
        row['messages'] = messages[:indices[-1]+1]
        vec = encode_row(row)
        if len(vec['input_ids']) > MAX_CONTEXT:
            return '超分词窗口', steps[0].key, None, 0
    return '入训', steps[0].key, row, supervised(vec)


def requests(path):
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            if row['type'] == 'request':
                yield row


def label_fight(path, out):
    started = monotonic()
    try:
        return label_fight_checked(path, out, started)
    except FightDataError as exc:
        reason, detail = exc.reason, str(exc)
    except (ValueError, KeyError, IndexError, TypeError, EOFError, gzip.BadGzipFile) as exc:
        reason, detail = '轨迹或入场数据异常', f'{type(exc).__name__}：{exc}'
    store(out / path.name, {'discard': reason, 'detail': detail, 'turns': [], 'rows': [], 'seconds': monotonic()-started})
    return 0, 0, Counter(), reason


def label_fight_checked(path, out, started):
    metrics = load(path)
    job = metrics['job']
    trace = path.parent.parent / 'traces' / f'{job["id"]}.jsonl.gz'
    if not trace.is_file():
        raise FightDataError('采样轨迹缺失')
    if metrics.get('retryable') or metrics.get('model_errors'):
        raise FightDataError('采样模型请求异常')
    game = enter(job)
    teacher = CombatTeacher(seed=0, sims=budget(job), boss_sims=budget(job)).agent
    marks, result = [], []
    last_segment = None
    for request in requests(trace):
        segment = request['segment']
        if game.segment != segment:
            raise FightDataError('模型重放段号不符')
        if segment != last_segment:
            opening = game.board.page.text(game.label(), opening=True)
            if request['messages'][1]['content'] != opening:
                raise FightDataError('模型重放开场页不符')
            ident = f'{out.parent.name}/{job["id"]}/{segment}'
            try:
                status, first, row, tokens = demonstration(game, teacher, ident)
                marks.append({'status': status, 'teacher': first, 'model': None, 'tokens': tokens})
            except TurnValidationError as exc:
                row = None
                marks.append({'status': VALIDATION_PREFIX + exc.reason, 'teacher': exc.first, 'model': None,
                              'tokens': 0, 'segment': segment, 'detail': str(exc)})
            if row:
                result.append(row)
            last_segment = segment
        try:
            applied = replay_call(game, request)
        except RuntimeError as exc:
            raise FightDataError('模型重放引擎拒绝动作', str(exc)) from exc
        if applied and marks[-1]['model'] is None:
            marks[-1]['model'] = applied[0]
    end = game.outcome()
    if any(end.get(k, 0) != metrics['result'].get(k, 0) for k in ('hp_end', 'actions', 'enemy_loss', 'outcome')):
        raise FightDataError('模型重放终态不符')
    store(out / path.name, {'category': job['category'], 'turns': marks, 'rows': result, 'seconds': monotonic()-started})
    return (*label_counts(marks), None)


def label_counts(marks):
    return (sum(m['tokens'] for m in marks), len(marks),
            Counter(m['status'][len(VALIDATION_PREFIX):] for m in marks if m['status'].startswith(VALIDATION_PREFIX)))


def check_failure_rate(turns, failures, *, final=False, unit='回合'):
    n = failures.total()
    if (final or turns >= CHECK_MIN_TURNS) and n * 20 > turns:
        raise RuntimeError(f'{unit}丢弃 {n}/{turns}（{n/turns:.2%}），超过 5%：{dict(failures)}')


def label(wave, workers):
    from transformers import AutoTokenizer

    out = wave / 'labels'
    out.mkdir(exist_ok=True)
    paths = sorted((wave / 'sample/metrics').glob('*.json'))
    expected = load(wave / 'sample/batch.json')['jobs']
    missing = expected - len(paths)
    if missing < 0:
        raise ValueError('采样场数超过清单')
    started = monotonic()

    def setup():
        configure()
        init_encoder(AutoTokenizer.from_pretrained(BASE, local_files_only=True))

    tokens = turns = 0
    failures = Counter()
    dropped = Counter({'采样指标缺失': missing}) if missing else Counter()
    done = {p.name: p for p in out.glob('*.json')}
    if done.keys() - {p.name for p in paths}:
        raise ValueError('存在未对应采样的标签')
    changed = False
    for path in done.values():
        try:
            data, n, m, reasons, _ = load_label(path)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            changed = True
            data = {'discard': '已保存标签损坏', 'turns': [], 'rows': [], 'detail': type(exc).__name__}
            path.replace(path.with_suffix('.invalid'))
            store(path, data)
            n, m, reasons = label_counts([])
        if reason := data.get('discard'):
            dropped[reason] += 1
        tokens += n
        turns += m
        failures.update(reasons)
    reused = len(done)
    finished = reused + missing
    timing = wave / 'label-timing.json'
    pending = [path for path in paths if path.name not in done]

    def progress(i):
        print(f'{wave.name} 打标 {i}/{expected} 场（复用 {reused}），{turns} 回合，{tokens} 监督 token，'
              f'整场丢弃 {dropped.total()}/{i} {dict(dropped)}，回合校验丢弃 {failures.total()}/{turns} '
              f'{dict(failures)}，本次 {monotonic()-started:.1f} 秒', flush=True)

    progress(finished)
    check_failure_rate(turns, failures, final=not pending)
    check_failure_rate(finished, dropped, final=not pending, unit='场次')
    if not pending and timing.exists() and not changed:
        return
    if pending:
        with ProcessPoolExecutor(workers, mp_context=get_context('fork'), initializer=setup) as pool:
            futures = {pool.submit(label_fight, path, out): path for path in pending}
            for i, fut in enumerate(as_completed(futures), finished + 1):
                path = futures[fut]
                try:
                    n, m, reasons, discard = fut.result()
                    if discard:
                        dropped[discard] += 1
                        print(f'{wave.name}/{path.stem} 整场丢弃：{discard}', flush=True)
                    tokens += n
                    turns += m
                    failures.update(reasons)
                    if reasons:
                        print(f'{wave.name}/{path.stem} 回合校验丢弃：{dict(reasons)}', flush=True)
                    if i <= reused + 5 or i % 25 == 0 or i == expected:
                        progress(i)
                    check_failure_rate(turns, failures, final=i == expected)
                    check_failure_rate(i, dropped, final=i == expected, unit='场次')
                except Exception as exc:
                    for other in futures:
                        other.cancel()
                    raise RuntimeError(f'打标停止：{path.stem}：{exc}') from exc
    store(timing, {'seconds': monotonic()-started, 'fights': expected, 'reused_fights': reused,
                   'tokens': tokens, 'turns': turns, 'validation_failures': failures, 'discarded_fights': dropped})


def load_label(path):
    data = load(path)
    marks = data['turns']
    if not isinstance(data.get('rows'), list):
        raise TypeError('标签缺少回合示范列表')
    tokens, turns, failures = label_counts(marks)
    stat = Counter()
    if not data.get('discard'):
        for mark in marks:
            status = mark['status']
            stat[status] += 1
            if mark.get('model') is not None and mark.get('teacher') is not None and not status.startswith(VALIDATION_PREFIX):
                stat['可比较'] += 1
                stat['一致'] += mark['model'] == mark['teacher']
        stat['监督'] += tokens
    return data, tokens, turns, failures, stat


def assemble(root):
    stats = defaultdict(Counter)
    out = root / 'training-data'
    out.mkdir(exist_ok=True)
    total = 0
    failures = Counter()
    paths = sorted(root.glob('wave-*/labels/*.json'))
    with (out / 'turns.partial').open('w') as stream:
        for path in paths:
            try:
                data, tokens, _, _, stat = load_label(path)
                if data.get('discard'):
                    continue
                stats[data['category']].update(stat)
            except (ValueError, KeyError, TypeError, AttributeError):
                failures['汇总发现标签损坏'] += 1
                print(f'汇总丢弃 {path.parent.parent.name}/{path.stem}：标签损坏', flush=True)
                continue
            total += tokens
            for row in data['rows']:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    check_failure_rate(len(paths), failures, final=True, unit='汇总场次')
    (out / 'turns.partial').replace(out / 'turns.jsonl')
    store(out / 'summary.json', {'supervised_tokens': total, 'categories': stats, 'assembly_discards': failures})
    print(f'累计 {total} 监督 token', flush=True)
    return total


def forecast(root):
    summary = load(root / 'training-data/summary.json')
    total = summary['supervised_tokens']
    completed = sum(load(p)['fights'] for p in root.glob('wave-*/label-timing.json'))
    if total <= 0 or completed <= 0:
        raise ValueError('无可用纠偏监督')
    pending = (TARGET-total) * completed / (total*REPS)
    # 按全批产出外推，保证原入场配额且限制单批上限。
    groups = max(200, min(2000, round(pending/200+.5)*200))
    return total, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('mode', choices=('sample', 'label', 'assemble', 'forecast', 'prepare'))
    p.add_argument('--wave', default='wave-001')
    p.add_argument('--probe', type=Path)
    p.add_argument('--size', type=int, default=200)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--holdout', type=Path)
    p.add_argument('--endpoint', action='append')
    p.add_argument('--key-file', type=Path)
    p.add_argument('--workers', type=int, default=64)
    args = p.parse_args()
    wave = args.root / args.wave
    if args.mode == 'assemble':
        assemble(args.root)
    elif args.mode == 'forecast':
        print(*forecast(args.root))
    elif args.mode == 'prepare':
        selection = args.root / 'training-data'
        if load(selection / 'summary.json')['supervised_tokens'] < MIN_TOKENS:
            raise ValueError('纠偏监督量未达到预检下限')
        out = args.root / 'train'
        out.mkdir(exist_ok=True)
        prepare(selection, out, args.workers, args.adapter, holdout=args.holdout, correction_only=True)
    elif args.mode == 'label':
        if not 1 <= args.workers <= 72:
            p.error('CPU 打标只允许 1–72 个单线程进程')
        label(wave, args.workers)
    else:
        wave.mkdir(exist_ok=True)
        t = monotonic()
        plan = freeze(args.root, args.probe, args.size, args.wave, 24)
        store(wave / 'plan-timing.json', {'seconds': monotonic()-t})
        run_batch(wave / 'sample', sampled_jobs(plan, args.adapter), args.workers, args.endpoint, args.key_file,
                  group_chunk=1, tolerate_data_errors=True)


if __name__ == '__main__':
    main()
