"""房间层调用 combat_loop；幕／局层留在调用侧。"""
from collections import Counter
from dataclasses import dataclass
from time import perf_counter_ns

from eval.llm_client import ModelCallError
from harness.policies import ascii_schemas
from harness.tools import REGISTRY, dispatch
from scripts.combat_turn_preview import NEW_TURN, SYSTEM

MAX_CALLS_PER_TURN = 30


@dataclass(frozen=True)
class Config:
    calls_per_turn: int = MAX_CALLS_PER_TURN
    max_turns: int = 300
    ascii_names: bool = False

    def __post_init__(self):
        if not 1 <= self.calls_per_turn <= MAX_CALLS_PER_TURN:
            raise ValueError(f'单回合最多{MAX_CALLS_PER_TURN}次调用')


def turn_loop(game, policy, log, config, counters):
    start = perf_counter_ns()
    history = [{'role': 'system', 'content': SYSTEM},
               {'role': 'user', 'content': game.board.page.text(game.label(), opening=True)}]
    game.ns['render'] += perf_counter_ns()-start
    tools = [schema for schema, _ in REGISTRY.values()]
    if config.ascii_names:
        tools = ascii_schemas(tools)
    for _ in range(config.calls_per_turn):
        started = perf_counter_ns()
        turns = game.segment
        counters['requests'] += 1
        number = counters['requests']
        before = game.ns.copy()
        applied_at = len(game.ledger)
        row = {'type': 'request', 'number': number, 'segment': turns, 'round': game.label(), 'messages': list(history), 'tools': tools}
        try:
            reply, wire = policy(row['messages'], tools, number)
        except ModelCallError as exc:
            game.ns['model_io'] += int(exc.latency_seconds * 1e9)
            row.update(model_error=exc.kind, stop='模型请求失败',
                       ns={'model_io':int(exc.latency_seconds * 1e9)})
            log(row)
            return '模型请求失败'
        game.ns.update(model_io=reply.model_io_ns, search=reply.search_ns)
        row.update(assistant=reply.assistant, call=reply.call, usage=reply.usage,
                   finish_reason=reply.finish_reason, wire=wire, protocol_error=reply.error)
        for field in ('assistant_text', 'reasoning_summary'):
            if field in wire:
                row[field] = wire[field]
        payload, stop, applied = dispatch(game, *(reply.call or ('', None)))
        row.update(return_=payload, stop=stop, applied=[list(k) if k[0] != 'choose' else [k[0], list(k[1])] for k in applied],
                   ledger=game.ledger[applied_at:])
        row['return'] = row.pop('return_')
        history.append(reply.assistant)
        calls = reply.assistant.get('tool_calls', ())
        if calls:
            history.extend({'role': 'tool', 'tool_call_id': call['id'], 'content': payload} for call in calls)
        else:
            history.append({'role': 'user', 'content': payload})
        if verify := getattr(policy, 'verify', None):
            verify(row)
        timing = {key: game.ns[key]-before[key] for key in ('model_io', 'search', 'simulator', 'render')}
        timing['glue'] = max(0, perf_counter_ns()-started-sum(timing.values()))
        row['ns'] = timing
        log(row)
        if game.terminal:
            return '战斗结束'
        if game.segment != turns:
            return NEW_TURN
    return '回合调用上限'


def combat_loop(game, policy, log, config=Config(), *, started=None):
    started = perf_counter_ns() if started is None else started
    counters = Counter()
    for _ in range(config.max_turns):
        if game.terminal:
            stop = '战斗结束'
            break
        stop = turn_loop(game, policy, log, config, counters)
        if stop != NEW_TURN:
            break
    else:
        stop = '战斗回合上限'
    result = game.outcome() | {'stop': stop, 'requests': counters['requests']}
    if hasattr(policy, 'direct'):
        direct = policy.direct.outcome()
        raw, direct_raw = game.board.raw, policy.direct.board.raw
        differences = sorted(k for k in raw.keys() | direct_raw.keys() if raw.get(k) != direct_raw.get(k))
        # 归并的同牌面选项可能引用不同卡实例。终局对照以胜负、账本、玩家、敌人与实际退出阶段为准。
        direct_match = (game.terminal and game.outcome() == direct and differences in ([], ['deck'])
                        and game.ledger == policy.direct.ledger and game.rm.phase() == policy.direct.rm.phase())
        result.update(direct=direct, direct_match=direct_match, direct_snapshot_diff=differences)
    wall = perf_counter_ns()-started
    ns = dict(game.ns)
    ns['glue'] = max(0, wall-sum(ns.values()))
    return result | {'wall_ns': wall, 'ns': ns}
