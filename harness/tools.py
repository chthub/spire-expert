"""六个工具复用预览的绑定、停点、页面及百科。"""
from time import perf_counter_ns

from harness.tool_schema import TOOLS
from scripts.combat_turn_preview import (
    FINISHED,
    INVALID,
    Result,
    batch_result,
    query_result,
    stop_reason,
)
from sim.combat_encyclopedia import encyclopedia as lookup


def action(game, name, items, *, end=False):
    steps, timing = [], []

    def advance(key):
        step = game.advance(key)
        steps.append(step)
        return step

    start = perf_counter_ns()
    old_sim, old_render = game.ns['simulator'], game.ns['render']
    result = batch_result(game.preview.public, game.board, name, items, advance, timing,
                          end_turn=end, round_label=game.label(), separate_turns=not game.legacy_turns)
    text = result.text()
    # 预览会分别量出绑定与停点；其余为结果排版和事件本地化。
    game.ns['render'] += max(0, perf_counter_ns()-start - sum(timing)
                             - (game.ns['simulator']-old_sim) - (game.ns['render']-old_render))
    reason = INVALID if '项不合法：' in result.reason else result.reason
    if steps and stop_reason(steps[-1]) != FINISHED and reason == FINISHED:
        reason = stop_reason(steps[-1])
    return text, reason, [s.key for s in steps]


def play(game, args):
    return action(game, '出牌', args['序列'], end=args.get('结束回合', False))


def potion(game, args):
    return action(game, '药水', [args])


def choose(game, args):
    return action(game, '选择', [args])


def end_turn(game, args):
    return action(game, '结束回合', [args])


def inspect(game, args):
    return query_result(game.board, game.preview.public, args), '查询', []


def encyclopedia(game, args):
    return lookup(args['关键词']), '查询', []


REGISTRY = {schema['function']['name']: (schema, handler) for schema, handler in
            zip(TOOLS, (play, potion, choose, end_turn, inspect, encyclopedia), strict=True)}


def matches(value, spec):
    types = {'integer': int, 'string': str, 'boolean': bool, 'array': list}
    expected = spec.get('type')
    return (expected is None or type(value) in [types[t] for t in ([expected] if isinstance(expected, str) else expected)]) and (
        'enum' not in spec or value in spec['enum'])


def dispatch(game, name, args):
    if name in REGISTRY and isinstance(args, dict):
        schema, handler = REGISTRY[name]
        spec = schema['function']['parameters']
        props = spec.get('properties', {})
        if set(spec.get('required', ())) <= args.keys() <= props.keys() and all(
                matches(value, props[key]) for key, value in args.items()):
            if name in {'查看', '百科'}:
                start = perf_counter_ns()
                result = handler(game, args)
                game.ns['render'] += perf_counter_ns()-start
                return result
            return handler(game, args)
    return (Result('第1项不合法：工具名称或参数不符合定义', [], [], game.board.page.text(game.label())).text(),
            INVALID, [])
