"""OpenAI 兼容请求、诚实 MCTS 示范和无网络重放。"""
import json
import re
from dataclasses import dataclass
from time import perf_counter_ns

from eval.llm_client import ModelCallError
from harness.combat import Combat
from scripts.combat_turn_preview import grouped, tool_arguments, tool_call

ASCII_NAMES = {'出牌': 'play_cards', '药水': 'potion', '选择': 'choose',
               '结束回合': 'end_turn', '查看': 'inspect_pile', '百科': 'encyclopedia'}
CHINESE_NAMES = {v: k for k, v in ASCII_NAMES.items()}
TEXT_CALL = re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', re.DOTALL)
XML_FUNCTION = re.compile(r'<function=([^<>]+)>\s*(.*?)\s*</function>', re.DOTALL)
XML_PARAMETER = re.compile(r'<parameter=([^<>]+)>\s*(.*?)\s*</parameter>\s*', re.DOTALL)


@dataclass
class Reply:
    assistant: dict
    call: tuple[str, object] | None = None
    usage: dict | None = None
    finish_reason: str | None = None
    model_io_ns: int = 0
    search_ns: int = 0
    error: str | None = None


def decode(text):
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def parse_text(text, tools=()):
    if text.count('<tool_call>') != 1 or text.count('</tool_call>') != 1:
        return None
    match = TEXT_CALL.search(text)
    obj = decode(match[1]) if match else None
    if isinstance(obj, dict) and set(obj) == {'name', 'arguments'} and isinstance(obj['name'], str):
        return obj['name'], obj['arguments']
    # 27B 原生模板的同一标签中，函数与参数使用 XML 形式。
    if match and (xml := XML_FUNCTION.fullmatch(match[1])):
        name, parameters = xml.groups()
        schema = next((t['function']['parameters'] for t in tools if t['function']['name'] == name), None)
        if schema is None:
            return None
        props, args = schema.get('properties', {}), {}
        while parameters:
            pair = XML_PARAMETER.match(parameters)
            if pair is None or pair[1] in args or pair[1] not in props:
                return None
            spec = props[pair[1]]
            args[pair[1]] = pair[2] if spec.get('type') == 'string' or 'enum' in spec else decode(pair[2])
            parameters = parameters[pair.end():]
        return name, args
    return None


def ascii_schemas(tools):
    return [{**tool, 'function': {**fn, 'name': ASCII_NAMES[fn['name']]}}
            for tool in tools for fn in [tool['function']]]


class OpenAIPolicy:
    def __init__(self, client, *, ascii_names=False, text_calls=False,
                 reasoning_effort=None, seed=None, temperature=None, template=None, top_p=None):
        self.client, self.ascii_names, self.text_calls = client, ascii_names, text_calls
        self.reasoning_effort, self.seed, self.temperature = reasoning_effort, seed, temperature
        self.template, self.top_p = template, top_p

    def __call__(self, messages, tools, number):
        options = {'tools': tools, 'tool_choice': 'none' if self.text_calls else 'auto', 'parallel_tool_calls': False}
        if self.reasoning_effort is None:
            options['max_tokens'] = self.client.max_tokens
        else:
            options.update(reasoning_effort=self.reasoning_effort, max_completion_tokens=self.client.max_tokens)
        if self.temperature is not None:
            options['temperature'] = self.temperature
        if self.template is not None:
            options['extra_body'] = {'chat_template_kwargs': self.template}
        if self.top_p is not None:
            options['top_p'] = self.top_p
        if self.seed is not None:
            options['seed'] = (self.seed + number - 1) % (2**32)
        result, choice, seconds = self.client.completion(messages, **options)
        m = choice.message
        content = m.content or ''
        assistant = {'role': 'assistant', 'content': m.content}
        calls = [c.model_dump(exclude_none=True) for c in (m.tool_calls or ())]
        if calls:
            assistant['tool_calls'] = calls
        call = None
        if choice.finish_reason != 'length' and not m.refusal:
            if self.text_calls and not calls and (parsed := parse_text(content, tools)) is not None:
                name, args = parsed
                assistant = {'role': 'assistant', 'tool_calls': [tool_call(name, args, f'call_{number}')]}
                call = parsed
            elif len(calls) == 1 and calls[0].get('type') == 'function':
                fn = calls[0]['function']
                name = CHINESE_NAMES.get(fn['name'], '') if self.ascii_names else fn['name']
                call = name, decode(fn['arguments'])
        return Reply(assistant, call, result.usage.model_dump() if result.usage else None,
                     choice.finish_reason, int(seconds * 1e9), error=None if call else '返回须包含一次完整的工具调用',
                     ), {'options': options, 'response_content': content, 'native_calls': calls}


def vllm_raw_policy(client, *, temperature, top_p, seed=0):
    """走同一服务模板，再直接续写 token，绕开聊天端点对 XML 的过滤。"""
    from openai import OpenAIError

    def decide(messages, tools, number):
        started = perf_counter_ns()
        render = {'model': client.model, 'messages': messages, 'tools': tools,
                  'add_generation_prompt': True, 'chat_template_kwargs': {'enable_thinking': False}}
        options = {'max_tokens': client.max_tokens, 'temperature': temperature, 'top_p': top_p,
                   'seed': (seed + number - 1) % (2**32)}
        try:
            page = client.client.post('../tokenize', cast_to=object, body=render)
            result = client.client.completions.create(model=client.model, prompt=page['tokens'], **options)
        except OpenAIError as exc:
            raise ModelCallError(type(exc).__name__, (perf_counter_ns()-started)/1e9) from None
        elapsed = perf_counter_ns()-started
        if not result.choices:
            raise ModelCallError('EmptyChoices', elapsed/1e9)
        choice = result.choices[0]
        content = choice.text
        call = parse_text(content, tools) if choice.finish_reason != 'length' else None
        assistant = {'role': 'assistant', 'content': content}
        if call:
            name, args = call
            assistant = {'role': 'assistant', 'tool_calls': [tool_call(name, args, f'call_{number}')]}
        usage = result.usage.model_dump() if result.usage else None
        return Reply(assistant, call, usage, choice.finish_reason, elapsed,
                     error=None if call else '返回须包含一次完整的工具调用'), {
                         'options': options, 'prompt_token_ids': page['tokens'], 'response_content': content,
                     }

    return decide


class MCTS:
    def __init__(self, game, seed, sims):
        from sim.env import CombatTeacher

        self.teacher = CombatTeacher(seed=seed, sims=sims, boss_sims=sims).agent
        self.direct = Combat(game.rm.clone(), game.row, legacy_turns=game.legacy_turns)
        self.groups = grouped(self.steps())

    def steps(self):
        for _ in range(3000):
            if self.direct.terminal:
                return
            yield self.direct.advance(None, direct=self.teacher.step)
        raise RuntimeError('老师超过3000步')

    def __call__(self, messages, tools, number):
        start = perf_counter_ns()
        group = next(self.groups)
        name, args, _ = tool_arguments(group)
        assistant = {'role': 'assistant', 'tool_calls': [tool_call(name, args, f'call_{number}')]}
        return Reply(assistant, (name, args), search_ns=perf_counter_ns()-start), {}


class Replay:
    def __init__(self, rows):
        self.rows = list(rows)

    def __call__(self, messages, tools, number):
        record = self.rows[number-1]
        if record['messages'] != messages or record['tools'] != tools:
            raise ValueError(f'第{number}步请求与日志不符')
        if record.get('model_error'):
            raise ModelCallError(record['model_error'], 0)
        reply = record['assistant']
        return Reply(reply, tuple(record['call']) if record['call'] is not None else None,
                     record['usage'], record['finish_reason'], error=record.get('protocol_error')), record['wire']

    def verify(self, record):
        expected = self.rows[record['number']-1]
        if (expected.get('return', '').encode() != record.get('return', '').encode()
                or expected.get('applied') != record.get('applied') or expected['stop'] != record['stop']):
            raise ValueError(f"第{record['number']}步工具返回、已执行动作或停点与日志不符")
