"""三个协议的薄适配；日志只记录白名单计量字段。"""
import json
import os
import stat
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from .names import NAMES, REVERSE


def secret(env=None, file=None):
    if file:
        p = Path(file)
        if stat.S_IMODE(p.stat().st_mode) != 0o600:
            raise ValueError('密钥文件权限须为0600')
        return p.read_text().strip()
    return os.environ.get(env or 'OPENAI_API_KEY', '')


def meter(value):
    """只接受数值计量；供应商任意字符串不进入日志。"""
    if type(value) is int:
        return value
    if isinstance(value, dict):
        return {k: v for k, v in value.items() if k in (
            'cached_tokens', 'reasoning_tokens', 'audio_tokens',
            'accepted_prediction_tokens', 'rejected_prediction_tokens') and type(v) is int}
    return None


class Provider:
    def __init__(self, protocol, model, base_url, key_env=None, key_file=None,
                 reasoning=None, max_tokens=2048, rpm: float=60, retries=3,
                 usage_path=None, transport=None):
        if protocol not in ('chat', 'responses', 'anthropic'):
            raise ValueError('未知协议')
        if rpm <= 0 or retries < 0 or max_tokens <= 0:
            raise ValueError('rpm和max_tokens须为正，retries须非负')
        self.protocol, self.model = protocol, model
        self.base_url = base_url.rstrip('/')
        # URL凭据永不进入日志；配置拒绝URL中携带密钥。
        u = httpx.URL(base_url)
        if u.userinfo or u.query:
            raise ValueError('端点不得携带凭据或查询参数')
        self.key = secret(key_env or ('ANTHROPIC_API_KEY' if protocol == 'anthropic' else 'OPENAI_API_KEY'), key_file)
        self.reasoning, self.max_tokens = reasoning, max_tokens
        self.interval, self.retries = 60 / rpm, retries
        self.usage_path = Path(usage_path) if usage_path else None
        self.http = httpx.Client(transport=transport, timeout=240)
        self.lock, self.last = threading.Lock(), 0.

    def payload(self, messages, tools):
        messages, tools = json.loads(json.dumps([messages, tools]))
        for t in tools:
            f = t['function']
            f['name'] = NAMES.get(f['name'], f['name'])
        for m in messages:
            if self.protocol != 'anthropic':
                m.pop('_anthropic_blocks', None)
            if self.protocol != 'responses':
                m.pop('_response_reasoning', None)
            for t in m.get('tool_calls', []):
                f = t['function']
                f['name'] = NAMES.get(f['name'], f['name'])
        common: dict[str, Any] = dict(model=self.model)
        if self.protocol == 'chat':
            common.update(messages=messages, tools=tools, parallel_tool_calls=False,
                          max_completion_tokens=self.max_tokens)
            if self.reasoning:
                common['reasoning_effort'] = self.reasoning
            return '/chat/completions', common
        if self.protocol == 'responses':
            items = []
            for m in messages:
                if m['role'] == 'tool':
                    items.append(dict(type='function_call_output', call_id=m['tool_call_id'], output=m['content']))
                elif m.get('tool_calls'):
                    items.extend(m.get('_response_reasoning', []))
                    if m.get('content'):
                        items.append(dict(role='assistant', content=m['content']))
                    items.extend(dict(type='function_call', call_id=t['id'], **t['function']) for t in m['tool_calls'])
                else:
                    items.append(m)
            common.update(input=items, tools=[dict(type='function', **t['function']) for t in tools],
                          max_output_tokens=self.max_tokens, store=False, parallel_tool_calls=False, include=['reasoning.encrypted_content'])
            if self.reasoning:
                common['reasoning'] = dict(effort=self.reasoning)
            return '/responses', common
        converted, system = [], []
        for m in messages:
            role = m['role']
            if role == 'system':
                system.append(m['content'])
                continue
            blocks = []
            # 原生thinking/signature原样返回，支持下一轮工具结果续接。
            if m.get('_anthropic_blocks'):
                blocks = m['_anthropic_blocks']
            elif role == 'tool':
                blocks = [dict(type='tool_result', tool_use_id=m['tool_call_id'], content=m['content'])]
                role = 'user'
            else:
                if m.get('content'):
                    blocks.append(dict(type='text', text=m['content']))
                blocks.extend(dict(type='tool_use', id=t['id'], name=t['function']['name'],
                                   input=json.loads(t['function']['arguments'])) for t in m.get('tool_calls', []))
            if converted and converted[-1]['role'] == role:
                converted[-1]['content'].extend(blocks)
            else:
                converted.append(dict(role=role, content=blocks))
        common.update(messages=converted, system='\n'.join(system), max_tokens=self.max_tokens,
                      tool_choice=dict(type='auto', disable_parallel_tool_use=True),
                      tools=[dict(name=t['function']['name'], description=t['function'].get('description', ''),
                                  input_schema=t['function']['parameters']) for t in tools])
        if self.reasoning:
            if isinstance(self.reasoning, dict):
                common['thinking'] = self.reasoning
            else:
                common['thinking'] = dict(type='adaptive')
                common['output_config'] = dict(effort=self.reasoning)
        return '/messages', common

    def complete(self, messages, tools) -> dict[str, Any]:
        path, body = self.payload(messages, tools)
        headers = {'anthropic-version': '2023-06-01'} if self.protocol == 'anthropic' else {}
        if self.key:
            headers['x-api-key' if self.protocol == 'anthropic' else 'Authorization'] = self.key if self.protocol == 'anthropic' else 'Bearer ' + self.key
        request_id = uuid.uuid4().hex
        for attempt in range(self.retries + 1):
            with self.lock:
                time.sleep(max(0, self.interval - (time.monotonic() - self.last)))
                self.last = time.monotonic()
            start = time.monotonic()
            response = None
            try:
                response = self.http.post(self.base_url + path, json=body, headers=headers)
                raw = response.json() if response.is_success else {}
            except (httpx.TransportError, ValueError):
                raw = {}
            status = response.status_code if response is not None else None
            usage = raw.get('usage', {})
            record = dict(request_id=request_id, protocol=self.protocol, attempt=attempt, status=status,
                          seconds=time.monotonic()-start, usage={k: meter(usage[k]) for k in (
                              'prompt_tokens', 'completion_tokens', 'input_tokens', 'output_tokens',
                              'cache_read_input_tokens', 'cache_creation_input_tokens',
                              'input_tokens_details', 'output_tokens_details', 'prompt_tokens_details',
                              'completion_tokens_details') if k in usage})
            if self.usage_path:
                with self.usage_path.open('a') as f:
                    f.write(json.dumps(record) + '\n')
            if status is not None and 200 <= status < 300:
                return self.normalize(raw)
            if status is not None and status != 429 and status < 500:
                raise RuntimeError(f'提供方HTTP状态{status}')
            if attempt == self.retries:
                raise RuntimeError('提供方重试耗尽')
            delay = response.headers.get('retry-after', '') if response is not None else ''
            time.sleep(min(120, float(delay) if delay.replace('.', '', 1).isdigit() else 2**attempt))

        raise RuntimeError('提供方未返回结果')

    def normalize(self, raw):
        message: dict[str, Any]
        if self.protocol == 'chat':
            message = raw['choices'][0]['message']
        elif self.protocol == 'responses':
            message = dict(role='assistant', content='', tool_calls=[])
            for item in raw.get('output', []):
                if item['type'] == 'function_call':
                    message['tool_calls'].append(dict(id=item['call_id'], type='function', function=dict(name=item['name'], arguments=item['arguments'])))
                elif item['type'] == 'message':
                    message['content'] += ''.join(c.get('text', '') for c in item['content'])
            message['_response_reasoning'] = [item for item in raw.get('output', []) if item['type'] == 'reasoning']
        else:
            message = dict(role='assistant', content='', tool_calls=[], _anthropic_blocks=raw['content'])
            for item in raw['content']:
                if item['type'] == 'tool_use':
                    message['tool_calls'].append(dict(id=item['id'], type='function', function=dict(name=item['name'], arguments=json.dumps(item['input'], ensure_ascii=False))))
                elif item['type'] == 'text':
                    message['content'] += item['text']
        for t in message.get('tool_calls', []):
            f = t['function']
            f['name'] = REVERSE.get(f['name'], f['name'])
        return dict(message=message, usage=raw.get('usage', {}))

    def close(self):
        self.http.close()
