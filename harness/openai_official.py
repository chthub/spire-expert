"""官方 Responses：固定目的地、公开请求检查和有限重试。"""

from release_config import path as release_path
import getpass
import json
import re
import socket
import ssl
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)

from eval.llm_client import ModelCallError
from harness.policies import CHINESE_NAMES, Reply, decode

MODEL = 'gpt-6.2-sol'
API = 'https://api.openai.com/v1/responses'
KEY_FILE = release_path('OPENAI_OFFICIAL_LOCAL_GPT_API_KEY', 'local/GPT-api-key')
USER_AGENT = 'OpenAI-API-Client/1.0'
PRIVATE = re.compile(
    r'[\w.+%-]+@[\w.-]+\.[a-zA-Z]{2,}|(?:https?|file|ssh)://|'
    r'(?<![\w/])(?:~|\.{1,2}|[a-zA-Z]:)?[/\\](?:[a-zA-Z_][\w.-]*[/\\]|(?:home|tmp|root|etc|mnt|bmbl_data)\b)|'
    r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b|\b[a-zA-Z0-9.-]+\.(?:local|internal|localhost)\b|'
    r'(?:用户名|主机名|邮箱|本机路径|user(?:name)?|hostname|email)\s*[:=：]\s*[\w./\\@-]+|'
    r'\b(?:sk-[a-zA-Z0-9_-]{12,}|Bearer\s+[a-zA-Z0-9._-]{8,})', re.IGNORECASE,
)


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for name, item in value.items():
            yield name
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def public_check(value, *, identities=(), secret=''):
    names = [re.compile(r'(?<![a-zA-Z0-9_])'+re.escape(n)+r'(?![a-zA-Z0-9_])', re.IGNORECASE)
             for n in identities if len(n)>=2]
    for field in strings(value):
        text = unicodedata.normalize('NFKC', field)
        if (secret and secret in field) or PRIVATE.search(text) or any(p.search(text) for p in names):
            # 绝不在异常里复述命中的字段。
            raise ModelCallError('出站内容检查失败', 0)


def response_input(messages):
    rows = []
    for m in messages:
        if m['role']=='tool':
            rows.append({'type':'function_call_output','call_id':m['tool_call_id'],'output':m['content']})
        elif m['role']=='assistant':
            rows.extend({'type':'function_call','call_id':c['id'],**c['function']} for c in m.get('tool_calls',()))
        else:
            rows.append({'role':m['role'],'content':m['content']})
    return rows


def unpack_response(data):
    output = data['output']
    content = ''.join(c['text'] for item in output if item['type']=='message' for c in item['content']
                      if c['type']=='output_text')
    summary = [part['text'] for item in output if item['type']=='reasoning'
               for part in item.get('summary',()) if part['type']=='summary_text']
    calls = [{'type':'function','function':{'name':item['name'],'arguments':item['arguments']}}
             for item in output if item['type']=='function_call']
    details = data.get('incomplete_details') or {}
    stop = 'tool_calls' if calls else 'stop'
    if data['status']=='incomplete':
        reason = details.get('reason')
        stop = 'length' if reason=='max_output_tokens' else reason or 'incomplete'
    if data['status'] not in {'completed','incomplete'}:
        raise ValueError('响应未完成')
    u = data.get('usage') or {}
    usage = {'prompt_tokens':u.get('input_tokens',0),'completion_tokens':u.get('output_tokens',0),
             'prompt_tokens_details':u.get('input_tokens_details') or {},
             'completion_tokens_details':u.get('output_tokens_details') or {}}
    return {'usage':usage}, {'message':{'content':content,'tool_calls':calls},'finish_reason':stop,
                             'reasoning_summary':summary}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Official:
    def __init__(self, key_file=KEY_FILE, *, endpoint=API, effort='high', max_tokens=4096,
                 timeout=120, attempts=3, pause=sleep, test_loopback=False):
        target = urlsplit(endpoint)
        local_test = test_loopback and target.scheme=='http' and target.hostname=='127.0.0.1'
        if (endpoint!=API and not local_test) or target.username or target.password or target.query or target.fragment:
            raise ValueError('接口地址未列入允许范围')
        if effort not in {'high','low'} or not 1<=attempts<=3:
            raise ValueError('推理强度或重试配置不符')
        try:
            secret = key_file.read_text(encoding='utf-8').strip()
        except (OSError, UnicodeError):
            raise ModelCallError('密钥文件不可读', 0) from None
        if not secret or any(ch.isspace() or not ch.isascii() for ch in secret):
            raise ModelCallError('密钥为空或格式错误', 0)
        self._secret = secret
        self._identities = (getpass.getuser(), socket.gethostname(), socket.getfqdn())
        # 使用主机的系统根证书；独立 Python 环境的默认查找路径可能不指向此证书包。
        system_ca = Path('/etc/pki/tls/certs/ca-bundle.crt')
        tls = ssl.create_default_context(cafile=str(system_ca) if system_ca.is_file() else None)
        self.opener = build_opener(ProxyHandler({}),NoRedirect(),HTTPSHandler(context=tls))
        self.effort, self.max_tokens = effort, max_tokens
        self.endpoint, self.timeout, self.attempts, self.pause = endpoint, timeout, attempts, pause

    def check(self, value):
        public_check(value, identities=self._identities, secret=self._secret)

    def request(self, messages, tools=()):
        started = perf_counter()
        self.check(messages)
        self.check(tools)
        options = {'reasoning':{'effort':self.effort,'summary':'auto'},'max_output_tokens':self.max_tokens,'store':False}
        if tools:
            options.update(tools=[{'type':'function','strict':False,**tool['function']} for tool in tools],
                           tool_choice='auto',parallel_tool_calls=False)
        body = json.dumps({'model':MODEL,'input':response_input(messages),**options},ensure_ascii=False).encode()
        req = Request(self.endpoint, data=body, headers={'Authorization':'Bearer '+self._secret,
                      'Content-Type':'application/json','User-Agent':USER_AGENT}, method='POST')
        for i in range(self.attempts):
            retry = False
            try:
                with self.opener.open(req,timeout=self.timeout) as res:
                    payload = res.read().decode('utf-8')
                data = json.loads(payload)
                if self._secret in payload or any(self._secret in x for x in strings(data)):
                    raise ModelCallError('响应包含受保护内容', perf_counter()-started)
                usage, choice = unpack_response(data)
                return usage, choice, options, perf_counter()-started
            except HTTPError as exc:
                status = exc.code
                exc.close()
                kind = f'HTTP {status}'
                retry = status in {408,429}
            except (TimeoutError, URLError) as exc:
                retry = isinstance(exc,TimeoutError) or isinstance(getattr(exc,'reason',None),TimeoutError)
                kind = '超时' if retry else '连接失败'
            except (KeyError, IndexError, TypeError, ValueError, OSError):
                kind = '响应格式或传输失败'
            if not retry or i+1==self.attempts:
                raise ModelCallError(kind,perf_counter()-started) from None
            self.pause(2**i)
        raise AssertionError('重试循环未返回')

    def __call__(self, messages, tools, number):
        data, choice, options, seconds = self.request(messages,tools)
        m = choice['message']
        raw = m.get('tool_calls') or []
        assistant = {'role':'assistant','content':''}
        call = None
        if len(raw)==1 and isinstance(raw[0],dict) and raw[0].get('type')=='function' and not m.get('refusal'):
            fn = raw[0].get('function') or {}
            name = fn.get('name','')
            arguments = fn.get('arguments')
            args = decode(arguments) if isinstance(arguments,str) else None
            if choice.get('finish_reason') not in {'length','content_filter'}:
                try:
                    # 对端文字不能随工具历史回流；只保留安全的结构化参数和本地调用编号。
                    self.check(args)
                except ModelCallError:
                    pass
                else:
                    if isinstance(name,str) and name in CHINESE_NAMES and isinstance(args,dict):
                        call = CHINESE_NAMES[name], args
                        assistant['tool_calls'] = [{'id':f'call_{number}','type':'function',
                                                    'function':{'name':name,'arguments':arguments}}]
        wire = {'options':{k:v for k,v in options.items() if k!='tools'},
                'response_content':m.get('content'),'native_calls':raw,
                'assistant_text':m.get('content'),'reasoning_summary':choice['reasoning_summary']}
        return Reply(assistant,call,data.get('usage'),choice.get('finish_reason'),int(seconds*1e9),
                     error=None if call else '返回须包含一次完整的工具调用'),wire
