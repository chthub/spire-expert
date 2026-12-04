"""Qwen 27B 推理档位配对评测；仅允许本机模型服务。"""

from release_config import path as release_path
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from eval.llm_client import ModelCallError
from harness.combat import Combat, enter
from harness.compare_knowledge import SEEDS, pick
from harness.decision_points import messages as point_messages
from harness.decision_sample import parse
from harness.external_eval import write_row
from harness.loop import Config, combat_loop
from harness.policies import Reply, decode
from harness.protocol import TURN_PROTOCOL_VERSION
from harness.run_combat import entry_hash, read_trace
from scripts.combat_decision_trace import configure, read_entries
from scripts.combat_turn_preview import dumps

ROOT = release_path('THINKING_EVAL_OUTPUTS_GAME_HARNESS_THINKING', 'outputs/combat-tools/thinking')
POINTS = release_path('THINKING_EVAL_OUTPUTS_GAME_HARNESS_POINTS_PANEL_JSONL', 'outputs/combat-tools/points/panel.jsonl')
TOKENIZER = release_path('THINKING_EVAL_MODELS_QWEN3_8_27B_TOKENIZER_JSON', 'models/Qwen3.8-27B/tokenizer.json')
MODEL = 'qwen3.8-27b'
MODES = ('off', 'low', 'medium', 'xhigh')
BATTLE_MAX = 12288
POINT_MAX = 8192
REQUEST_TIMEOUT = 1800  # 56 条并发时给最长 12,288 token 的回复留足时间。


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(TOKENIZER))


def template(mode):
    return {'enable_thinking': False} if mode=='off' else {
        'enable_thinking':True,'reasoning_effort':mode,'preserve_thinking':False}


def reasoning_count(message, choice, usage, mode):
    text = message.get('reasoning')
    if text is None:
        text = message.get('reasoning_content') or ''
    details = usage.get('completion_tokens_details') or {}
    value = details.get('reasoning_tokens')
    if isinstance(value,int) and (value>0 or not text):
        return text, value, '服务计数'
    ids = choice.get('token_ids')
    if ids and mode!='off':
        t = tokenizer()
        end = t.token_to_id('</think>')
        start = t.token_to_id('<think>')
        if end in ids:
            i=ids.index(end)
            j=ids.index(start)+1 if start in ids[:i] else 0
            return text, i-j, '实发 token ID'
        if text and choice.get('finish_reason')=='length' and not message.get('content') and not message.get('tool_calls'):
            return text, len(ids)-(1 if ids[0]==start else 0), '实发 token ID'
    if text:
        return text,len(tokenizer().encode(text,add_special_tokens=False).ids),'原文重分词'
    if mode=='off':
        return '',0,'关闭思考'
    return '',None,'未报告'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self, endpoint, key_file, mode):
        dest = urlsplit(endpoint)
        if dest.scheme!='http' or dest.hostname!='127.0.0.1' or dest.username or dest.password:
            raise ValueError('只允许本机回环端点')
        self.endpoint=endpoint.rstrip('/')+'/chat/completions'
        self.key=key_file.read_text().strip()
        self.mode=mode
        self.opener=build_opener(ProxyHandler({}), NoRedirect())

    def request(self, messages, limit, seed, tools=()):
        options={'model':MODEL,'messages':messages,'max_tokens':limit,'seed':seed,'temperature':.2,
                 'top_p':.95,'chat_template_kwargs':template(self.mode),'return_token_ids':True}
        if tools:
            options.update(tools=tools,tool_choice='auto',parallel_tool_calls=False)
        request=Request(self.endpoint,data=dumps(options).encode(),headers={
            'Authorization':'Bearer '+self.key,'Content-Type':'application/json'},method='POST')
        start=perf_counter()
        try:
            with self.opener.open(request,timeout=REQUEST_TIMEOUT) as res:
                result=json.load(res)
            c=result['choices'][0]
            m=c['message']
            u=result.get('usage') or {}
            text,n,source=reasoning_count(m,c,u,self.mode)
        except HTTPError as exc:
            raise ModelCallError(f'HTTP {exc.code}',perf_counter()-start) from None
        except (OSError,URLError,ValueError,KeyError,TypeError,IndexError) as exc:
            raise ModelCallError(type(exc).__name__,perf_counter()-start) from None
        dt=perf_counter()-start
        usage={**u,'completion_tokens_details':{**(u.get('completion_tokens_details') or {}),'reasoning_tokens':n}}
        return m,c.get('finish_reason'),usage,text,source,dt

    def __call__(self, messages, tools, number):
        m,finish,usage,text,source,dt=self.request(messages,BATTLE_MAX,number-1,tools)
        calls=m.get('tool_calls') or []
        content=m.get('content') or ''
        assistant={'role':'assistant','content':m.get('content')}
        if calls:
            assistant['tool_calls']=calls
        call=None
        if finish!='length' and not m.get('refusal') and len(calls)==1 and calls[0].get('type')=='function':
            f=calls[0]['function']
            call=f['name'],decode(f['arguments'])
        return Reply(assistant,call,usage,finish,int(dt*1e9),error=None if call else '返回须包含一次完整的工具调用'),{
            'assistant_text':content,'reasoning_summary':[text] if text else [],'reasoning_count_source':source,
            'response_content':content,'native_calls':calls}


def battle(job):
    root,row,seed,mode,endpoint,key = job
    path=root/'battles'/mode/f'{seed}-{row["key"]}.jsonl'
    config=Config()
    head={'type':'header','version':TURN_PROTOCOL_VERSION,'policy':'qwen-thinking','model':MODEL,'entry':row['key'],
          'entry_hash':entry_hash(row),'world_seed':seed,'character':row['character'],'room':row['room_type'],
          'mode':mode,'config':asdict(config),'max_tokens':BATTLE_MAX}
    if path.exists():
        rows=read_trace(path)
        if rows[0]!=head:
            raise ValueError('已有样本配置不同')
        if rows[-1]['type']=='result' and rows[-1]['stop']!='模型请求失败':
            return mode,seed,row['key'],rows[-1]['stop']
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial')
    with temp.open('w',encoding='utf-8',buffering=1) as f:
        def log(record):
            f.write(dumps(record)+'\n')

        log(head)
        game=Combat(enter(row,seed),row)
        result=combat_loop(game,Client(endpoint,key,mode),log,config)
        log({'type':'result',**result})
    temp.replace(path)
    return mode,seed,row['key'],result['stop']


def decision(job):
    root,p,mode,rep,endpoint,key = job
    path=root/'points'/mode/f'{p["id"]}-{rep}.jsonl'
    if path.exists():
        old=read_trace(path)[0]
        if old.get('error') is None:
            return old['choice']
    messages,order=point_messages(p)
    row={'id':p['id'],'mode':mode,'rep':rep,'messages':messages}
    try:
        cap = 12 if mode=='off' and rep>=5 else POINT_MAX
        m,finish,usage,text,source,dt=Client(endpoint,key,mode).request(messages,cap,rep)
        content=m.get('content') or ''
        row.update(choice=parse(content,order) if finish!='length' else None,content=content,
                   reasoning_summary=[text] if text else [],reasoning_count_source=source,
                   usage=usage,finish=finish,latency=dt)
    except ModelCallError as exc:
        row.update(choice=None,error=exc.kind,latency=exc.latency_seconds)
    write_row(path,row)
    return row['choice']


def assignments(args):
    if args.kind=='battle':
        keys=release_path('THINKING_EVAL_DATA_COMBAT_PRIOR_SWEEP_CLEAN_KEYS_TXT', 'data/combat_prior/sweep_clean_keys.txt').read_text().split()
        rows=read_entries(release_path('THINKING_EVAL_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries'),keys)
        jobs=[(args.root,rows[k][0],s,m,args.endpoint,args.key_file)
              for k in pick(rows) for s in SEEDS for m in MODES]
    else:
        points=[p for p in read_trace(POINTS) if 'error' not in p]
        jobs=[(args.root,p,mode,i,args.endpoint,args.key_file) for p in points for mode in args.modes
              for i in (range(5,9) if mode=='vote' else range(3))]
        jobs=[(r,p,'off' if m=='vote' else m,i,e,k) for r,p,m,i,e,k in jobs]
    random.Random(20261119).shuffle(jobs)
    return jobs[args.shard::args.shards]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--kind',choices=('battle','points'),required=True)
    p.add_argument('--endpoint',required=True)
    p.add_argument('--key-file',type=Path,required=True)
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--modes',nargs='+',choices=(*MODES,'vote'),default=(*MODES,'vote'))
    args=p.parse_args()
    if not 0<=args.shard<args.shards:
        p.error('分片编号越界')
    configure()
    jobs=assignments(args)
    started=perf_counter()
    pool_type, fn=(ProcessPoolExecutor,battle) if args.kind=='battle' else (ThreadPoolExecutor,decision)
    with pool_type(args.workers) as pool:
        tasks={pool.submit(fn,job):job for job in jobs}
        for i,f in enumerate(as_completed(tasks),1):
            try:
                ans=f.result()
            except (OSError,ValueError,RuntimeError,KeyError,IndexError) as exc:
                print(dumps({'error':type(exc).__name__,'done':i}),flush=True)
                continue
            if args.kind=='battle' or i%100==0 or i==len(tasks):
                print(dumps({'done':i,'total':len(tasks),'result':ans,'wall':perf_counter()-started}),flush=True)


if __name__=='__main__':
    main()
