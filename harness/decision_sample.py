"""四模型离线单选采样，只发送公开页面，无工具执行。"""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

from eval.llm_client import ModelCallError, OpenAIClient
from harness.decision_points import messages
from harness.run_combat import read_trace

DIGITS = re.compile(r'[1-9][0-9]*')


def parse(text, order):
    answer = text.strip()
    if not DIGITS.fullmatch(answer) or len(answer)>len(str(len(order))):
        return None
    n = int(answer)
    return order[n-1] if n<=len(order) else None


def sample(client, point, arm, menu, repetition):
    page, order = messages(point, near=menu=='near')
    temperature = .2 if repetition<5 else 0
    row = {'id':point['id'],'arm':arm,'menu':menu,'rep':repetition,'temperature':temperature}
    extra = {'chat_template_kwargs': {'enable_thinking': False}} if arm.startswith('27b') else {}
    try:
        result, choice, latency = client.completion(page, max_tokens=12, temperature=temperature, top_p=.95,
                                                   seed=repetition, extra_body=extra)
    except ModelCallError as exc:
        return row | {'error':exc.kind,'latency':exc.latency_seconds}
    text = choice.message.content or ''
    usage = result.usage.model_dump() if result.usage else None
    return row | {'content':text,'choice':parse(text,order),'finish':choice.finish_reason,'usage':usage,'latency':latency}


def wanted(points, arms):
    for arm in arms:
        for point in points:
            if 'error' in point:
                continue
            menus = ('full','near') if 1<len(point['band'])<len(point['order']) else ('full',)
            for menu in menus:
                for r in range(6):
                    yield point,arm,menu,r


def key(row):
    return row['id'],row['arm'],row['menu'],row['rep']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--endpoint',required=True)
    p.add_argument('--key-file',required=True,type=Path)
    p.add_argument('--family',choices=('4b','27b'),required=True)
    p.add_argument('--workers',type=int,default=48)
    args=p.parse_args()
    if urlsplit(args.endpoint).hostname!='127.0.0.1':
        p.error('只允许本机服务')
    points=read_trace(args.panel)
    done={key(r) for r in (read_trace(args.output) if args.output.exists() else []) if 'error' not in r}
    name='qwen3-4b-instruct-2507' if args.family=='4b' else 'qwen3.8-27b'
    arms=(args.family+'-base',args.family+'-r5')
    clients={arm:OpenAIClient(base_url=args.endpoint,model=model,api_key=args.key_file.read_text().strip(),timeout=75)
             for arm,model in zip(arms,(name,name+'-r5'),strict=True)}
    try:
        with ThreadPoolExecutor(args.workers) as pool,args.output.open('a',encoding='utf-8',buffering=1) as f:
            todos=[pool.submit(sample,clients[arm],point,arm,menu,r) for point,arm,menu,r in wanted(points,arms)
                   if (point['id'],arm,menu,r) not in done]
            for i,job in enumerate(as_completed(todos),1):
                row=job.result()
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
                if i%200==0 or i==len(todos):
                    print(f'完成 {i}/{len(todos)}',flush=True)
    finally:
        for c in clients.values():
            c.close()


if __name__=='__main__':
    main()
