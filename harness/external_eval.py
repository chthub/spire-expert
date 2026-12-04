"""官方模型战斗评测：先小样核算，再按冻结面板续跑。"""

from release_config import path as release_path
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter_ns

from eval.llm_client import ModelCallError
from harness.combat import Combat, enter
from harness.compare_knowledge import SEEDS, pick
from harness.decision_points import messages
from harness.decision_sample import parse
from harness.loop import Config, combat_loop
from harness.openai_official import MODEL, Official
from harness.protocol import TURN_PROTOCOL_VERSION
from harness.run_combat import entry_hash, read_trace
from scripts.combat_decision_trace import configure, read_entries
from scripts.combat_turn_preview import dumps

ROOT = release_path('EXTERNAL_EVAL_OUTPUTS_GAME_HARNESS_EXTERNAL', 'outputs/combat-tools/external')
PANEL = release_path('EXTERNAL_EVAL_OUTPUTS_GAME_HARNESS_POINTS_PANEL_JSONL', 'outputs/combat-tools/points/panel.jsonl')
ENTRIES = release_path('EXTERNAL_EVAL_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries')
POINT_CAP = 1536


def write_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial')
    temp.write_text(dumps(row)+'\n',encoding='utf-8')
    temp.replace(path)


def battle(task):
    directory,row,seed,effort = task
    path = directory/f'{seed}-{row["key"]}.jsonl'
    config = Config(ascii_names=True)
    header = {'type':'header','version':TURN_PROTOCOL_VERSION,'model':MODEL,'reasoning_effort':effort,
              'reasoning_summary':'auto','entry':row['key'],'entry_hash':entry_hash(row),'world_seed':seed,
              'character':row['character'],'room':row['room_type'], 'policy':'official'}
    if path.exists():
        old = read_trace(path)
        if old[0]!=header:
            raise ValueError('入场或配置不一致')
        if old[-1].get('stop') not in {'模型请求失败','接口失败'}:
            return old[-1]
    directory.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.partial')
    started = perf_counter_ns()
    with tmp.open('w',encoding='utf-8',buffering=1) as f:
        def log(record):
            f.write(dumps(record)+'\n')

        log(header)
        try:
            policy = Official(effort=effort)
            result = combat_loop(Combat(enter(row,seed),row),policy,log,config,started=started)
        except ModelCallError as exc:
            result = {'terminal':False,'outcome':None,'stop':'接口失败','model_error':exc.kind}
        if result['stop']=='模型请求失败':
            result['stop']='接口失败'
        finish = {'type':'result','entry':row['key'],'world_seed':seed,**result}
        log(finish)
    tmp.replace(path)
    return finish


def panel_rows():
    return [p for p in read_trace(PANEL) if 'error' not in p]


def point_requests(panel):
    for p in panel:
        menus = ('full','near') if 1<len(p['band'])<len(p['actions']) else ('full',)
        for menu in menus:
            page,order = messages(p,near=menu=='near')
            for i in range(3):
                yield p['id'],menu,i,page,order


def point(task):
    root,ident,menu,i,page,order = task
    path = root/'points'/f'{ident}-{menu}-{i}.jsonl'
    if path.exists():
        existing = read_trace(path)[0]
        if not existing.get('error'):
            return existing
    r = {'id':ident,'menu':menu,'rep':i,'arm':MODEL,'messages':page}
    try:
        result, choice, _, elapsed = Official(max_tokens=POINT_CAP).request(page)
        content = choice['message'].get('content') or ''
        r.update(choice=parse(content,order),content=content,reasoning_summary=choice['reasoning_summary'],
                 usage=result.get('usage'),latency=elapsed)
    except ModelCallError as exc:
        r.update(error=exc.kind,latency=exc.latency_seconds)
    write_row(path,r)
    return r


def usage(row):
    u = row.get('usage') or {}
    return (u.get('prompt_tokens',0),u.get('completion_tokens',0),
            (u.get('completion_tokens_details') or {}).get('reasoning_tokens',0),
            (u.get('prompt_tokens_details') or {}).get('cached_tokens',0))


def forecast(pilot, points):
    if len(pilot)!=5 or any(r[-1]['stop']=='接口失败' for r in pilot):
        return {'ready':False,'reason':'小样未齐或接口失败'}
    counts = [sum(usage(x)[j] for r in pilot for x in r) for j in (0,1)]
    if min(counts)<=0:
        return {'ready':False,'reason':'小样没有完整计费统计'}
    # 逐点输入按 UTF-8 字节上界另加 128 的包装余量；输出按每请求的硬上限。
    point_input = sum(len(dumps(page).encode())+128 for _,_,_,page,_ in points)
    return {'ready':True,'battle_input':14*counts[0],'battle_output':14*counts[1],
            'point_input_upper':point_input,'point_output_upper':len(points)*POINT_CAP,
            'input':14*counts[0]+point_input,'output':14*counts[1]+len(points)*POINT_CAP}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('pilot','full'),required=True)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if not 1<=args.workers<=8:
        p.error('并发最多8场战斗')
    try:
        client=Official()
    except ModelCallError as exc:
        print(exc.kind,flush=True)
        return 1
    configure()
    keys=release_path('EXTERNAL_EVAL_DATA_COMBAT_PRIOR_SWEEP_CLEAN_KEYS_TXT', 'data/combat_prior/sweep_clean_keys.txt').read_text().split()
    entries=read_entries(ENTRIES,keys)
    chosen=[entries[k][0] for k in pick(entries)]
    sample={}
    for r in chosen:
        if r['room_type']=='monster':
            sample.setdefault(r['character'],r)
    if args.phase=='pilot':
        jobs=[(args.root/'pilot',r,SEEDS[0],'high') for r in sample.values()]
        with ProcessPoolExecutor(args.workers,mp_context=get_context('spawn')) as pool:
            for r in pool.map(battle,jobs):
                print(dumps(r),flush=True)
        return 0
    pilot=[read_trace(path) for path in sorted((args.root/'pilot').glob('*.jsonl'))]
    points=list(point_requests(panel_rows()))
    for _,_,_,page,_ in points:
        client.check(page)
    plan=forecast(pilot,points)
    write_row(args.root/'forecast.json',plan)
    print(dumps(plan),flush=True)
    if not plan['ready'] or plan['input']>40_000_000 or plan['output']>6_000_000:
        return 1
    high=[(args.root/'high',r,seed,'high') for r in chosen for seed in SEEDS]
    low=[(args.root/'low',r,SEEDS[0],'low') for room in ('boss','elite')
         for r in list({v['character']:v for v in reversed(chosen) if v['room_type']==room}.values())]
    for item in pilot:
        if item[-1]['stop']!='接口失败':
            path=args.root/'high'/f'{item[0]["world_seed"]}-{item[0]["entry"]}.jsonl'
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix('.partial')
                tmp.write_text(''.join(dumps(x)+'\n' for x in item),encoding='utf-8')
                tmp.replace(path)
    with ProcessPoolExecutor(args.workers,mp_context=get_context('spawn')) as pool:
        for r in pool.map(battle,high+low):
            print(dumps(r),flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for i,r in enumerate(pool.map(point,[(args.root,*q) for q in points]),1):
            if i%50==0 or r.get('error'):
                print(dumps({'calls':i,'error':r.get('error')}),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
