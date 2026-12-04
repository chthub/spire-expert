"""全量可用房间、统一SHA256留出、角色×进阶×幕分层均衡。"""

from release_config import path as release_path
import argparse
import gzip
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from datagen.strategic_reading import map_extra, maps
from datagen.strategic_reading.build import Pool, digest, graph_digest
from datagen.strategic_reading.pages import page_questions
from datagen.strategic_reading.v2 import extra_questions
from datagen.strategic_reading.v2_source import (
    answer,
    contexts,
    sha,
    tracking,
    verify_segments,
)
from sim.compact_view import parse_compact_text

ROLES=('DEFECT','IRONCLAD','NECROBINDER','REGENT','SILENT')
CELLS=[(r,a,act) for r in ROLES for a in range(11) for act in (1,2,3)]
_adapter=None


def holdout(value):
    return int(hashlib.sha256(value.encode('utf-8')).hexdigest(),16)%20==0


def adapter():
    global _adapter
    if _adapter is None:
        from sim.native_strategic import NativeStrategicAdapter
        _adapter=NativeStrategicAdapter(release_path('V3_LOCAL_ENG', 'local/eng'))
    return _adapter


def load(path):
    return json.loads(Path(path).read_text())


def game_worker(task):
    source,output,key,relative,indices,make_maps,rooms_per_act=task
    source=Path(source);output=Path(output)
    dest=output/'inputs'/(key+'.dialogue.json')
    content=(dest if dest.exists() else source/relative).read_bytes();viewer=json.loads(content)
    seed=key.split('-')[-1];role=key.split('-')[1];asc=int(key.split('-')[2][1:])
    split='exam' if holdout(seed) else 'train'
    available=[i for i in indices if viewer['rooms'][i].get('training_usable') is True]
    assert len(available)==len(indices), '训练索引与房间标记不一致'
    chosen=set()
    for act in (1,2,3):
        eligible=[i for i in available if viewer['rooms'][i]['act']==act and any(t['role']=='user' for t in viewer['rooms'][i]['turns'])]
        eligible.sort(key=lambda i:digest((seed,i)))
        chosen.update(eligible[:rooms_per_act])
        if make_maps:
            mapped=[i for i in eligible if any(t['role']=='user' and '本幕完整地图:' in t['text'] for t in viewer['rooms'][i]['turns'])]
            if mapped:chosen.add(mapped[0])
    wanted=set()
    for i in chosen:
        for turn in viewer['rooms'][i]['turns']:
            steps=turn.get('native_steps',[])
            if steps:wanted.update((steps[0],max(steps)+1))
    raw={};raw_file=source/'diagnostics'/key/'decisions.jsonl.gz'
    if not raw_file.exists():
        from datagen.strategic_reading.sources import diagnostic_folder
        raw_file=diagnostic_folder(source,key)/'decisions.jsonl.gz'
    raw_dest=output/'inputs'/(key+'.snapshots.jsonl.gz')
    with gzip.open(raw_dest if raw_dest.exists() else raw_file,'rt') as stream:
        for line in stream:
            row=json.loads(line)
            if row['step'] in wanted:raw[row['step']]=row
    dest=output/'inputs'/(key+'.dialogue.json');dest.write_bytes(content)
    raw_dest=output/'inputs'/(key+'.snapshots.jsonl.gz')
    with gzip.open(raw_dest,'wt') as f:
        for row in raw.values():f.write(json.dumps(row,ensure_ascii=False)+'\n')
    record={'key':key,'seed':seed,'character':role,'ascension':asc,'split':split,'source':str(dest),'raw_source':str(raw_dest),
            'sha256':hashlib.sha256(content).hexdigest(),'available_rooms':len(indices),'selected_rooms':sorted(chosen)}
    pools={name:Pool() for name in ('page','tracking','map')};errors=Counter();seen=set();graph_cache={};map_seen=set();a=adapter()
    for ctx in contexts(viewer,raw,room_indices=chosen,require_training_usable=True):
        row=ctx['row'];signature=digest(row['map'])
        if signature not in graph_cache:
            graph=a.graph(row,set());graph_cache[signature]=(graph,graph_digest(graph))
        graph,mid=graph_cache[signature];act=ctx['room']['act']
        meta={'seed':seed,'character':role,'ascension':asc,'act':act,'origin':'source','source':str(dest),'room_index':ctx['room_index'],
              'turn_index':ctx['turn_index'],'step':row['step'],'map_id':mid,'source_segments':ctx['segments'],
              'source_prefix_sha256':sha(ctx['body']),'source_prefix_length':len(ctx['body'])}
        def offer(name,kind,q,x,y,difficulty=1,body=ctx['body'],meta=meta,act=act):
            # 每局每幕每类留一个确定性实例；父进程在全量候选中分层蓄水取样。
            tag=(name,act,kind)
            if tag in seen:return
            pools[name].add(split,meta,(body,kind,q,x,y,difficulty))
            if x==y:seen.add(tag)
        if ctx['turn']['role']=='tool':
            try:
                for kind,q,x,y in tracking(a,ctx):offer('tracking',kind,q,x,y,2)
                import yaml

                from datagen.strategic_reading.flow import read
                payload=yaml.safe_load(ctx['turn']['text']);other=read(ctx['turn']['text'])
                if isinstance(payload,dict) and isinstance(other,dict):
                    for field in ('停点','已执行','下一项','变化','错误'):
                        if field in payload:offer('page','工具返回_'+field,f'最近一条工具返回的「{field}」是什么？',payload[field],other[field])
            except (ValueError,KeyError,TypeError,IndexError) as e:errors['回执:'+type(e).__name__+':'+str(e)]+=1
            continue
        try:
            from sim.native_strategic_game import NativeStrategicGame
            game=NativeStrategicGame(None,a,lambda _,row=row:row);prepared=(game,game.surface())
            for _,kind,q,x,y,d in page_questions(a,row,observed=ctx['state'],source_text=ctx['body'],prepared=prepared):offer('page',kind,q,x,y,d)
            for kind,q,x,y in extra_questions(a,ctx,prepared=prepared):offer('page',kind,q,x,y)
        except (ValueError,KeyError,TypeError,IndexError) as e:errors['页面:'+type(e).__name__+':'+str(e)]+=1
        if not make_maps or mid in map_seen:continue
        actual=ctx['state'].get('本幕完整地图')
        from sim.strategic_map import full_map_snapshot
        if not actual or full_map_snapshot(graph)!=actual:continue
        map_seen.add(mid)
        for template,kind,q,x,y,d in (*maps.questions(graph),*map_extra.questions(graph)):
            parsed=next(iter(parse_compact_text(template).values()))
            if '路线候选（本幕完整地图）' in parsed:continue
            extras=[line for line in template.splitlines() if line.startswith(('当前位置:','羽翼之靴剩余次数:','具体路线:','计划路线:'))]
            body=ctx['body']+('\n本题假设（不改动上面对局原文）:\n'+'\n'.join(extras) if extras else '')
            offer('map',kind,q,x,y,d,body=body)
    return record,pools,errors


def synthetic_worker(task):
    cell,split=task;role,asc,act=cell
    for offset in range(2000):
        seed=2000000+CELLS.index(cell)*2000+offset
        graph=maps.generated(seed,role.title(),act,ascension=asc);mid=graph_digest(graph)
        if holdout(mid)!=(split=='exam'):continue
        pool=Pool();meta={'seed':'generated:'+str(seed),'character':role,'ascension':asc,'act':act,'origin':'generated','map_id':mid,'generator_seed':seed}
        for q in (*maps.questions(graph),*map_extra.questions(graph)):pool.add(split,meta,q)
        return pool
    raise RuntimeError('找不到指定留出类别的独立图')


class Reservoir:
    def __init__(self):
        self.rows=defaultdict(list);self.n=Counter();self.checked=Counter();self.failed=Counter();self.rng=random.Random(20261201)
    def merge(self,pool,owners):
        self.checked.update(pool.seen);self.failed.update(pool.failures)
        for (split,kind),rows in pool.rows.items():
            for row in rows:
                mid=row['map_id']
                if mid in owners and owners[mid]!=split:continue
                owners[mid]=split
                cell=(row['character'],row['ascension'],row['act']);key=(split,cell,kind)
                cap=16 if kind.startswith('状态跟踪_') else 8
                self.n[key]+=1;bucket=self.rows[key]
                if len(bucket)<cap:bucket.append(row)
                else:
                    i=self.rng.randrange(self.n[key])
                    if i<cap:bucket[i]=row
    def available(self,split,cell):
        return sum(len(rows) for (s,c,_),rows in self.rows.items() if s==split and c==cell)
    def pick(self,split,cell,count):
        buckets={kind:list(rows) for (s,c,kind),rows in self.rows.items() if s==split and c==cell}
        result=[]
        for rows in buckets.values():self.rng.shuffle(rows)
        kinds=sorted(buckets)
        random.Random(digest((split,cell))).shuffle(kinds)
        while len(result)<count:
            changed=False
            for kind in kinds:
                if buckets[kind] and len(result)<count:
                    result.append(buckets[kind].pop());changed=True
            if not changed:raise RuntimeError(f'分层候选不足 {split} {cell}: {len(result)}/{count}')
        return result


def quotas(total):
    result={c:total//len(CELLS) for c in CELLS};remaining=set(CELLS)
    margins=[Counter(),Counter(),Counter()]
    for _ in range(total%len(CELLS)):
        c=min(remaining,key=lambda c:(margins[0][c[0]],margins[1][c[1]],margins[2][c[2]],digest(c)))
        result[c]+=1;remaining.remove(c)
        for i,m in enumerate(margins):m[c[i]]+=1
    return result


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=20);p.add_argument('--rooms-per-act',type=int,default=2)
    p.add_argument('--resume',action='store_true',help='仅恢复尚无READY的本次生成；复用冻结输入及候选检查点')
    p.add_argument('--tokenizer',type=Path,default=release_path('V3_LOCAL_TOKENIZER_JSON', 'local/tokenizer.json'))
    p.add_argument('--report',type=Path,default=Path('datagen/strategic_reading/release-v3-report.md'));args=p.parse_args()
    if not 1<=args.workers<=28:raise ValueError('workers应为1–28，保留父进程与uv后总进程不超过32')
    if (args.output/'READY').exists():raise ValueError('已发布版本不可原地重建')
    args.output.mkdir(parents=True,exist_ok=args.resume);(args.output/'inputs').mkdir(exist_ok=args.resume)
    checkpoint=args.output/'candidates.pkl'
    if args.resume and checkpoint.exists():
        import pickle
        with checkpoint.open('rb') as f:records,reservoirs,errors,all_seeds,held,index_rows=pickle.load(f)
        publish(args,records,reservoirs,errors,all_seeds,held,index_rows)
        return
    index=defaultdict(list);paths={};index_rows=0
    with (args.source/'training-rooms.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line)
            if r.get('training_usable') is True:index[r['key']].append(r['room_index']);paths[r['key']]=r['dialogue'];index_rows+=1
    # 清单覆盖全部8250局，包括没有可训练房间的两局。
    all_seeds=sorted({f.parent.name for f in args.source.glob('runs/*/*/*/dialogue.json')})
    held=[s for s in all_seeds if holdout(s)]
    (args.output/'holdout_games.txt').write_text(''.join(s+'\n' for s in held))
    map_games=set()
    for role in ROLES:
        for asc in range(11):
            for split in ('train','exam'):
                keys=[k for k in index if k.split('-')[1]==role and int(k.split('-')[2][1:])==asc and holdout(k.split('-')[-1])==(split=='exam')]
                map_games.update(sorted(keys,key=digest)[:1])
    tasks=[(str(args.source),str(args.output),key,paths[key],index[key],key in map_games,args.rooms_per_act) for key in sorted(index,key=digest)]
    reservoirs={n:Reservoir() for n in ('page','tracking','map')};owners={};records=[];errors=Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i,(record,pools,err) in enumerate(executor.map(game_worker,tasks,chunksize=1)):
            records.append(record);errors.update(err)
            for name,pool in pools.items():reservoirs[name].merge(pool,owners)
            if i%25==0:print(f'全量对局 {i+1}/{len(tasks)}',flush=True)
        for i,pool in enumerate(executor.map(synthetic_worker,[(c,s) for c in CELLS for s in ('train','exam')],chunksize=1)):
            reservoirs['map'].merge(pool,owners)
            if i%20==0:print(f'独立图 {i+1}/330',flush=True)
    import pickle
    with checkpoint.open('wb') as f:pickle.dump((records,reservoirs,errors,all_seeds,held,index_rows),f)
    publish(args,records,reservoirs,errors,all_seeds,held,index_rows)


def publish(args,records,reservoirs,errors,all_seeds,held,index_rows):
    import numpy as np
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(args.tokenizer));stats={};examples=[];seen_ids=set();seen_inputs=set();exact=Counter();views={}
    selected_games={s:set() for s in ('train','exam')};selected_maps={s:set() for s in selected_games}
    for name in ('page','map'):
        stats[name]={}
        for split,total in [('train',20000),('exam',2000)]:
            selected=[];q=quotas(total);tracking_quota=quotas(total//10)
            if name=='page':
                tracking_quota={c:min(n,reservoirs['tracking'].available(split,c)) for c,n in tracking_quota.items()}
                remaining=total//10-sum(tracking_quota.values())
                while remaining:
                    changed=False
                    for c in CELLS:
                        if remaining and tracking_quota[c]<min(q[c],reservoirs['tracking'].available(split,c)):
                            tracking_quota[c]+=1;remaining-=1;changed=True
                    if not changed:raise RuntimeError('状态跟踪总候选不足')
            for cell in CELLS:
                if name=='page':selected+=reservoirs['page'].pick(split,cell,q[cell]-tracking_quota[cell])+reservoirs['tracking'].pick(split,cell,tracking_quota[cell])
                else:selected+=reservoirs['map'].pick(split,cell,q[cell])
            random.Random(48).shuffle(selected)
            for row in selected:
                old=row['messages'][1]['content']
                try:v=json.loads(old)
                except ValueError:v=old
                row['messages'][1]['content']=answer(v)
                assert row['id'] not in seen_ids and row['messages'][0]['content'] not in seen_inputs
                seen_ids.add(row['id']);seen_inputs.add(row['messages'][0]['content']);selected_maps[split].add(row['map_id'])
                if row['origin']=='source':
                    assert holdout(row['seed'])==(split=='exam');selected_games[split].add(row['seed'])
                    if row['source'] not in views:views[row['source']]=load(row['source'])
                    room=views[row['source']]['rooms'][row['room_index']]
                    assert room['training_usable'] is True
                    assert verify_segments(row['messages'][0]['content'],row['source_segments'],room)
                    assert sha(row['messages'][0]['content'][:row['source_prefix_length']])==row['source_prefix_sha256']
                    exact['source_questions']+=1;exact['equal']+=1;exact['segments']+=len(row['source_segments'])
                else:assert holdout(row['map_id'])==(split=='exam')
            lengths=[]
            for start in range(0,len(selected),128):lengths.extend(len(t.ids) for t in tok.encode_batch(['\n'.join(m['content'] for m in r['messages']) for r in selected[start:start+128]]))
            with (args.output/f'{name}_{split}.jsonl').open('w') as f:
                for row in selected:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            stats[name][split]={'count':len(selected),'types':dict(Counter(r['subtype'] for r in selected)),'characters':dict(Counter(r['character'] for r in selected)),
                'ascensions':dict(Counter(r['ascension'] for r in selected)),'acts':dict(Counter(r['act'] for r in selected)),
                'cells':dict(Counter(f'{r["character"]}/A{r["ascension"]:02d}/act{r["act"]}' for r in selected)),
                'state_tracking':sum(r['subtype'].startswith('状态跟踪_') for r in selected),'source_questions':sum(r['origin']=='source' for r in selected),
                'tokens_min_p25_p50_p75_p95_max':np.quantile(lengths,[0,.25,.5,.75,.95,1]).tolist(),'tokens_over4096':sum(x>4096 for x in lengths)}
            examples+=random.Random(48).sample(selected,25)
            print(f'落盘 {name}/{split} {len(selected)}',flush=True)
    assert not selected_games['train']&selected_games['exam'] and not selected_maps['train']&selected_maps['exam']
    result={'version':'release-v3','sources':records,'datasets':stats,'verbatim':dict(exact),'index_usable_rooms':index_rows,
            'all_games':len(all_seeds),'all_train_games':len(all_seeds)-len(held),'all_holdout_games':len(held),
            'usable_train_games':sum(r['split']=='train' for r in records),'usable_holdout_games':sum(r['split']=='exam' for r in records),
            'selected_games':{s:sorted(v) for s,v in selected_games.items()},'seed_overlap':0,'map_overlap':0,'candidate_errors':dict(errors),
            'verification':{n:{'checked':dict(r.checked),'mismatches':dict(r.failed)} for n,r in reservoirs.items()}}
    (args.output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));(args.output/'samples100.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2))
    report(result,args)
    (args.output/'READY').write_text(json.dumps({f.name:hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in args.output.glob('*.jsonl')},indent=2))
    print('release-v3完成',flush=True)


def report(result,args):
    checked=sum(sum(r['checked'].values()) for r in result['verification'].values());bad=sum(sum(r['mismatches'].values()) for r in result['verification'].values());v=result['verbatim']
    lines=['# 局外阅读题 release-v3','','包含全量训练索引内training_usable=true房间的对局原文，以及同一正式渲染函数生成的独立文字地图；不含不可用房间、重渲染对局页和另造克隆回执。','',
           f'全量{result["all_games"]}局；非留出{result["all_train_games"]}局、留出{result["all_holdout_games"]}局。可用房间{result["index_usable_rooms"]}个，来自非留出{result["usable_train_games"]}局、留出{result["usable_holdout_games"]}局。',
           f'最终题库选中非留出{len(result["selected_games"]["train"])}局、留出{len(result["selected_games"]["exam"])}局；两边重叠0。地图重叠0。','',
           f'读图对局原文来源训练{result["datasets"]["map"]["train"]["source_questions"]}/20000、考试{result["datasets"]["map"]["exam"]["source_questions"]}/2000；其余为独立生成图。token统计为题面与答案按换行拼接后的27B tokenizer长度，不含chat template。',
           '`int(SHA256(seed字符串的UTF-8编码).hexdigest(),16)%20==0`为留出对局；考试只取留出，训练只取非留出。自造地图将seed字符串替换为地图ID后用同一公式。holdout_games.txt列全部留出种子。',
           f'对局题面逐字一致{v["equal"]}/{v["source_questions"]}（100%）；核对{v["segments"]}段源文本。独立生成图不计此分母。',
           f'两路复核不一致{bad}/{checked}（{100*bad/checked:.4f}%），不一致候选剔除。','',
           '角色×进阶×幕共165格，按格均匀分配总配额，再按题型轮转。每局每幕从训练索引中按固定哈希选房间；全量可用对局均参与候选。读页状态跟踪仍占训练及考试各10%；是非答案仍为“是／否”，复合答案沿用JSON。','']
    for name,data in result['datasets'].items():
        for split,d in data.items():
            cells=list(d['cells'].values());lines+=[f'## {name}/{split}：{d["count"]}条',f'165格每格{min(cells)}–{max(cells)}条；状态跟踪{d["state_tracking"]}/{d["count"]}。',
                f'27B tokenizer：最小/P25/中位/P75/P95/最大{[round(x,2) for x in d["tokens_min_p25_p50_p75_p95_max"]]}；超过4096：{d["tokens_over4096"]}/{d["count"]}。',
                '角色条数：'+json.dumps(d['characters'],ensure_ascii=False),'进阶条数：'+json.dumps(d['ascensions'],ensure_ascii=False),'幕条数：'+json.dumps(d['acts'],ensure_ascii=False),'']
    lines+=['## 各题型条数','','| 题库 | 题型 | 训练 | 考试 |','|---|---|---:|---:|']
    for name,data in result['datasets'].items():
        for kind in sorted(data['train']['types'].keys()|data['exam']['types'].keys()):lines.append(f'| {name} | {kind} | {data["train"]["types"].get(kind,0)} | {data["exam"]["types"].get(kind,0)} |')
    lines+=['','## 一条命令复跑','','```bash',f'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false uv run --project local/sts2 --no-sync python -m datagen.strategic_reading.v3 --source {args.source} --output /绝对路径/全新目录 --workers {args.workers}','```','',
            '只读取四个JSONL；inputs/为冻结原文与抽取快照，不作为模型输入。逐题源片段偏移与SHA256可复验；元数据不传模型。已有版本不原地改。未运行模型答题考试。']
    text='\n'.join(lines)+'\n';(args.output/'report.md').write_text(text);args.report.write_text(text)
    (args.output/'README.md').write_text('# release-v3\n\n包含全量可用房间原文题与独立文字地图题，不含不可用房间或重渲染对局页。\n\n读页与读图各page/map_train.jsonl 20,000条、page/map_exam.jsonl 2,000条。规则、分层配额、逐字复核、题型和27B token统计见[report.md](report.md)。留出清单见holdout_games.txt，完成标志为READY。标量是非答案用“是／否”，数值独占末行，列表/对象用JSON。\n')


if __name__=='__main__':main()
