"""原文题面v2：冻结生产对话、严格源片段核对、固定10%状态跟踪。"""

from release_config import path as release_path
import argparse
import gzip
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from datagen.strategic_reading import map_extra, maps
from datagen.strategic_reading.build import Pool, allocate_splits, digest, graph_digest
from datagen.strategic_reading.pages import page_questions
from datagen.strategic_reading.v2_source import (
    answer,
    contexts,
    sha,
    tracking,
    verify_segments,
)
from sim.compact_view import parse_compact_text
from sim.native_strategic import NativeStrategicAdapter


def read(path):
    return json.loads(path.read_text())


def add(pool, split, meta, body, kind, question, primary, secondary, difficulty=1):
    pool.add(split,meta,(body,kind,question,primary,secondary,difficulty))


def source_meta(record, ctx, path, mid):
    return {**{k:record[k] for k in ('seed','character')},'act':ctx['room']['act'],
            'origin':'source','source':str(path),'room_index':ctx['room_index'],'turn_index':ctx['turn_index'],
            'step':ctx['row']['step'],'map_id':mid,'source_segments':ctx['segments'],
            'source_prefix_sha256':sha(ctx['body']),'source_prefix_length':len(ctx['body'])}


def extra_questions(adapter,ctx,prepared=None):
    from sim.native_strategic_game import NativeStrategicGame
    if prepared is None:
        game=NativeStrategicGame(None,adapter,lambda _:ctx['row'])
        surface=game.surface()
    else:
        game,surface=prepared
    if game.page is None:
        return
    snapshot=game.page.snapshot
    inv=ctx['state']
    summary=inv['概要'].split('|')
    yield '概要_版本','概要最前面的版本号是什么？',snapshot['游戏版本'],summary[0]
    yield '概要_地图名称','概要中的本幕地图名称是什么？',snapshot['地图']['地图名称'],summary[4]
    from datagen.strategic_reading.v2_fields import questions
    yield from questions(adapter,ctx,surface,snapshot)
    for relic in snapshot['遗物']:
        item=next((s for s in summary[-2].split(', ') if s.split('_')[0].split('（')[0]==relic['名称']),None)
        if item is not None:
            for key,marker in [('蜡制','蜡制'),('已熔化','已熔化')]:
                yield '遗物_'+key,f'遗物「{relic["名称"]}」是否标有{marker}？',bool(relic.get(key)),marker in item
    d=surface.snapshot['当前决策']; shown=inv['当前决策']
    for key,value in d.items():
        if key in {'标题','选项','货架','奖励','当前选择','可选牌面','可升级牌面','移除一张牌'}:
            continue
        if isinstance(value,(str,int,float)) and key in shown:
            yield '决策_其他字段',f'当前决策中的「{key}」具体写了什么？',value,shown[key]


def generate(args):
    args.output.mkdir(parents=True,exist_ok=False)
    inputs=args.output/'inputs';inputs.mkdir()
    previous=read(args.previous/'summary.json')
    excluded=set(map(str,read(args.source/'exclusions.json')['excluded_seeds']))|set(map(str,range(20)))
    locked={r['seed']:r['split'] for r in previous['sources']}
    groups={}
    files=sorted(args.source.glob('runs/*/*/*/dialogue.json'))
    for file in files:
        groups.setdefault(file.parts[-4],set()).add(file.parent.name)
    assignments=allocate_splits(groups,4,locked)
    owners={s:set().union(*(set(previous[n]['splits'][s]['map_ids']) for n in ('page','map'))) for s in ('train','exam')}
    normal,states,mpool=Pool(),Pool(),Pool()
    normal.cap=states.cap=mpool.cap=1600
    adapter=NativeStrategicAdapter(release_path('V2_LOCAL_ENG', 'local/eng'))
    records=[];errors=Counter();map_seen=set();alignment=Counter()
    for number,file in enumerate(files):
        seed=file.parent.name
        if seed in excluded:
            continue
        data=file.read_bytes();viewer=json.loads(data);key=viewer['meta']['key']
        record={'key':key,'seed':seed,'character':file.parts[-4],'split':assignments[seed]}
        diag=args.source/'diagnostics'/key/'decisions.jsonl.gz'
        if not diag.exists():
            from datagen.strategic_reading.sources import diagnostic_folder
            diag=diagnostic_folder(args.source,key)/'decisions.jsonl.gz'
        with gzip.open(diag,'rt') as stream:
            raw={r['step']:r for r in map(json.loads,stream)}
        dest=inputs/(key+'.dialogue.json');dest.write_bytes(data)
        raw_dest=inputs/(key+'.decisions.jsonl.gz')
        shutil.copyfile(diag,raw_dest)
        record.update(source=str(dest),raw_source=str(raw_dest),sha256=hashlib.sha256(data).hexdigest(),raw_sha256=hashlib.sha256(raw_dest.read_bytes()).hexdigest())
        records.append(record)
        graph_cache={}
        for ctx in contexts(viewer,raw):
            row=ctx['row'];split=record['split'];opposite='exam' if split=='train' else 'train'
            signature=digest(row['map'])
            if signature not in graph_cache:
                g=adapter.graph(row,set());graph_cache[signature]=(g,graph_digest(g))
            graph,mid=graph_cache[signature]
            if mid in owners[opposite]:
                errors['跨侧地图上下文剔除']+=1
                continue
            owners[split].add(mid)
            meta=source_meta(record,ctx,dest,mid)
            role=ctx['turn']['role']
            if role=='tool':
                try:
                    for kind,q,a,b in tracking(adapter,ctx):
                        add(states,split,meta,ctx['body'],kind,q,a,b,2)
                except (ValueError,KeyError,TypeError,IndexError) as exc:
                    errors['状态跟踪:'+type(exc).__name__]+=1
                import yaml

                from datagen.strategic_reading.flow import read as flow_read
                payload=yaml.safe_load(ctx['turn']['text'])
                if isinstance(payload,dict):
                    independent=flow_read(ctx['turn']['text'])
                    assert isinstance(independent,dict)
                    for field in ('停点','已执行','下一项','变化','错误'):
                        if field in payload:
                            add(normal,split,meta,ctx['body'],'工具返回_'+field,f'最近一条工具返回的「{field}」是什么？',payload[field],independent[field])
                continue
            alignment['user_rows']+=1
            try:
                from sim.native_strategic_game import NativeStrategicGame
                game=NativeStrategicGame(None,adapter,lambda _,row=row:row)
                prepared=(game,game.surface())
                for _,kind,q,a,b,diff in page_questions(adapter,row,observed=ctx['state'],source_text=ctx['body'],prepared=prepared):
                    add(normal,split,meta,ctx['body'],kind,q,a,b,diff)
                for kind,q,a,b in extra_questions(adapter,ctx,prepared=prepared):
                    add(normal,split,meta,ctx['body'],kind,q,a,b)
            except (ValueError,KeyError,TypeError,IndexError) as exc:
                errors['页面字段:'+type(exc).__name__]+=1
            actual=ctx['state'].get('本幕完整地图')
            if not actual or mid in map_seen:
                continue
            from sim.strategic_map import full_map_snapshot
            if full_map_snapshot(graph)!=actual:
                errors['地图定义与快照不一致']+=1
                continue
            map_seen.add(mid)
            for q in (*maps.questions(graph),*map_extra.questions(graph)):
                template,kind,prompt,a,b,diff=q
                parsed=next(iter(parse_compact_text(template).values()))
                # 原文候选的编号与生成器候选不可互换。此类题由独立生成图补齐。
                if '路线候选（本幕完整地图）' in parsed:
                    continue
                extras=[line for line in template.splitlines() if line.startswith(('当前位置:','羽翼之靴剩余次数:','具体路线:','计划路线:'))]
                body=ctx['body']+('\n本题假设（不改动上面对局原文）:\n'+'\n'.join(extras) if extras else '')
                add(mpool,split,meta,body,kind,prompt,a,b,diff)
        print(f'原文对局 {number+1}/{len(files)} 状态候选{sum(states.seen.values())}',flush=True)
    # 独立图保留相同正式渲染函数和两路答案计算，沿用v1地图种子归属。
    for i,record in enumerate(previous['synthetic_maps']):
        if record['seed'] in excluded:
            continue
        graph=maps.generated(int(record['seed']),record['character'].title(),record['act'])
        mid=graph_digest(graph);split=record['split']
        if mid in owners['exam' if split=='train' else 'train']:
            continue
        owners[split].add(mid)
        meta={**record,'origin':'generated','map_id':mid}
        for q in (*maps.questions(graph),*map_extra.questions(graph)):
            mpool.add(split,meta,q)
        print(f'独立图 {i+1}/{len(previous["synthetic_maps"])}',flush=True)
    tok=Tokenizer.from_file(str(args.tokenizer))
    stats={};examples=[];global_ids=set();global_prompts=set();exact=Counter()
    view_cache={}
    for name in ('page','map'):
        stats[name]={}
        for split,size in [('train',args.train),('exam',args.exam)]:
            if name=='page':
                n=size//10
                selected=normal.pick(split,size-n,{})+states.pick(split,n,{})
            else:
                selected=mpool.pick(split,size,{},balance=True)
            random.Random(20261126).shuffle(selected)
            lengths=[]
            for row in selected:
                if isinstance(row['messages'][1]['content'],str):
                    # Pool中的答案尚未转换；逐条恢复结构值，再统一编码。
                    old=row['messages'][1]['content']
                    try:value=json.loads(old)
                    except ValueError:value=old
                    row['messages'][1]['content']=answer(value)
                if row.get('origin')=='source':
                    if row['source'] not in view_cache:
                        view_cache[row['source']]=read(Path(row['source']))
                    source_view=view_cache[row['source']]
                    room=source_view['rooms'][row['room_index']]
                    body=row['messages'][0]['content']
                    ok=verify_segments(body,row['source_segments'],room)
                    prefix=body[:row['source_prefix_length']]
                    ok=ok and sha(prefix)==row['source_prefix_sha256']
                    assert ok
                    exact['equal']+=1;exact['source_questions']+=1
                    exact['segments']+=len(row['source_segments'])
                assert row['id'] not in global_ids and row['messages'][0]['content'] not in global_prompts
                global_ids.add(row['id']);global_prompts.add(row['messages'][0]['content'])
            for start in range(0,len(selected),128):
                lengths.extend(len(x.ids) for x in tok.encode_batch(['\n'.join(m['content'] for m in r['messages']) for r in selected[start:start+128]]))
            with (args.output/f'{name}_{split}.jsonl').open('x') as out:
                for row in selected:out.write(json.dumps(row,ensure_ascii=False)+'\n')
            stats[name][split]={'count':len(selected),'types':dict(Counter(r['subtype'] for r in selected)),
                'characters':dict(Counter(r['character'] for r in selected)),'acts':dict(Counter(r['act'] for r in selected)),
                'state_tracking':sum(r['subtype'].startswith('状态跟踪_') for r in selected),
                'source_questions':sum(r.get('origin')=='source' for r in selected),
                'seeds':sorted({r['seed'] for r in selected}),
                'map_ids':sorted({r['map_id'] for r in selected}),
                'tokens_min_p25_p50_p75_p95_max':np.quantile(lengths,[0,.25,.5,.75,.95,1]).tolist()}
            examples.extend(random.Random(48).sample(selected,25))
    seeds={s:set().union(*(set(stats[n][s]['seeds']) for n in stats)) for s in ('train','exam')}
    mids={s:set().union(*(set(stats[n][s]['map_ids']) for n in stats)) for s in ('train','exam')}
    assert not seeds['train']&seeds['exam'] and not mids['train']&mids['exam']
    assert not (seeds['train']|seeds['exam'])&excluded
    result={'version':'release-v2','sources':records,'datasets':stats,'verbatim':dict(exact),'seed_overlap':0,'map_overlap':0,
            'candidate_errors':dict(errors),'verification':{n:{'checked':dict(p.seen),'mismatches':dict(p.failures)} for n,p in [('page',normal),('tracking',states),('map',mpool)]}}
    (args.output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    (args.output/'samples100.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2))
    write_report(result,args.output,args.report)
    hashes={f.name:hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in args.output.glob('*.jsonl')}
    (args.output/'READY').write_text(json.dumps(hashes,indent=2))
    print('release-v2完成',flush=True)


def write_report(result,output,report):
    checked=sum(sum(p['checked'].values()) for p in result['verification'].values())
    failed=sum(sum(p['mismatches'].values()) for p in result['verification'].values())
    v=result['verbatim'];lines=['# 局外阅读题 release-v2','',
        '对局题面直接取冻结的生产user／assistant／tool原文，保留同房间从首轮到当前的完整顺序；独立生成图使用现有正式渲染函数。v2不包含另造克隆回执的预测题。','',
        '| 题库 | 训练 | 考试 |','|---|---:|---:|']
    for name in result['datasets']:
        d=result['datasets'][name];lines.append(f'| {name} | {d["train"]["count"]} | {d["exam"]["count"]} |')
    lines += ['',f'题面源片段逐字一致：{v["equal"]}/{v["source_questions"]}（100%，分母为来自对局的最终题目）；共核对{v["segments"]}段原文。独立生成图不计入此分母。',
              f'两路复核不一致：{failed}/{checked}；不一致候选剔除。种子与地图联合重叠数均为0。','',
              '## 三项修正','',
              '1. v1曾用无会话路线状态的入口重渲染；v2题面完全绕过该入口。每条题记录冻结对话路径、房间、轮次、各源片段偏移及SHA256，写出时逐字核对。结构化快照只用于答案。',
              '2. 标量是非答案统一为“是／否”；复合JSON中布尔值也编码为“是／否”字符串。数值为裸数值，文本为原文，列表为带方括号与引号的JSON，映射为JSON对象。',
              '3. 状态跟踪只在同房间已有工具操作后出题，答案取最后已执行native step之后的快照；独立累计实际回执，与最初页面比较。覆盖金币、金币变化、药栏内容/占用/空位及牌面增加/减少/总数。','']
    for split in ('train','exam'):
        d=result['datasets']['page'][split]
        lines.append(f'状态跟踪 {split}：{d["state_tracking"]}/{d["count"]}（10%）。')
    lines+=['','## 各题型条数','','| 题库 | 题型 | 训练 | 考试 |','|---|---|---:|---:|']
    for name,d in result['datasets'].items():
        for kind in sorted(d['train']['types'].keys()|d['exam']['types'].keys()):
            lines.append(f'| {name} | {kind} | {d["train"]["types"].get(kind,0)} | {d["exam"]["types"].get(kind,0)} |')
    lines+=['','## 数据与复跑','',f'正式目录：`{output}`。四个JSONL、summary.json、samples100.json、inputs/与READY一并保留。',
            '`python -m datagen.strategic_reading.v2 --source SOURCE --previous V1_RELEASE --output NEW_RELEASE --report REPORT`。全量对局落盘后使用新输出目录；沿用v1种子与地图归属。','',
            '本轮不运行模型作答考试。原文缺少该字段、对话与原生快照不一致的候选不发布；candidate_errors保存跳过原因，未将缺失数据填为0。']
    text='\n'.join(lines)+'\n';(output/'report.md').write_text(text);report.write_text(text)
    (output/'README.md').write_text('# release-v2\n\n本目录包含真实对局原文阅读题与独立生成文字地图题，不含重新渲染的对局页面或另造克隆回执。\n\n规模、答案格式、10%状态跟踪、逐字一致率、复核不一致率及题型条数见[report.md](report.md)。只读取本目录四个JSONL，inputs为冻结复验原文，不传入模型；全部离线元数据不传入模型。\n')


def main():
    import os
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--report',type=Path,default=Path('datagen/strategic_reading/release-v2-report.md'))
    p.add_argument('--train',type=int,default=20000);p.add_argument('--exam',type=int,default=2000)
    p.add_argument('--tokenizer',type=Path,default=release_path('V2_LOCAL_TOKENIZER_JSON', 'local/tokenizer.json'))
    generate(p.parse_args())


if __name__=='__main__':
    main()
