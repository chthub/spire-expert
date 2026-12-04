"""按整局分块并行计长；原样27B tokenizer，每块原子缓存，精确合并分位数。"""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from strategic_token_report import measure, summarize, tokenizer


def chunk(args):
    number,jobs,execution,stage=args
    output=stage/f'token-part-{number:02}.json'
    if output.exists():
        result=json.loads(output.read_text())
        assert result['job_keys']==[job['key'] for job in jobs]
        return output
    root=stage/f'token-source-{number:02}';root.mkdir(exist_ok=True)
    for job in jobs:
        target=root/job['key']
        if not target.exists():target.symlink_to(execution/job['key'],target_is_directory=True)
    result=measure(root,tokenizer(),pattern='*/viewer.json',raw_roles=True)
    result['job_keys']=[job['key'] for job in jobs]
    temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(result,ensure_ascii=False)+'\n');temporary.replace(output)
    print(json.dumps({'token_chunk':number,'games':result['games'],'rooms':result['rooms']},ensure_ascii=False),flush=True)
    return output


def merge(parts):
    records=[];first=[];repeated=[];roles=defaultdict(list);games=0;keys=[]
    for result in parts:
        games+=result['games'];keys.extend(result['job_keys'])
        records.extend(result['details']);first.extend(result['first_map_rounds']);repeated.extend(result['repeated_act_maps'])
        for role,values in result['raw_role_tokens'].items():roles[role].extend(values)
    assert len(keys)==len(set(keys))==games
    groups=defaultdict(list);templates=defaultdict(list)
    for row in records:
        count=row['tokens'];groups[row['type']].append(count);groups['全部房间'].append(count)
        groups['首次选路所在房间' if row['first_map'] else '非首次选路所在房间'].append(count)
        # 和measure保持完全相同的非选路分组，块内保存精确原分组样本。
        templates[row['type']].append(row['template_tokens'])
    nonroute=[]
    for result in parts:nonroute.extend(result['nonroute_tokens'])
    if nonroute:groups['非选路房间']=nonroute
    return {'games':games,'rooms':len(records),'by_type':{key:summarize(values) for key,values in groups.items()},'by_role':{key:summarize(values) for key,values in roles.items()},'with_template_by_type':{key:summarize(values) for key,values in templates.items()},'details':records,'over4000':[row for row in records if row['tokens']>4000],'first_map_rounds':first,'first_map_room_over3000':[row for row in records if row['first_map'] and row['tokens']>3000],'first_map_over3000':[row for row in first if row['tokens']>3000],'repeated_act_maps':repeated,'empty_dialogue_rooms':sum(row['empty_dialogue'] for row in records)}


def parallel_measure(execution:Path,jobs,stage:Path,workers=12):
    parts=[jobs[index::workers] for index in range(workers) if jobs[index::workers]]
    with ProcessPoolExecutor(max_workers=min(workers,len(parts))) as pool:
        paths=list(pool.map(chunk,[(index,rows,execution,stage) for index,rows in enumerate(parts)]))
    return merge([json.loads(path.read_text()) for path in paths])
