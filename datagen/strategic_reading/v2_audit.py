"""重新读取v2四文件与冻结原文，验证逐字一致、状态题绑定及答案格式。"""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from datagen.strategic_reading.v2_source import sha, verify_segments


def audit(root):
    info=json.loads((root/'summary.json').read_text())
    records={r['source']:r for r in info['sources']}
    viewers={};raws={};counts=Counter();ids=set();prompts=set()
    seeds={s:set() for s in ('train','exam')};maps={s:set() for s in seeds}
    tracking=Counter()
    def no_boolean(v):
        if isinstance(v,bool):return False
        if isinstance(v,dict):return all(no_boolean(x) for x in v.values())
        if isinstance(v,list):return all(no_boolean(x) for x in v)
        return True
    for file in sorted(root.glob('*.jsonl')):
        for line in file.open():
            row=json.loads(line);split=row['split'];counts[file.name]+=1
            assert row['id'] not in ids and row['messages'][0]['content'] not in prompts
            ids.add(row['id']);prompts.add(row['messages'][0]['content'])
            seeds[split].add(row['seed']);maps[split].add(row['map_id'])
            text=row['messages'][1]['content']
            assert text not in {'true','false'}
            try:parsed=json.loads(text)
            except ValueError:parsed=text
            assert no_boolean(parsed)
            if row['origin']!='source':continue
            source=row['source']
            if source not in viewers:
                content=Path(source).read_bytes();assert hashlib.sha256(content).hexdigest()==records[source]['sha256']
                viewers[source]=json.loads(content)
            room=viewers[source]['rooms'][row['room_index']]
            body=row['messages'][0]['content'];segments=row['source_segments']
            assert [s['turn'] for s in segments]==list(range(row['turn_index']+1))
            assert verify_segments(body,segments,room)
            assert sha(body[:row['source_prefix_length']])==row['source_prefix_sha256']
            counts['verbatim_total']+=1;counts['verbatim_equal']+=1
            if row['act']==3 and room['room_type'] in {'宝','宝箱','战','精','首领'}:
                counts['act3_original_contexts']+=1
            if row['subtype'].startswith('状态跟踪_'):
                tracking[split]+=1
                turn=room['turns'][row['turn_index']]
                assert turn['role']=='tool'
                assert row['step']==max(turn['native_steps'])+1
                assert any(s['role']=='assistant' for s in segments)
                if source not in raws:
                    with gzip.open(records[source]['raw_source'],'rt') as stream:
                        raws[source]={r['step']:r for r in map(json.loads,stream)}
                raw=raws[source][row['step']]
                if row['subtype']=='状态跟踪_金币':assert int(text)==raw['state']['run']['gold']
    assert tracking['train']==2000 and tracking['exam']==200
    assert not seeds['train']&seeds['exam'] and not maps['train']&maps['exam']
    return {'counts':dict(counts),'tracking':dict(tracking),'unique':len(ids),'seed_overlap':0,'map_overlap':0}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('release',type=Path);args=p.parse_args()
    result=audit(args.release)
    (args.release/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
