"""使用27B训练分词器统计真实房间对话，保留逐房明细与超限例。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import os
from collections import defaultdict
from functools import cache
from pathlib import Path

os.environ.setdefault('USE_TORCH','0')


def tokenizer():
    from tokenizers import AddedToken, Tokenizer
    from transformers.tokenization_utils_fast import PreTrainedTokenizerFast
    root=release_path('STRATEGIC_TOKEN_REPORT_LOCAL_QWEN3_8_27B', 'local/Qwen3.8-27B')
    config=json.loads((root/'tokenizer_config.json').read_text())
    config.pop('tokenizer_class',None)
    config['chat_template']=(root/'chat_template.jinja').read_text()
    config['added_tokens_decoder']={int(index):AddedToken(**{key:value for key,value in token.items() if key!='__type'}) for index,token in config.get('added_tokens_decoder',{}).items()}
    tok=PreTrainedTokenizerFast(tokenizer_file=str(root/'tokenizer.json'),**config)
    backend=Tokenizer.from_file(str(root/'tokenizer.json'))
    for text in ('停点：房间结束；获得打击。','<tool_call>{"name":"奖励","arguments":{"领取":[[2,3]]}}</tool_call>','0: 3–7=1','卡牌（0费·攻击·罕见）：造成8点伤害。'):
        assert tok.encode(text,add_special_tokens=False)==backend.encode(text,add_special_tokens=False).ids
    return tok


def quantile(values,p):
    values=sorted(values)
    position=(len(values)-1)*p
    low=int(position)
    return round(values[low]+(values[min(low+1,len(values)-1)]-values[low])*(position-low),2)


def summarize(values):
    return {'n':len(values),'min':min(values),'p25':quantile(values,.25),'median':quantile(values,.5),'p75':quantile(values,.75),'p90':quantile(values,.9),'max':max(values)}


@cache
def system_prompt():
    import ast
    path=Path(__file__).resolve().parents[2]/'native-strategy/eval/strategic_tool_harness.py'
    module=ast.parse(path.read_text())
    return next(ast.literal_eval(node.value) for node in module.body if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='SYSTEM_PROMPT' for target in node.targets))


def template_count(turns,tok):
    from sim.strategic_tools import TOOLS
    messages=[{'role':'system','content':system_prompt()}]
    call_id=''
    for index,turn in enumerate(turns):
        role=turn['role']
        if role=='assistant':
            call=json.loads(turn['text'])
            call_id=f'call_{index}'
            messages.append({'role':'assistant','content':'','tool_calls':[{'id':call_id,'type':'function','function':{'name':call['name'],'arguments':call['arguments']}}]})
        elif role=='tool':
            messages.append({'role':'tool','content':turn['text'],'tool_call_id':call_id})
        else:
            messages.append({'role':'user','content':turn['text']})
    ids=tok.apply_chat_template(messages,tools=TOOLS,tokenize=True,return_dict=False,enable_thinking=False,add_generation_prompt=False)
    if not isinstance(ids,list) or not all(isinstance(index,int) for index in ids):
        raise TypeError('完整模板必须返回一维token ID列表')
    return len(ids)


def measure(root,tok,pattern='source-*/viewer.json'):
    groups=defaultdict(list)
    records=[]
    first_rounds=[]
    maps=defaultdict(int)
    role_tokens=defaultdict(list)
    template_groups=defaultdict(list)
    paths=sorted(root.glob(pattern))
    for path in paths:
        viewer=json.loads(path.read_text())
        for index,room in enumerate(viewer['rooms']):
            turns=room['turns']
            text='\n'.join(turn['text'] for turn in turns)
            # 所有角色原文均纳入；另报告按房间拼接后的聊天模板开销。
            count=len(tok.encode(text,add_special_tokens=False))
            first_map=any('本幕完整地图:' in turn['text'] for turn in turns if turn['role']=='user')
            route_room=any(turn.get('page_type')=='MAP' for turn in turns if turn['role']=='user')
            for position,turn in enumerate(turns):
                role_tokens[turn['role']].append(len(tok.encode(turn['text'],add_special_tokens=False)))
                if turn['role']=='user' and '本幕完整地图:' in turn['text']:
                    maps[(viewer['meta']['key'],room['act'])]+=1
                    end=next((i for i in range(position+1,len(turns)) if turns[i]['role']=='user'),len(turns))
                    first_rounds.append({'key':viewer['meta']['key'],'room_index':index,'turn_index':position,'tokens':len(tok.encode('\n'.join(row['text'] for row in turns[position:end]),add_special_tokens=False))})
            template_tokens=template_count(turns,tok)
            template_groups[room['room_type']].append(template_tokens)
            record={'key':viewer['meta']['key'],'room_index':index,'room':room['room'],'type':room['room_type'],'first_map':first_map,'tokens':count,'template_tokens':template_tokens}
            records.append(record)
            groups[room['room_type']].append(count)
            groups['全部房间'].append(count)
            groups['首次选路所在房间' if first_map else '非首次选路所在房间'].append(count)
            if not route_room:
                groups['非选路房间'].append(count)
    return {'games':len(paths),'rooms':len(records),'by_type':{key:summarize(value) for key,value in groups.items()},'by_role':{key:summarize(value) for key,value in role_tokens.items()},'with_template_by_type':{key:summarize(value) for key,value in template_groups.items()},'details':records,'over4000':[row for row in records if row['tokens']>4000],'first_map_rounds':first_rounds,'first_map_room_over3000':[row for row in records if row['first_map'] and row['tokens']>3000],'first_map_over3000':[row for row in first_rounds if row['tokens']>3000],'repeated_act_maps':[{'key':key,'act':act,'count':count} for (key,act),count in maps.items() if count>1]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('old',type=Path)
    parser.add_argument('new',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    tok=tokenizer()
    print('27B tokenizer.json loaded',flush=True)
    result={'tokenizer':'local/Qwen3.8-27B','counting':'房间全部user/assistant/tool/auto原文以换行连接，encode(add_special_tokens=False)，不含跨房间历史与稳定system/schema','revision4':measure(args.old,tok),'revision5':measure(args.new,tok)}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lines=['|房型|房间数 revision4/revision5|revision4 最小/P25/中位/P75/P90/最大|revision5 最小/P25/中位/P75/P90/最大|','|---|---|---|---|']
    for kind in sorted(set(result['revision4']['by_type'])|set(result['revision5']['by_type'])):
        cells=[]
        for version in ('revision4','revision5'):
            row=result[version]['by_type'].get(kind)
            cells.append('/'.join(str(row[key]) for key in ('min','p25','median','p75','p90','max')) if row else '—')
        counts='/'.join(str(result[version]['by_type'].get(kind,{}).get('n',0)) for version in ('revision4','revision5'))
        lines.append('|'+kind+'|'+counts+'|'+'|'.join(cells)+'|')
    args.output.with_suffix('.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
