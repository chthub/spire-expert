"""核对公开浏览JSON与全量工具页不混入诊断状态，校验角色、动作及结构。"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import yaml
from sim.compact_view import format_compact_text, parse_compact_text
from sim.strategic_presentation import minimal_arguments
from sim.strategic_tools import TOOLS, bind_items

FORBIDDEN={'rng','rng_counters','diagnostic_snapshot','random_cursor','draw_pile_order','relic_grab_bag','discovered_cards','discovered_potions'}
ROOMS={'战','精','首领','?事','?战','?宝','店','火','宝','先古'}


def reject_constant(value):
    raise ValueError('公开JSON包含非有限数值:'+value)


def inspect(value,path,errors):
    if isinstance(value,dict):
        for key,item in value.items():
            if key in FORBIDDEN:
                errors.append({'path':path+'/'+key,'reason':'公开投影含诊断字段'})
            inspect(item,path+'/'+key,errors)
    elif isinstance(value,list):
        for index,item in enumerate(value):
            inspect(item,path+'/'+str(index),errors)
    elif isinstance(value,str):
        for word in FORBIDDEN:
            if word in value:
                errors.append({'path':path,'reason':'公开文本含诊断字段名','word':word})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('viewer',type=Path)
    parser.add_argument('rendered',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--all-runs',type=Path)
    args=parser.parse_args()
    errors=[]
    pages=turns=0
    names={tool['function']['name'] for tool in TOOLS}
    public_files=list(args.viewer.glob('source-*.json'))+[args.viewer/'samples.json']
    run_files=sorted(args.all_runs.glob('source-*/viewer.json')) if args.all_runs else []
    files=public_files+run_files
    for path in files:
        value=json.loads(path.read_text(),parse_constant=reject_constant)
        inspect(value,path.name,errors)
        sample_mode='rooms' not in value
        viewers=[value] if 'rooms' in value else [entry for entries in value['categories'].values() for entry in entries]+value['events']
        for viewer in viewers:
            maps=Counter()
            if viewer['meta']['character'] not in {'Defect','Regent','Silent'}:
                errors.append({'path':path.name,'reason':'角色不在本轮panel内'})
            for room in viewer['rooms']:
                if sample_mode and (not room.get('usable') or any(item['status']!='equal' for item in room['validation'])):
                    errors.append({'path':path.name+'/'+room['room'],'reason':'可用样例含未通过严格核验的片段'})
                if room['room_type'] not in ROOMS:
                    errors.append({'path':path.name+'/'+room['room'],'reason':'房型不在协议内'})
                for turn in room['turns']:
                    turns+=1
                    if turn['role'] not in {'user','assistant','tool','auto'} or not isinstance(turn['text'],str) or not all(isinstance(step,int) and step>=0 for step in turn['native_steps']):
                        errors.append({'path':path.name,'reason':'轮次结构非法'})
                    if turn['role']=='user':
                        payload=parse_compact_text(turn['text'])
                        if parse_compact_text(format_compact_text(payload))!=payload:
                            errors.append({'path':path.name,'reason':'页面JSON与文本逆解析不等'})
                        if '本幕完整地图:' in turn['text']:
                            maps[room['act']]+=1
                    elif turn['role']=='tool':
                        yaml.safe_load(turn['text'])
                        if any(word in turn['text'] for word in ('当前决策','本幕完整地图','路线候选')):
                            errors.append({'path':path.name,'reason':'工具返回重复页面'})
                    elif turn['role']=='auto' and '\n' in turn['text']:
                        errors.append({'path':path.name,'reason':'自动结果不是一行'})
                    if turn['role']=='assistant':
                        call=json.loads(turn['text'])
                        if call['name'] not in names:
                            errors.append({'path':path.name,'reason':'调用不在八工具注册表内'})
                        bind_items(call['name'],call['arguments'])
                        if call['arguments']!=minimal_arguments(call['name'],call['arguments']):
                            errors.append({'path':path.name,'reason':'示范含可省默认参数'})
            if any(count>1 for count in maps.values()):
                errors.append({'path':path.name,'reason':'同一幕重复完整地图','counts':dict(maps)})
    for path in sorted(args.rendered.glob('*.jsonl.gz')):
        with gzip.open(path,'rt') as stream:
            for line in stream:
                row=json.loads(line,parse_constant=reject_constant)
                inspect(row['payload'],path.name+'/'+str(row['source_step']),errors)
                pages+=1
    report={'viewer_files':len(public_files),'executed_run_files':len(run_files),'turns_checked':turns,**({'readonly_pages_checked':pages} if pages else {}),'errors':errors,'nonfinite_json_values':0}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__=='__main__':
    main()
