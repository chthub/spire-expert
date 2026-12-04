"""水晶球的可逆紧凑编码；编号、坐标、范围和已公开物品全部保留。"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

GRID='格子号（列→行:单格/范围）'
RANGES='格子号（列→行范围=起号，每格单格/范围各1号）'
REVEALED='已揭开格'
TAIL='棋盘物品'
CELL=re.compile(r'占卜格子\((\d+),(\d+)\)(（范围占卜）)?$')
OPEN=re.compile(r'已揭开\((\d+),(\d+)\)：(.+)$')


def encode(value: Any) -> Any:
    if isinstance(value,list):
        return [encode(item) for item in value]
    if not isinstance(value,dict):
        return value
    result={key:encode(item) for key,item in value.items()}
    if '当前决策更新' in result:
        patch=result.pop('当前决策更新')
        update=patch['更新']
        decision={'标题':update.get('标题','沿用'),**update,'沿用未列字段':True}
        keyed=[]
        for field in ('候选牌','货架','奖励','当前选择'):
            part=update.get(field)
            if isinstance(part,dict) and set(part)<={'更新','移除'}:
                keyed.append(field)
                decision.pop(field,None)
                if part.get('更新'):
                    decision[field]=part['更新']
                if part.get('移除'):
                    decision[field+'移除项']=part['移除']
        if keyed:
            decision['逐项沿用']=keyed
        if '标题' not in update:
            decision['标题沿用']=True
        if '选项' not in update:
            decision['选项沿用']=True
        if patch.get('移除'):
            decision['移除字段']=patch['移除']
        decision.setdefault('选项',[])
        result['当前决策']=decision
    options=result.get('选项',[])
    cells=[]
    others=[]
    for row in options:
        match=CELL.fullmatch(row.get('说明','')) if isinstance(row,dict) and set(row)=={'动作','说明'} else None
        if match:
            cells.append((int(match[1]),int(match[2]),bool(match[3]),row['动作']))
        else:
            others.append(row)
    if len(cells)>=12 and all('动作' in row for row in options) and [row['动作'] for row in options]==sorted(row['动作'] for row in options):
        grouped=defaultdict(dict)
        for x,y,big,number in cells:
            grouped[x].setdefault(y,['',''])[int(big)]=str(number)
        paired=all(ids[0] and ids[1] and int(ids[1])==int(ids[0])+1 for ys in grouped.values() for ids in ys.values())
        if paired:
            rows={}
            for x,ys in sorted(grouped.items()):
                runs=[]
                for y,ids in sorted(ys.items()):
                    number=int(ids[0])
                    if runs and y==runs[-1][1]+1 and number==runs[-1][2]+2*(y-runs[-1][0]):
                        runs[-1][1]=y
                    else:
                        runs.append([y,y,number])
                rows[x]=' '.join((str(a) if a==b else f'{a}–{b}')+f'={number}' for a,b,number in runs)
            result[RANGES]=rows
        else:
            result[GRID]={x:' '.join(f'{y}:'+('/'.join(ids) if ids[1] else ids[0]) for y,ids in sorted(ys.items())) for x,ys in sorted(grouped.items())}
        result['选项']=others
    title=result.get('标题','')
    if isinstance(title,str) and title.startswith('水晶球：'):
        parts=title.split('；')
        opened=[]
        tail=[]
        for part in parts[1:]:
            match=OPEN.fullmatch(part)
            if match and not tail:
                opened.append((int(match[1]),int(match[2]),match[3]))
            else:
                tail.append(part)
        if opened and opened==sorted(opened):
            groups=defaultdict(list)
            for x,y,item in opened:
                groups[item].append(f'{x},{y}')
            result['标题']=parts[0]
            result[REVEALED]={item:' '.join(coords) for item,coords in groups.items()}
            if tail:
                result[TAIL]='；'.join(tail)
    return result


def decode(value: Any) -> Any:
    if isinstance(value,list):
        return [decode(item) for item in value]
    if not isinstance(value,dict):
        return value
    result={key:decode(item) for key,item in value.items()}
    decision=result.get('当前决策',{})
    if isinstance(decision,dict) and decision.get('沿用未列字段') is True:
        update=dict(result.pop('当前决策'))
        update.pop('沿用未列字段')
        removed=update.pop('移除字段',[])
        for field in update.pop('逐项沿用',[]):
            items=update.pop(field,{})
            gone=update.pop(field+'移除项',[])
            update[field]={'更新':items,**({'移除':gone} if gone else {})}
        if update.pop('标题沿用',False):
            update.pop('标题',None)
        if update.pop('选项沿用',False):
            update.pop('选项',None)
        result['当前决策更新']={'更新':update,**({'移除':removed} if removed else {})}
    if RANGES in result:
        grid={}
        for x,ys in result.pop(RANGES).items():
            cells=[]
            for run in ys.split():
                span,start=run.split('=')
                ends=list(map(int,span.split('–')))
                first,last=ends[0],ends[-1]
                for y in range(first,last+1):
                    number=int(start)+2*(y-first)
                    cells.append(f'{y}:{number}/{number+1}')
            grid[x]=' '.join(cells)
        result[GRID]=grid
    if GRID in result:
        options=result.get('选项',[])
        for x,ys in result.pop(GRID).items():
            for cell in ys.split():
                y,numbers=cell.split(':')
                for big,number in enumerate(numbers.split('/')):
                    if number:
                        options.append({'动作':int(number),'说明':f'占卜格子({x},{y})'+('（范围占卜）' if big else '')})
        result['选项']=sorted(options,key=lambda row:row['动作'])
    if REVEALED in result:
        opened=[]
        for item,coords in result.pop(REVEALED).items():
            for coord in coords.split():
                x,y=map(int,coord.split(','))
                opened.append((x,y,item))
        parts=[result['标题'],*(f'已揭开({x},{y})：{item}' for x,y,item in sorted(opened))]
        if TAIL in result:
            parts.append(result.pop(TAIL))
        result['标题']='；'.join(parts)
    return result
