"""按编号合并当前决策更新，未列字段与条目沿用。"""
from __future__ import annotations

from typing import Any

from sim.compact_view import parse_compact_text

KEYED_FIELDS={'候选牌','货架','奖励','当前选择'}


def apply_decision_update(previous: dict[str,Any],patch: dict[str,Any]) -> dict[str,Any]:
    current=dict(previous)
    for key in patch.get('移除',[]):
        current.pop(key,None)
    for key,value in patch.get('更新',{}).items():
        if key in KEYED_FIELDS and isinstance(value,dict) and set(value)<={'更新','移除'}:
            items=dict(current.get(key,{}))
            for number in value.get('移除',[]):
                items.pop(number,None)
            items.update(value.get('更新',{}))
            current[key]=items
        else:
            current[key]=value
    return current


def reconstruct_decision(messages: list[dict[str,Any]]) -> dict[str,Any]:
    current={}
    for message in messages:
        if message['role']!='user':
            continue
        payload=parse_compact_text(message.get('content',message.get('text','')))
        state=payload.get('公开局面',payload.get('局面更新',{}))
        if '当前决策' in state:
            current=state['当前决策']
        elif '当前决策更新' in state:
            current=apply_decision_update(current,state['当前决策更新'])
    return current
