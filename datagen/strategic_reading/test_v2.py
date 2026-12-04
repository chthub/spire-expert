"""v2原文保真与答案格式回归，测试文件仅放本生成器目录。"""
from copy import deepcopy
from typing import Any

from datagen.strategic_reading.v2_source import (
    answer,
    contexts,
    history_text,
    verify_segments,
)


def test_scalar_booleans_are_chinese():
    assert answer(True)=='是'
    assert answer(False)=='否'
    assert answer(25)=='25'
    assert answer(['攻击','消耗'])=='["攻击","消耗"]'
    assert answer({'可购买':False})=='{"可购买":"否"}'


def test_original_whitespace_and_roles_preserved():
    turns=[{'role':'user','text':'页面:\n  计划路线: 先古(3,0)→首领(3,15)  \n'},
           {'role':'assistant','text':'{"name":"奖励","arguments":{"领取":[2]}}'},
           {'role':'tool','text':'{停点: 执行完, 已执行: 1}\n'}]
    body,segments=history_text(turns)
    assert verify_segments(body,segments,{'turns':turns})
    assert all(body[s['start']:s['end']]==t['text'] for s,t in zip(segments,turns,strict=True))
    assert '尚未制定' not in body
    altered=deepcopy(turns);altered[0]['text']=altered[0]['text'].rstrip()
    assert not verify_segments(body,segments,{'turns':altered})


def fixture() -> tuple[dict[str, Any], dict[int, Any]]:
    page='公开局面:\n  v0.111.0|故障机器人|进阶0|地图1|暗港|仪式兽(3,16)|破损核心|打击\n  玩家: 75/75|金币99|药水（0/3）: 无\n  当前决策: 商店\n'
    turns=[{'role':'user','text':page,'native_steps':[0]},
           {'role':'assistant','text':'{"name":"购买","arguments":{"序列":[1]}}','native_steps':[0]},
           {'role':'tool','text':"{停点: 执行完, 已执行: 1, 变化: {玩家: 金币75}}",'native_steps':[0]}]
    viewer={'meta':{'key':'fixture'},'rooms':[{'act':1,'room':'店(3,0)','turns':turns}]}
    raw={i:{'step':i,'map':{'act':0},'state':{'run':{'coord':[0,3],'gold':gold}}} for i,gold in [(0,99),(1,75)]}
    return viewer,raw


def test_tool_uses_post_step_snapshot_and_full_history():
    viewer,raw=fixture();rows=list(contexts(viewer,raw))
    assert len(rows)==2
    after=rows[-1]
    assert after['row']['step']==1 and after['row']['state']['run']['gold']==75
    assert '金币75' in after['state']['玩家']
    assert [s['role'] for s in after['segments']]==['user','assistant','tool']
    assert verify_segments(after['body'],after['segments'],viewer['rooms'][0])


def test_cross_room_post_state_is_not_used():
    viewer,raw=fixture();raw[1]['state']['run']['coord']=[1,4]
    assert len(list(contexts(viewer,raw)))==1


def test_bad_room_is_excluded():
    viewer,raw=fixture()
    viewer['meta']['key']='train-SILENT-A05-R802_100753'
    viewer['rooms'][0].update(act=3,room='火(6,13)')
    assert not list(contexts(viewer,raw))
