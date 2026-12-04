"""按原生当前房间隔离失败，不把后续房间从分母删除。"""
from types import SimpleNamespace

from strategic_teacher_recovery import failed_room
from strategic_teacher_tail import mark_tail


def row(step,floor,coord):
    return {'step':step,'state':{'run':{'act':0,'floor':floor,'coord':coord,'room':'Merchant'}}}


def test_unmapped_room_recovers_at_next_source_room():
    records=[row(10,4,[3,1]),row(11,4,[3,1]),row(12,5,[4,2]),row(13,6,[5,2])]
    trace=SimpleNamespace(rooms=[],current=None)
    host=SimpleNamespace(json=lambda op:{'run':records[0]['state']['run']})
    end,audit=failed_room(trace,host,records,10,ValueError('夹具'),14)
    assert end==12
    assert audit['status']=='error'
    assert len(trace.rooms)==1 and trace.rooms[0]['room']=='店(1,3)'
    assert trace.rooms[0]['validation'][0]['end']==12


def test_unrecoverable_tail_marks_all_remaining_rooms():
    records=[row(10,4,[3,1]),row(11,4,[3,1]),row(12,5,[4,2]),row(13,6,[5,2])]
    trace=SimpleNamespace(rooms=[],current=None)
    mark_tail(trace,records,11,ValueError('夹具'))
    assert len(trace.rooms)==3
    assert all(room['failure_category']=='后续状态无法衔接' for room in trace.rooms)
    assert all(room['validation'][0]['status']=='error' for room in trace.rooms)
