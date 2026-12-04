import json

import strategic_reward_pair as pair
from strategic_teacher_timing import normalize_game


def test_only_root_win_time_ignored():
    pair._TIMING_AUDITS.clear()
    assert pair.field_differences({'win_time':39,'hp':5},{'win_time':3,'hp':5})==[]
    assert pair._TIMING_AUDITS[-1]['only_timing_different']
    assert pair.field_differences({'win_time':39,'hp':5},{'win_time':3,'hp':4})==[{'path':'/hp','expected':5,'actual':4}]
    assert not pair._TIMING_AUDITS[-1]['only_timing_different']
    assert pair.field_differences({'x':{'win_time':1}},{'x':{'win_time':2}})


def test_existing_time_only_room_restored_without_discarding_evidence(tmp_path):
    scene={'type':'REWARDS','start':1,'end':2,'status':'different','differences':[{'path':'/win_time','expected':39,'actual':3}]}
    (tmp_path/'audit.json').write_text(json.dumps([scene]))
    (tmp_path/'viewer.json').write_text(json.dumps({'rooms':[{'usable':False,'validation':[{'type':'REWARDS','start':1,'end':2,'status':'different'}]}]}))
    normalize_game(tmp_path)
    assert json.loads((tmp_path/'viewer.json').read_text())['rooms'][0]['usable']
    assert json.loads((tmp_path/'audit-before-timing-policy.json').read_text())[0]['status']=='different'
    assert json.loads((tmp_path/'timing-policy-audit.json').read_text())[0]['only_timing_different']
    normalize_game(tmp_path)
    assert json.loads((tmp_path/'timing-policy-audit.json').read_text())
