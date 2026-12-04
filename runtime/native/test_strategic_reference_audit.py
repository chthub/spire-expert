import json

from sim.compact_view import format_compact_text
from strategic_reference_audit import audit


def viewer(target):
    state={'概要':'v|人|A|幕|图|首领|遗物|中和, 打击×5','当前决策':{'标题':'篝火','可升级牌面':'中和、打击','选项':[{'动作':2,'说明':'锻造；可升级目标有6张'}]}}
    return {'meta':{'key':'fixture'},'rooms':[{'turns':[{'role':'user','text':format_compact_text({'公开局面':state})},{'role':'assistant','text':json.dumps({'name':'篝火','arguments':{'序列':[[2,target]]}},ensure_ascii=False)}]}]}


def test_invisible_root_number_is_not_resolved_by_unrelated_numbers():
    count,errors=audit(viewer(11),'fixture')
    assert count['references']==2 and count['resolved']==1
    assert errors[0]['reference']==11


def test_visible_name_and_option_number_resolve():
    count,errors=audit(viewer('中和'),'fixture')
    assert count['references']==count['resolved']==2
    assert not errors


def test_same_base_name_different_face_does_not_match():
    count,errors=audit(viewer('中和+'),'fixture')
    assert count['resolved']==1
    assert errors
