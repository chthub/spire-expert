import json

import strategic_token_report as report
from strategic_teacher_token_parallel import merge


class Tokenizer:
    def encode(self,text,**kwargs):return list(range(len(text)))
    def apply_chat_template(self,messages,**kwargs):return list(range(sum(len(row['content']) for row in messages)))


def test_empty_room_does_not_invoke_chat_template():
    assert report.template_count([],object())==0


def test_parallel_merge_matches_serial_exactly(tmp_path,monkeypatch):
    monkeypatch.setattr(report,'system_prompt',lambda:'system')
    tok=Tokenizer();parts=[]
    for number in range(2):
        key=f'game-{number}';folder=tmp_path/key;folder.mkdir()
        viewer={'meta':{'key':key},'rooms':[
            {'room':'先古','room_type':'ANCIENT','act':1,'turns':[{'role':'user','text':'本幕完整地图: 甲乙','page_type':'MAP'}]},
            {'room':'战','room_type':'COMBAT','act':1,'turns':[{'role':'auto','text':'结算'}]},
            {'room':'尾房','room_type':'COMBAT','act':1,'turns':[]},
        ]}
        (folder/'viewer.json').write_text(json.dumps(viewer,ensure_ascii=False))
        part=report.measure(tmp_path,tok,pattern=f'{key}/viewer.json',raw_roles=True)
        part['job_keys']=[key];parts.append(part)
    serial=report.measure(tmp_path,tok,pattern='*/viewer.json')
    parallel=merge(parts)
    for field in ['games','rooms','by_type','by_role','with_template_by_type','first_map_rounds','repeated_act_maps','details']:
        assert parallel[field]==serial[field],field
    assert parallel['empty_dialogue_rooms']==2
