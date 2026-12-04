"""统一数据过滤、实际 27B 工具监督边界与读题判分回归。"""
import json

import pytest

from train.sft import unified_data as data
from train.sft.unified_eval import grade, same_answer
from train.sft.unified_protocol import STRATEGIC_SYSTEM
from train.sft.unified_train import complete_micro_batches


def test_room_filter_excludes_low_probability_and_auto_only(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'TEACHER', tmp_path)
    directory = tmp_path / 'runs/DEFECT/A00/R800_100000'
    directory.mkdir(parents=True)
    rooms = [{'act': 1, 'turns': [{'role': 'user', 'page_type': 'EVENT'}]} for _ in range(4)]
    (directory / 'dialogue.json').write_text(json.dumps({'rooms': rooms}))
    demos = [
        {'room_index': 0, 'role': 'assistant', 'category': 'EVENT', 'selected_probabilities': [.2]},
        {'room_index': 1, 'role': 'auto', 'selected_probabilities': [1.]},
        {'room_index': 2, 'role': 'assistant', 'category': 'EVENT', 'selected_probabilities': [.1999]},
        {'room_index': 3, 'role': 'assistant', 'category': 'EVENT', 'selected_probabilities': [.5, .3]},
    ]
    (directory / 'demonstrations.json').write_text(json.dumps(demos))
    selected, low = data.inspect_run(('runs/DEFECT/A00/R800_100000/dialogue.json', {0, 1, 2, 3}))
    assert [x['room_index'] for x in selected] == [0]
    assert low == 2


def test_actual_27b_tool_mask_and_reading_has_no_added_system(tmp_path, monkeypatch):
    data.init()
    monkeypatch.setattr(data, 'TEACHER', tmp_path)
    data.cached_dialogue.cache_clear()
    directory = tmp_path / 'runs/DEFECT/A00/R800_100000'
    directory.mkdir(parents=True)
    turns = [
        {'role': 'user', 'page_type': 'EVENT', 'text': '当前决策: 事件\n1: 离开'},
        {'role': 'assistant', 'text': json.dumps({'name': '选择', 'arguments': {'选项': [1]}})},
        {'role': 'tool', 'text': '{停点: 房间结束, 已执行: 1}'},
        {'role': 'auto', 'text': '自动：当前界面已结算'},
    ]
    (directory / 'dialogue.json').write_text(json.dumps({'rooms': [{'act': 1, 'turns': turns}]}))
    meta = {'path': 'runs/DEFECT/A00/R800_100000/dialogue.json', 'room_index': 0,
            'seed': 'R800_100000', 'category': 'EVENT'}
    _, row, vector = data.encode_room(meta)
    assert row['messages'][0] == {'role': 'system', 'content': STRATEGIC_SYSTEM}
    assert data._tokenizer is not None
    text = data._tokenizer.decode([token for token, mask in zip(vector['input_ids'], vector['completion_mask'], strict=True) if mask])
    assert '<function=选择>' in text
    assert '房间结束' not in text
    reading = {'id': 'reading', 'messages': [{'role': 'user', 'content': '药栏容量是多少？'},
                                           {'role': 'assistant', 'content': '3'}], 'tools': [], 'supervise': [1]}
    row, encoded = data.encode_reading(reading)
    assert row['messages'][0]['role'] == 'user'
    assert sum(encoded['completion_mask']) > 0
    data.cached_dialogue.cache_clear()


def test_tail_singletons_split_an_earlier_global_microbatch():
    parts = [list(range(9))] + [[i] for i in range(9, 19)]
    groups = complete_micro_batches(parts)
    assert len(groups) == 2
    assert all(len(step) == 8 and all(step) for step in groups)
    assert sorted(i for step in groups for part in step for i in part) == list(range(19))
    assert parts[0] == list(range(9))
    with pytest.raises(ValueError, match='独立行不足'):
        complete_micro_batches([[0], [1], [2]])


def test_reading_json_answers_and_scalar_format():
    assert same_answer('{"a": 1, "b": 2}', '{"b":2,"a":1}')
    assert same_answer(' 4\n', '4')
    assert not same_answer('答案是4', '4')
    assert same_answer('先读取公开药栏容量。\n4', '4')
    assert not same_answer('4\n补充说明', '4')
    assert not same_answer('[2,1]', '[1,2]')
    assert not same_answer('true', '1')
    assert not same_answer('{"a":true}', '{"a":1}')
    assert not same_answer('NaN', 'NaN')
    assert not same_answer('{"a":1,"a":1}', '{"a":1}')


def test_teacher_call_comparison_keeps_argument_types_and_defaults():
    item = {'task': 'teacher', 'gold': {'name': '选择', 'arguments': {'选项': [1]}}}

    def reply(arguments):
        return {'choices': [{'finish_reason': 'tool_calls', 'message': {'tool_calls': [
            {'function': {'name': '选择', 'arguments': arguments}}]}}]}

    assert grade(item, reply('{"选项":[1]}'))
    assert not grade(item, reply('{"选项":[true]}'))
    assert not grade(item, reply('{"选项":[1.0]}'))
    assert not grade(item, reply('{"选项":[1],"离开":false}'))
