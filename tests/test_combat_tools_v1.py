"""定稿版只保留工具调用和正确续接。"""
import pytest

from datagen.combat_tools.v1 import ERRORS, PROMPT, assign, compact_action, dialogue
from datagen.combat_tools.v1_audit import calls, init_tokenizers, token_stats
from scripts.combat_turn_preview import INVALID, NEW_TURN


def test_sample_mix_and_no_duplicate_variant():
    index = {str(i): {'correction': list(ERRORS), 'lookup': True, 'overshoot': True} for i in range(1000)}
    variants = assign(index)
    assert variants == assign(index)
    assert sum(kind == 'correction' for kind, _ in variants.values()) == 70
    assert {s for k, s in variants.values() if k == 'correction'} == ERRORS.keys()
    assert sum(kind == 'lookup' for kind, _ in variants.values()) == 20
    assert sum(kind == 'overshoot' for kind, _ in variants.values()) == 40
    assert not any(kind == 'discard' for kind, _ in variants.values())


def test_native_templates_supervise_tool_calls_only():
    from datagen.combat_tools.v1_audit import TOKENIZERS

    if not all(path.exists() for path in TOKENIZERS):
        pytest.skip('需要两套本地 Qwen 分词器')
    init_tokenizers()
    end = compact_action(('出牌', {'序列': [1], '结束回合': True}), '新回合', NEW_TURN, [('play', 0)])
    wrong = compact_action(('出牌', {'序列': [99]}), '牌号越界', INVALID, [])
    query = compact_action(('百科', {'关键词': '瓶中船'}), '药水说明', '查询', [])
    turn = {'id': '200-Regent-A5/1/2', 'character': 'Regent', 'ascension': 5, 'room': 'monster',
            'seed': 200, 'act': 1, 'floor': 2, 'segment': 2, 'opening': '辉星: 3',
            'actions': [end], 'corrections': {'牌号越界': (0, wrong)}, 'lookup': (0, query), 'contrast': None}
    correction = dialogue(turn, ('correction', '牌号越界'))
    lookup = dialogue(turn, ('lookup', ''))
    assert correction['supervise'] == [4] and lookup['supervise'] == [2, 4]
    assert len(PROMPT.splitlines()) == 2 and '新回合开始' in PROMPT
    assert [fields[1] for fields in calls(lookup)] == ['百科', '出牌']
    assert all(0 < masked < total for row in (correction, lookup) for total, masked, _ in token_stats(row))
