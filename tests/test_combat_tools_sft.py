"""局内数据的真实绑定、损失范围与汇总口径。"""
import json

import pytest

from datagen.combat_tools.build import TOOLS, as_demo, choose_samples
from datagen.combat_tools.examples import audit_page, invalid_at, invalid_candidates
from eval.combat_tools_report import metrics
from harness.combat import Combat, enter
from train.sft.combat_tools_train import BASE, features, normalize_messages


def test_correction_has_only_recovery_loss():
    from transformers import AutoTokenizer

    if not BASE.exists():
        pytest.skip('需要本地 4B tokenizer')
    r = as_demo({'id': 'test'}, '回合页', [
        (('出牌', {'序列': [6]}), '先前结果'), (('药水', {'药水': 19}), '第二个结果'),
        (('结束回合', {}), '下一回合')], 'correction', '药水栏位', skip=1)
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    vec = features(tok, r)
    target = tok.decode([i for i, mask in zip(vec['input_ids'], vec['completion_mask'], strict=True) if mask])
    assert target == '<tool_call>\n{"name": "结束回合", "arguments": {}}\n</tool_call><|im_end|>'
    assert r['tools'] == TOOLS
    assert json.loads(r['messages'][2]['tool_calls'][0]['function']['arguments']) == {'序列': [6]}
    assert normalize_messages(r['messages'])[2]['tool_calls'][0]['function']['arguments'] == {'序列': [6]}


def test_reject_private_fields():
    audit_page('抽牌堆（无序，3张）: 打击×3\n已知置顶: 防御')
    with pytest.raises(ValueError, match='内部字段'):
        audit_page('draw_pile: 顺序')
    with pytest.raises(ValueError, match='必须无序'):
        audit_page('抽牌堆（3张，顺序）: 打击×3')


def test_invalid_uses_real_dispatch():
    from datagen.combat_tools.collect import KEYS, exclusion
    from scripts.combat_decision_trace import read_entries

    if not KEYS.exists():
        pytest.skip('需要冻结评测入场；此夹具不生产训练数据')
    _, _, panel = exclusion()
    row = read_entries(KEYS.parent / 'entries', [panel[0]])[panel[0]][0]
    game = Combat(enter(row, 913), row)
    call = dict(invalid_candidates(game))['药水栏位']
    payload = invalid_at(game, '药水栏位', call)
    assert '停在: 第1项不合法：瓶号不存在' in payload
    assert not game.ledger


def test_metrics_counts_zero_plays_and_immediate_query_followup():
    trace = [
        {'type': 'request', 'number': i, 'segment': 1, 'call': call, 'stop': stop, 'applied': applied,
         'return': reply, 'wire': {'response_content': '原文'}}
        for i, (call, stop, applied, reply) in enumerate([
            (['百科', {'关键词': '脆弱'}], '查询', [], ''),
            (['百科', {'关键词': '脆弱'}], '查询', [], ''),
            (['出牌', {'序列': [1, 2]}], '执行完', [['play'], ['play']], ''),
            (['出牌', {'序列': [1]}], '下一项不合法', [], '第1项不合法：需要指定目标（可选）'),
        ], 1)
    ]
    counts, calls, plays, errors, _ = metrics(trace)
    assert (counts['legal'], counts['repeat_query'], counts['query_then_legal']) == (3, 1, 1)
    assert calls == [4] and plays == [2, 0] and errors == {'需要指定目标': 1}


def test_no_two_training_examples_from_same_scene():
    import random

    samples = [{'id': f'{i}/{kind}/{kind}', 'character': 'Silent', 'room': 'monster',
                'kind': kind, 'subtype': kind} for i in range(30) for kind in ('demo', 'qa', 'query', 'correction')]
    selected = choose_samples(samples, 30, random.Random(42))
    assert selected and len({x['id'].split('/')[0] for x in selected}) == len(selected)
