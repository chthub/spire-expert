"""冻结读页切分的抽样约束与实战计数口径。"""
from collections import Counter

from datagen.combat_tools.page_questions_build import select
from datagen.combat_tools.page_vocab import extract
from eval.combat_tools_stage1 import error_group, next_checkpoint, seven
from eval.combat_tools_target_diagnosis import consecutive
from train.sft.combat_tools_train import checkpoint_steps


def test_question_sampler_limits_answer_and_page():
    pools = {}
    for kind in range(1, 9):
        for a, offset in [('能', 0), ('1/0/可能', 100), ('2', 200), ('3', 300), ('4', 400)]:
            pools[kind, a] = [(i, f'{kind}/{a}/{i}', i+offset, '题') for i in range(50)]
    selected, counts = select(pools, 20)
    assert counts == {k: 20 for k in range(1, 9)}
    assert max(Counter(r[3] for r in selected).values()) == 2
    assert sum(k == 3 and a == '能' for k, a, *_ in selected) == 10
    assert sum(k == 7 and a == '1/0/可能' for k, a, *_ in selected) <= 8


def test_vocabulary_names_are_not_entity_names():
    out = extract('敌1 外骨骼虫（左·背后）: 5/7|0挡|虚弱2|意图: 攻击 2×3=6\n1. 防御+（1费·虚无）文案\n停在: 需要选择')
    assert out['意图·攻击'] == out['攻击a×n=b'] == out['虚无'] == out['N费'] == out['需要选择'] == 1
    assert '外骨骼虫' not in out and '防御+' not in out and '虚弱' not in out


def test_fight_report_separates_illegal_categories():
    assert error_group('未指定目标') == '目标'
    assert error_group('能量不足') == '能量／辉星'
    assert error_group('牌号越界') == '牌号'
    assert error_group('格式或多调用') == '格式'
    assert seven([12, 2, 20]) == '2/2/2/12/20/20/20'


def test_quarter_checkpoints_take_priority(tmp_path):
    assert checkpoint_steps(47976, True) == {11994, 23988}
    assert checkpoint_steps(44387, True) == {11097, 22194}
    assert checkpoint_steps(100, False) == set()
    for arm in ('3000', 'full-e1'):
        (tmp_path / arm).mkdir()
        (tmp_path / arm / 'preflight.json').write_text('{"milestones":[11994],"steps":47976}' if arm == 'full-e1' else '{"steps":100}')
    ordinary = tmp_path / '3000' / 'step-000100'
    quarter = tmp_path / 'full-e1' / 'step-011994'
    partial = tmp_path / 'full-e1' / 'step-011993.partial'
    for checkpoint in (ordinary, quarter, partial):
        checkpoint.mkdir()
        (checkpoint / 'optimizer.pt').touch()
    assert next_checkpoint(tmp_path) == str(quarter)
    evaluated = tmp_path / 'eval' / 'full-e1-step-011994'
    evaluated.mkdir(parents=True)
    (evaluated / 'done').touch()
    assert next_checkpoint(tmp_path) == str(ordinary)


def test_repeat_diagnosis_separates_rounds_and_executed_prefixes():
    bad = {'segment': 1, 'return': '停在: 第1项不合法：需要指定目标（可选：敌1、敌2）', 'call': ['出牌', {'序列': [2]}]}
    played = bad | {'applied': [['play', 0, 0]]}
    assert consecutive([bad, bad, played, bad, bad | {'segment': 2}]) == (Counter({1: 2, 2: 1}), 0)
    assert consecutive([bad] * 30) == (Counter({30: 1}), 1)
