"""混训继续使用原生掩码；闭卷题只传题面，按游戏数值和对象判分。"""
import json
from itertools import chain

import pytest

from eval.combat_mixed_exam import load_done, messages
from eval.combat_mixed_internal import CURATED, grade
from eval.combat_mixed_warmup import snapshot
from eval.knowledge_exam import grade_question
from train.sft.combat_mixed_data import (
    consequence_rows,
    knowledge_rows,
    knowledge_validation,
    make_plan,
)
from train.sft.combat_tools_stable import resume_checkpoint


def example(length, supervised):
    return {'input_ids': [10] * length, 'completion_mask': [0] * (length-supervised) + [1] * supervised}


def test_mixed_plan_repeats_and_no_truncation():
    vectors = {'知识': [example(15, 4)], '工具': [example(4310, 14)], '读页 v1': [example(31, 3)]}
    recipe = {'知识': 3, '工具': 2, '读页 v1': 1}
    mixed, plan, stat = make_plan(vectors, recipe)
    assert sorted(chain.from_iterable(chain.from_iterable(plan))) == list(range(6))
    assert mixed.count(vectors['工具'][0]) == 2
    assert all(len(r['input_ids']) == 4310 for r in mixed if r is vectors['工具'][0])
    assert stat['sources']['工具']['oversize'] == 2
    assert stat['sources']['工具']['share'] == pytest.approx(28 / 43)
    assert sum(v['truncated'] for v in stat['sources'].values()) == 0
    assert stat == make_plan(vectors, recipe)[2]


@pytest.mark.parametrize('seed', [0, 19, 913, 914, 88])
def test_knowledge_rejects_reserved_and_eval_run_seeds(tmp_path, seed):
    qa = tmp_path / 'qa.jsonl'
    qa.write_text(json.dumps({'id': 'qa', 'metadata': {'seed': seed}}) + '\n')
    exclusion = {'reserved_seeds': list(range(20)), 'world_seeds': [913, 914], 'excluded': [['Ironclad', 88]]}
    with pytest.raises(ValueError, match='评测种子'):
        list(knowledge_rows(qa, exclusion))


def test_knowledge_validation_uses_strict_exam_protocol(tmp_path, monkeypatch):
    a = {'id': 'q', 'question_type': 'application', 'question': '几？', 'answer': 7, 'answer_type': 'number',
         'metadata': {'answer_policy': 'calculation_last_line'}}
    monkeypatch.setattr('train.sft.combat_mixed_data.load_questions', lambda _: [a] * 300)
    one, *_ = knowledge_validation(tmp_path / 'exam.jsonl')
    assert one['messages'][-1]['content'] == '7'
    assert grade_question(one['messages'][-1]['content'], a)['correct']


def test_open_book_facts_not_sent_and_numbers_bound_to_targets():
    rubric = CURATED['历石']
    item = {'term': '历石', 'rubrics': rubric}
    prompt = messages('internal', item)
    assert all('52' not in msg['content'] for msg in prompt)
    assert grade('第七回合结束时，对全体敌人造成五十二点伤害。', rubric)[0]
    assert not grade('第七回合结束时，对随机敌人造成52点伤害。', rubric)[0]
    assert not grade('第七回合结束时，对所有敌人造成520点伤害。', rubric)[0]
    assert not grade('第七回合结束时，不会对所有敌人造成52点伤害。', rubric)[0]
    assert grade('增加50%伤害', [['增加50%伤害']])[0]
    assert not grade('增加50伤害', [['增加50%伤害']])[0]
    assert grade('未匹配的词', [])[0] is None


def test_m1b_selects_only_frozen_consequence_rows(tmp_path):
    path = tmp_path / 'train.jsonl'
    v1 = {'id': '29-Ironclad-A0/v1', 'subtype': '夹击朝向', 'split': 'train'}
    v2 = {'id': '29-Ironclad-A0/后果/1', 'subtype': '金币', 'split': 'train'}
    path.write_text('\n'.join(json.dumps(row) for row in (v1, v2)) + '\n')
    allowed = {'29-Ironclad-A0.jsonl'}
    assert list(consequence_rows(path, 'train', allowed, {'金币': 1})) == [v2]
    with pytest.raises(ValueError, match='题量'):
        list(consequence_rows(path, 'train', allowed, {'金币': 2}))
    with pytest.raises(ValueError, match='来源违规'):
        list(consequence_rows(path, 'train', {'30-Ironclad-A0.jsonl'}, {'金币': 1}))
    with path.open('a') as f:
        f.write(json.dumps(v2) + '\n')
    with pytest.raises(ValueError, match='重复'):
        list(consequence_rows(path, 'train', allowed, {'金币': 2}))


def test_m1b_warmup_reads_its_independent_plan(tmp_path):
    (tmp_path / 'plans.json').write_text('{"M1": {"warmup": 1}}')
    (tmp_path / 'plans-M1b.json').write_text('{"M1b": {"warmup": 1}}')
    run = tmp_path / 'M1b'
    run.mkdir()
    keys = ('tool', 'page_qa', 'knowledge')
    ticks = [
        {'step': 0, 'validation': {k: {'loss': 6.0} for k in keys}},
        {'step': 1, 'loss': 5.0, 'supervised': 10},
    ]
    curve = run / 'curve.jsonl'
    curve.write_text(''.join(json.dumps(row) + '\n' for row in ticks))
    assert not snapshot(tmp_path, 'M1b')['M1b']['past_warmup']
    with curve.open('a') as stream:
        for step in range(2, 23):
            row = {'step': step, 'loss': 1.0, 'supervised': 10}
            if step == 2:
                row['validation'] = {k: {'loss': 1.0} for k in keys}
            stream.write(json.dumps(row) + '\n')
    assert snapshot(tmp_path, 'M1b')['M1b']['ok']


def test_resume_checkpoint_ignores_unfinished_write(tmp_path):
    for name in ['resume-000010', 'resume-000020', 'resume-000030.partial']:
        (tmp_path / name).mkdir()
        (tmp_path / name / 'optimizer.pt').touch()
    assert resume_checkpoint(tmp_path).name == 'resume-000020'


def test_exam_resume_discards_partial_tail(tmp_path):
    path = tmp_path / 'answers.jsonl'
    path.write_bytes(b'{"id":"a"}\n{"id":')
    assert load_done(path, {'a', 'b'}) == {'a'}
    assert path.read_bytes() == b'{"id":"a"}\n'
    with pytest.raises(ValueError, match='题号'):
        load_done(path, {'b'})
