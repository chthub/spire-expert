"""推理档位、token 边界、单选表决及轨迹兼容。"""
import pytest

from harness.thinking_eval import Client, reasoning_count, template
from harness.thinking_publish import BEGIN, END, replace_section
from harness.thinking_report import decision_stats, mcnemar, vote


def test_template_effort_and_policy_local_only(tmp_path):
    assert template('off') == {'enable_thinking':False}
    for mode in ('low','medium','xhigh'):
        assert template(mode) == {'enable_thinking':True,'reasoning_effort':mode,'preserve_thinking':False}
    with pytest.raises(ValueError,match='本机回环'):
        Client('https://example.com/v1',tmp_path/'no-key','off')


def test_reasoning_count_uses_real_token_boundary(monkeypatch):
    class T:
        def token_to_id(self, value):
            return {'<think>':8,'</think>':9}[value]

    monkeypatch.setattr('harness.thinking_eval.tokenizer',T)
    msg={'reasoning':'原文不改\n','content':'1'}
    assert reasoning_count(msg,{'token_ids':[8,1,2,9,3]}, {}, 'low') == ('原文不改\n',2,'实发 token ID')
    assert reasoning_count(msg,{}, {'completion_tokens_details':{'reasoning_tokens':3}}, 'low')[1]==3
    assert reasoning_count({}, {}, {}, 'off')[1]==0
    assert reasoning_count({}, {}, {}, 'low')[1] is None


def test_vote_uses_page_order_and_abstains():
    p={'id':'p','order':[1,0], 'truth':[{'loss':3,'deaths':1,'n':32},{'loss':1,'deaths':0,'n':32}]}
    assert vote(p,[0,1,None])==1
    assert vote(p,[None,None]) is None
    assert vote(p,[0,1,None,0,0])==0
    assert decision_stats([p],{'p':[0,1,None]})[:5]==(1,3,2,1.,1/64)


def test_mcnemar_pairs_exclude_interfaces():
    def summary(outcome,stop='战斗结束'):
        return [{'outcome':outcome,'stop':stop}]

    a={'1':summary('loss'),'2':summary('win'),'3':summary(None,'模型请求失败')}
    b={'1':summary('win'),'2':summary('loss'),'3':summary('loss')}
    assert mcnemar(a,b)==(2,1,1,1)


def test_publish_preserves_neighbor_sections():
    old='旧报告\n'
    doc=replace_section(old,'初始快照')+'\n后续章节\n'
    assert replace_section(doc,'终版')==f'旧报告\n\n{BEGIN}\n\n终版\n\n{END}\n\n后续章节\n'
    with pytest.raises(ValueError,match='标记不完整'):
        replace_section(BEGIN,'终版')
