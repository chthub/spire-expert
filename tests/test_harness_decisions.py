"""只选编号及按冻结真值给分的最小回归。"""
import pytest

from harness.decision_points import band, messages
from harness.decision_report import summarize
from harness.decision_sample import parse, wanted


def test_frozen_near_band():
    assert band([1.0, 0.98, None, .979]) == [0, 1]
    assert band([None, None]) == []


def test_menu_uses_only_page_and_action():
    point = {'page':'第1回合','actions':['出牌({"序列":[1]})','结束回合({})','选择({"选项":[1]})'],
             'order':[2,0,1],'band':[0,1],'truth':[66,77,88]}
    request, order = messages(point,near=True)
    assert order == [0,1]
    assert request[1]['content'].endswith('1. 出牌({"序列":[1]})\n2. 结束回合({})')
    assert '66' not in str(request) and '选择(' not in str(request)
    assert len(list(wanted([point],['4b-base'])))==12
    assert parse(' 2\n',order)==1
    for bad in ('0','3','02','答案2','2。','2\n1'):
        assert parse(bad,order) is None


def test_scoring_and_invalid_denominator():
    point = {'id':'p','actions':['a','b'],'order':[0,1],'band':[0],
             'truth':[{'loss':2,'deaths':0,'n':32},{'loss':6,'deaths':8,'n':32}], 'weights':[0,1]}
    results={('p','4b-base','full',0):{'choice':0},('p','4b-base','full',1):{'choice':None}}
    r=summarize([point],'4b-base','全候选','采样',results)
    assert (r['requests'],r['responses'],r['valid'],r['hit'],r['delta'])==(5,2,1,.2,-4)
    r=summarize([point],'random','全候选','基线',results)
    assert (r['hit'],r['death'],r['regret'])==pytest.approx((.5,.125,2))
    r=summarize([point],'4b-base','混合','采样',results)
    assert (r['hit'],r['death'],r['regret'])==pytest.approx((1,0,0))
