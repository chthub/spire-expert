"""新版对照报告的计数、终止状态和原生轨迹兼容回归。"""
from scripts.gpt_pincer_report import (
    action_rows,
    figures,
    ledger_loss,
    query_stats,
    show_result,
)
from scripts.gpt_pincer_rerun import REGISTRY, frozen_registry


def request(number, q, result, segment=1):
    return {'type': 'request', 'number': number, 'segment': segment, 'call': ['百科', {'关键词': q}],
            'return': result, 'usage': {'prompt_tokens': 10, 'completion_tokens': 2,
                                        'completion_tokens_details': {'reasoning_tokens': 1}}}


def test_query_counts_distinguish_retry_switch_and_miss():
    rows = [request(1, '闪电充能球', '闪电|充能球|效果'), request(2, '闪电', '闪电|充能球|效果'),
            request(3, '小雾', '无完全匹配，相近条目：\n气态炸弹|敌人'), request(4, '不存在', '无匹配'),
            request(5, '小雾', '无完全匹配，相近条目：\n气态炸弹|敌人'),
            request(6, '活雾', '活雾|敌人|生命', segment=2)]
    stats = query_stats(rows)
    assert stats['counts'] == {'百科': 6, '正文': 3, '提示': 2, '无匹配': 1, '换词': 3, '同条换词': 1}
    assert stats['tokens'] == (60, 12, 6, 0)


def test_stop_and_ledger_shapes():
    loss = {'enemy_loss': 13, 'hp_change': 2, 'self_loss': 1, 'negative_unlogged_delta': 2}
    action = ['end_turn']
    assert list(action_rows([{'type': 'action', 'action': action, 'ledger': loss},
                            {'type': 'request', 'applied': [action], 'ledger': [loss]}])) == [(action, loss)] * 2
    assert ledger_loss(loss) == 16
    assert show_result(figures([])) == '未开始'
    assert show_result(figures([{'type': 'request'}])) == '进行中'
    assert show_result(figures([{'type': 'result', 'outcome': None, 'stop': '回合调用上限'}])) == '回合调用上限'


def test_frozen_tool_description_is_local():
    base = REGISTRY['百科'][0]['function']['description']
    schema = frozen_registry()['百科'][0]
    assert schema['function']['description'] == base.removesuffix('【】内的词可继续查询。')
    assert REGISTRY['百科'][0]['function']['description'] == base
