"""生产前两处返回一致性回归，页面与其他返回保持原样。"""
from typing import Any, cast

import pytest

from sim.strategic_presentation import changes
from sim.strategic_tools import INVALID, dispatch


@pytest.mark.parametrize(('before', 'after', 'expected'), [('无惧疼痛', '无惧疼痛_迅速2', '无惧疼痛→无惧疼痛_迅速2'), ('打击', '余烬', '打击→余烬'), ('打击', '打击, 防御', '新增防御'), ('打击, 防御', '打击', '移除防御'), ('中和', '中和+', '中和→中和+')])
def test_card_delta_arrows(before, after, expected):
    prefix = '版本|人|A|幕|地图|首领|无|'
    assert changes({'概要': prefix + before}, {'概要': prefix + after}) == {'牌组': expected}


@pytest.mark.parametrize(('name', 'args'), [('不存在', {}), ('购买', {'序列': ['错误']})])
def test_invalid_envelope(name, args):
    result = dispatch(cast(Any, None), name, args)
    assert result.reason == INVALID
    assert set(result.visible_data()['变化']) == {'错误'}
    assert isinstance(result.visible_data()['变化']['错误'], str)
