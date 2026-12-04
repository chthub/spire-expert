"""真实引擎资源回归；这里只验证训练预览，不切换正式协议。"""
from __future__ import annotations

import pytest

from scripts.combat_harness_audit import (
    Case,
    Coverage,
    orb_order_audit,
    prepared,
    rs,
    star_cost_audit,
)
from scripts.combat_turn_preview import bind_batch


def test_orb_order_and_empty_queue() -> None:
    assert '3/3 通过' in orb_order_audit()
    raw = rs.state_to_dict(prepared('ZAP', 'Defect', False))
    raw['player']['orbs'] = []
    case = Case(rs.state_from_dict(raw), 'Defect', Coverage())
    page = case.board().page.text('第1回合', opening=True)
    assert '\n充能球 0/3: 无\n' in page and '|辉星:' not in page


def test_all_regent_star_costs_match_engine() -> None:
    assert '46/46 通过' in star_cost_audit()


@pytest.mark.parametrize(('energy', 'stars', 'expected'), [
    (1, 7, '能量不足，需要2，现有1'),
    (2, 4, '辉星不足，需要7，现有4'),
    (1, 4, '能量不足，需要2，现有1；辉星不足，需要7，现有4'),
])
def test_regent_resource_shortage(energy: int, stars: int, expected: str) -> None:
    raw = rs.state_to_dict(prepared('SEVEN_STARS', 'Regent', False))
    raw['player'].update(energy=energy, stars=stars)
    case = Case(rs.state_from_dict(raw), 'Regent', Coverage())
    before = case.board()
    assert f'能量: {energy}/3|辉星: {stars}' in before.page.text('第1回合')
    assert '七星（2费·7辉星）' in before.page.hand[0]
    with pytest.raises(ValueError, match=expected):
        bind_batch(before, '出牌', [1], 0)


@pytest.mark.parametrize('modifier', ['local', 'void', 'scarf'])
def test_temporary_free_star_cost(modifier: str) -> None:
    raw = rs.state_to_dict(prepared('ASTRAL_PULSE', 'Regent', False, focus=True))
    raw['player']['stars'] = 0
    if modifier == 'local':
        raw['deck']['hand'][0].setdefault('combat_vars', {})['star_cost_free_this_turn'] = 1
    elif modifier == 'void':
        raw['player']['powers'].append({'name': 'VOID_FORM', 'amount': 1})
    else:
        raw['player']['relics'].append({'id': 'BRILLIANT_SCARF', 'counter': 4})
    case = Case(rs.state_from_dict(raw), 'Regent', Coverage())
    before = case.board()
    assert '星界脉冲（0费）' in before.page.hand[0]
    assert before.view['hand'][0]['star_cost'] == 0
    if 'effective_star_cost' in before.raw['deck']['hand'][0]:
        assert before.raw['deck']['hand'][0]['effective_star_cost'] == 0
    _, step = case.invoke(before, '出牌', 1)
    assert step.after.raw['player'].get('stars', 0) == 0
