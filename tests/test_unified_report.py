"""报告统计使用有限原值、明确分母与配对检验。"""
from typing import Any

import pytest

from train.sft.unified_report import (
    combat_loss,
    combat_win,
    describe,
    exact,
    paired_counts,
    rate,
    wilson,
)


def test_quantiles_and_invalid_inputs():
    assert describe([4., 1., 3., 2.]) == pytest.approx([1., 1.75, 2.5, 3.25, 3.85, 4., 2.5])
    with pytest.raises(ValueError, match='非空'):
        describe([])
    with pytest.raises(ValueError, match='有限'):
        describe([float('nan')])


def test_combat_uses_settled_life_and_original_timed_win_rule():
    metric: dict[str, Any] = {'result': {'terminal': True, 'outcome': 'win'},
              'parts': {'timed': True, 'killed_in_time': False,
                        'life': {'before_room': {'hp': 50}, 'settled': {'hp': 60}}}}
    assert not combat_win(metric)
    assert combat_loss(metric) == -10
    metric['parts']['timed'] = False
    assert combat_win(metric)


def test_pairing_requires_identical_ids():
    assert paired_counts({'a': True, 'b': False}, {'b': True, 'a': False}, bool) == (1, 1)
    with pytest.raises(ValueError, match='配对清单'):
        paired_counts({'a': True}, {'b': True}, bool)


def test_denominators_and_paired_exact_test():
    assert rate(3, 20) == '3/20（15.0%）'
    assert rate(1961, 2000) == '1961/2000（98.1%）'
    assert rate(1791, 2000) == '1791/2000（89.6%）'
    assert '100局' in wilson(0, 100)
    assert exact(0, 0) == 1
    assert exact(0, 14) == pytest.approx(.0001220703125)
    assert exact(4, 10) == exact(10, 4)
