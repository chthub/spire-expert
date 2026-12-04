"""量产抽样不接受冲突答案，同页共享配额且优先轮换来源。"""
from collections import Counter

from datagen.combat_tools.page_consequences_build import sample


def test_sample_respects_page_limits_and_strata():
    rows = [(1, i, '计数？', str(i % 2), ('计数',), f'{i % 3}', str(i)) for i in range(1, 13)]
    rows += [(1, 13, '冲突？', a, ('计数',), '1', '13') for a in ('0', '1')]
    selected, available = sample(rows, Counter({2: 2}), 6, {3}, train=False)
    assert len(selected) == 6
    assert {int(r[-1]) % 3 for r in selected} == {0, 1, 2}
    assert all(r[1] not in {2, 3, 13} for r in selected)
    assert available['计数'] == 12
