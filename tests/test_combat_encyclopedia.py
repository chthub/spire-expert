"""静态百科的本地化、精确词优先和返回格式回归。"""
from __future__ import annotations

import sim.combat_encyclopedia as book


def test_matching_priority_limit_and_empty(monkeypatch) -> None:
    rows = [book.Entry('其他', '卡牌', '描述有目标'), book.Entry('前置目标', '卡牌', '描述')]
    rows += [book.Entry(f'条目{i}', '关键词', '描述有目标') for i in range(8)]
    rows += [book.Entry('目标', '能力与状态', '精确名称')]
    monkeypatch.setattr(book, 'entries', lambda: tuple(rows))
    lines = book.encyclopedia(' 目标 ').splitlines()
    assert [line.split('|')[0] for line in lines[:3]] == ['目标', '前置目标', '其他']
    assert len(lines) == 9 and lines[-1] == '另有3条，请用更具体的关键词'
    assert book.encyclopedia('[]') == book.encyclopedia('   ') == '无匹配'


def test_localized_card_upgrade_and_static_enemy() -> None:
    card = book.encyclopedia('全息影像')
    assert card.startswith('全息影像|卡牌|1费，技能，普通')
    assert '升级：失去消耗；获得5点格挡' in card
    assert book.encyclopedia('武器库').splitlines()[1].startswith('  升级：获得固有')
    assert book.encyclopedia('倾泻').startswith('倾泻|卡牌|X费')
    assert book.encyclopedia('进阶之灾').startswith('进阶之灾|卡牌|不可打出')
    enemy = book.encyclopedia('永世沙漏')
    assert '进阶0–7 512；进阶8–10 535' in enemy
    assert '循环：消退→眼部激光→加大力度' in enemy and '伤害11×2' in enemy
    assert book.encyclopedia('脆弱').startswith('脆弱|能力与状态|')
    assert book.encyclopedia('无法从你的牌组') == '永恒|关键词|无法从你的牌组中移除或变化。'


def test_all_main_names_return_all_same_name_entries() -> None:
    from collections import Counter

    wanted = Counter((e.name, e.category) for e in book.entries())
    seen = Counter()
    for name in {name for name, _ in wanted}:
        for line in book.encyclopedia(name).splitlines():
            fields = line.split('|', 2)
            if len(fields) == 3 and fields[0] == name:
                seen[name, fields[1]] += 1
    assert seen == wanted
