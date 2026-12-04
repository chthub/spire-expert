"""回合页使用的可见战斗字段；不推演动作或读取未来状态。"""
from __future__ import annotations

from dataclasses import dataclass

BACK_SIDES = {'BACK_ATTACK_LEFT': '左', 'BACK_ATTACK_RIGHT': '右'}
FACING = {0: '右', 1: '左'}


def power_ids(unit: dict) -> set[str]:
    return {p['name'] for p in unit.get('powers', ()) if p['amount'] != 0}


@dataclass(frozen=True)
class Facing:
    direction: str | None
    sides: dict[int, str]

    def label(self, index: int) -> str:
        if side := self.sides.get(index):
            if self.direction:
                return f'（{side}·{"正面" if side == self.direction else "背后"}）'
            return f'（{side}）'
        return ''


def facing(raw: dict) -> Facing | None:
    """朝向只读遭到包围的计数；不从伤害或敌人编号反推。"""
    surrounded = next((p for p in raw['player']['powers'] if p['name'] == 'SURROUNDED' and p['amount'] > 0), None)
    if surrounded is None:
        return None
    sides = {}
    for index, unit in enumerate(raw['encounter']):
        marked = power_ids(unit) & BACK_SIDES.keys()
        if len(marked) == 1:
            sides[index] = BACK_SIDES[next(iter(marked))]
    return Facing(FACING.get(surrounded.get('counter')), sides)


def enemy_stage(unit: dict) -> str:
    """从已获得的阶段能力识别实验体的可见形态。"""
    if unit['kind'] != 'TestSubject':
        return ''
    powers = power_ids(unit)
    if 'NEMESIS' in powers:
        return '第三形态'
    if 'PAINFUL_STABS' in powers:
        return '第二形态'
    if 'ADAPTABLE' in powers:
        return '第一形态'
    return ''


def revival_pending(unit: dict) -> bool:
    """保留画面中仍在等待复活的敌人，不把已离场单位加回目标菜单。"""
    return bool(unit['is_dead'] and not unit['is_escaped'] and unit.get('removed_after_death') is False
                and power_ids(unit) & {'REATTACH', 'ADAPTABLE', 'ILLUSION'})
