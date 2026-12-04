"""由原始公开锚点恢复持久路线与战后摘要；不读取未来状态。"""
from __future__ import annotations
from release_config import path as release_path
import re
from sim.strategic_presentation import visible_snapshot
from sim.compact_battle import BattleSummary
from sim.compact_view import format_compact_text

def counted(text):
    result = []
    for part in text.split('、'):
        match = re.fullmatch('(.*)×(\\d+)', part)
        result.extend([match[1]] * int(match[2]) if match else [part])
    return tuple(result)

def restore_context(game, user_text, last_navigate_act):
    fields = dict(re.findall('^  (当前房间|计划路线): (.*)$', user_text, re.MULTILINE))
    game.plan_act = last_navigate_act
    plan = fields.get('计划路线', '')
    labels = plan.split('→') if '(' in plan else []
    room_parts = fields['当前房间'].split('|')
    if labels and last_navigate_act == game.row['map']['act']:
        location = re.search('\\(\\d+,\\d+\\)', room_parts[0])
        assert location is not None, (room_parts[0], labels)
        position = next((i for i, label in enumerate(labels) if location[0] in label))
        game.walked = labels[:position + 1]
        game.plan = labels[position + 1:]
    else:
        game.walked = labels
        game.plan = []
    game.used_roots = set()
    game.removed_roots = set()
    if len(room_parts) > 2:
        values = {'enemies': (), 'turns': None, 'hp_lost': None, 'potions': (), 'encounter': None, 'potion_count': None}
        for part in room_parts[2:]:
            if part.startswith('遭遇：'):
                values['encounter'] = part.removeprefix('遭遇：')
            elif (match := re.fullmatch('(\\d+)回合', part)):
                values['turns'] = int(match[1])
            elif (match := re.fullmatch('掉血(\\d+)', part)):
                values['hp_lost'] = int(match[1])
            elif (match := re.fullmatch('用药(\\d+)瓶', part)):
                values['potion_count'] = int(match[1])
            elif part.startswith('用药：'):
                values['potions'] = counted(part.removeprefix('用药：'))
            else:
                values['enemies'] = counted(part)
        summary = BattleSummary(**values)
        game.battle_summaries = {(game.row['map']['act'], game.row['state']['run']['floor']): summary}
    game.page = None
    actual = game.surface().snapshot
    lines = user_text.splitlines()
    end = 1
    while end < len(lines) and (not lines[end] or lines[end].startswith('  ')):
        end += 1
    expected_text = '\n'.join(lines[:end]).rstrip()
    actual_text = format_compact_text({'公开局面': visible_snapshot(actual)}).rstrip()
    if actual_text != expected_text:
        import difflib
        difference = '\n'.join(difflib.unified_diff(expected_text.splitlines(), actual_text.splitlines(), n=1))
        raise ValueError('样本初始公开页面恢复不一致：' + difference[:2000])
    return actual
