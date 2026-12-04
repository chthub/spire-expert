"""验证触发读口不改变结算，以及回合页使用实际敌方结算。"""
from __future__ import annotations

import json

import pytest

from scripts.combat_harness_audit import (
    MODIFIERS,
    Case,
    Coverage,
    fixture,
    modifier_probe,
    prepared,
    rs,
)
from scripts.combat_turn_preview import merge_trigger_lines


def snapshot(on: bool, card: str, role: str, actions: list[dict]) -> bytes:
    raw = rs.state_to_dict(prepared(card, role, False, focus=True))
    raw['player']['relics'] = [{'id': 'SHURIKEN', 'counter': 2}, {'id': 'ORNAMENTAL_FAN', 'counter': 2},
                               {'id': 'TUNGSTEN_ROD'}]
    raw['player']['powers'] += [{'name': 'MACHINE_LEARNING', 'amount': 1}, {'name': 'DEMESNE', 'amount': 1}]
    rm = Case(rs.state_from_dict(raw), role, Coverage()).rm
    rm.set_record_combat_triggers(on)

    def observe() -> list:
        rows = rm.combat_log()
        if on:
            for e in rows:
                e.pop('trigger_source', None)
        else:
            assert not any('trigger_source' in e for e in rows)
        return [rm.available_actions(), rs.state_to_dict(rm.combat_state()), rows]

    initial = [observe()]
    for action in actions:
        outcome = rm.take_action(action)
        assert outcome == 'advanced', outcome
        initial.append([outcome, *observe()])
    return json.dumps(initial, ensure_ascii=False, separators=(',', ':')).encode()


@pytest.mark.parametrize(('card', 'role', 'actions'), [
    ('BASH', 'Ironclad', [{'action': 'play_card', 'hand_idx': 0, 'target_index': 0}, {'action': 'end_turn'}]),
    ('HOLOGRAM', 'Defect', [{'action': 'play_card', 'hand_idx': 0},
                          {'action': 'combat_resolve_choice', 'option': 0}, {'action': 'end_turn'}]),
    ('ZAP', 'Defect', [{'action': 'play_card', 'hand_idx': 0}, {'action': 'end_turn'}]),
])
def test_tracing_preserves_legacy_rows_and_state(card: str, role: str, actions: list[dict]) -> None:
    assert hasattr(rs.RunManager, 'combat_triggers'), '请用工作区内的隔离 wheel'
    assert snapshot(False, card, role, actions) == snapshot(True, card, role, actions)


@pytest.mark.parametrize(('ident', 'counter', 'expected'), [
    ('ORNAMENTAL_FAN', 2, '→ 触发 精致折扇：玩家获得4格挡'),
    ('SHURIKEN', 2, '→ 触发 手里剑：玩家获得1层力量'),
    ('NUNCHAKU', 9, '→ 触发 双截棍：玩家获得1能量'),
])
def test_relic_trigger_real_response(ident: str, counter: int, expected: str) -> None:
    raw = rs.state_to_dict(prepared('BASH', 'Ironclad', False, focus=True))
    raw['player']['relics'] = [{'id': ident, 'counter': counter}]
    case = Case(rs.state_from_dict(raw), 'Ironclad', Coverage())
    result, step = case.invoke(case.board(), '出牌', [1, 1])
    assert expected in result.text()
    assert any(e['kind'] == 'trigger' and e['source']['id'] == ident for e in step.events)
    if ident != 'NUNCHAKU':
        source = next(e['trigger_source'] for e in step.events if e.get('trigger_source', {}).get('id') == ident)
        assert source['kind'] == 'relic' and source['instance'] > 0
        assert source['owner']['kind'] == 'player'
    direct = next(e for e in step.events if e['kind'] == 'damage')
    assert direct['trigger_source']['id'] == 'BASH'
    assert direct['trigger_source']['instance'] > 0


def test_unnamed_attack_uses_observed_hits_and_no_action_is_explicit() -> None:
    from scripts.combat_turn_preview import Page, last_move_text, split_enemy_events

    case = Case(prepared('BASH', 'Ironclad', False), 'Ironclad', Coverage())
    before = case.board()
    result, step = case.invoke(before, '结束回合', {})
    _, moves = split_enemy_events(step)
    move, events = next((move, events) for move, events in moves if any(e['kind'] == 'damage' for e in events))
    assert last_move_text(case.view.public, step, {**move, 'move_id': 'HIDDEN_NAME'}, events) == '攻击5'
    assert last_move_text(case.view.public, step, {**move, 'move_id': 'STUNNED'}, []) == '无行动'
    assert '上回合: 冲撞（攻击5）' in result.text()
    empty = Page('', {}, before.page.enemies, [], before.page.piles)
    assert '上回合:' not in empty.text('第1回合')
    assert '上回合: 无行动' in empty.text('第2回合')


@pytest.mark.parametrize(('role', 'relic', 'source'), [
    ('Ironclad', 'BLOOD_VIAL', '小血瓶'),
    ('Silent', 'BAG_OF_MARBLES', '弹珠袋'),
    ('Defect', 'INFUSED_CORE', '注能核心'),
])
def test_opening_trace_from_before_combat(role: str, relic: str, source: str) -> None:
    case = Case(fixture(role, relic=relic, trace_start=True), role, Coverage())
    page = case.opening().page
    opening = page.text('第1回合', opening=True)
    assert opening.index('战斗开始:') < opening.index('第1回合|')
    assert f'→ 触发 {source}：' in opening
    assert '战斗开始:' not in page.text('第2回合', opening=True)
    assert '战斗开始:' not in page.text('第1回合')


def test_choice_retains_source_of_card_that_opened_it() -> None:
    case = Case(prepared('HOLOGRAM', 'Defect', False), 'Defect', Coverage())
    _, paused = case.invoke(case.board(), '出牌', 1)
    assert paused.after.choice_kind == 'add_from_discard_to_hand'
    result, step = case.invoke(paused.after, '选择', {'选项': [1]})
    assert '→ 触发 全息影像：将' in result.text() and '加入手牌' in result.text()
    assert any(e['kind'] == 'trigger' and e.get('choice') and e['source']['id'] == 'HOLOGRAM' for e in step.events)


def test_turn_start_effects_are_separate_and_not_repeated() -> None:
    raw = rs.state_to_dict(prepared('BASH', 'Ironclad', False, focus=True))
    raw['player']['relics'] = [{'id': 'MERCURY_HOURGLASS'}]
    case = Case(rs.state_from_dict(raw), 'Ironclad', Coverage())
    result, step = case.invoke(case.board(), '结束回合', {})
    text = result.text()
    assert text.index('敌方行动:') < text.index('回合开始:') < text.index('停在:')
    assert '→ 触发 水银沙漏：' in '\n'.join(result.turn_start)
    assert '→ 触发 水银沙漏：' not in step.after.page.text('第2回合', opening=True)


def test_tungsten_rod_preserves_attack_display_and_explains_actual_hp_loss() -> None:
    key = '遗物', '钨合金棍'
    passed, proof = modifier_probe(key, MODIFIERS[key])
    assert passed, proof
    assert '意图 5→5' in proof and '实掉血 5→4' in proof
    assert '→ 触发 钨合金棍：少掉1血' in proof


def test_folded_draw_has_separate_realized_source_shares() -> None:
    raw = rs.state_to_dict(prepared('BASH', 'Ironclad', False, focus=True))
    raw['player']['powers'] += [{'name': 'MACHINE_LEARNING', 'amount': 1}, {'name': 'DEMESNE', 'amount': 1},
                                {'name': 'MIND_ROT', 'amount': 1}]
    case = Case(rs.state_from_dict(raw), 'Ironclad', Coverage())
    result, step = case.invoke(case.board(), '结束回合', {})
    draws = [e for e in step.events if e['kind'] == 'card_drawn' and e['from_hand_draw']]
    assert len(draws) == 6
    assert {e.get('trigger_source', {}).get('id') for e in draws} == {None, 'MACHINE_LEARNING', 'DEMESNE'}
    assert sum(e.get('trigger_source', {}).get('id') == 'MACHINE_LEARNING' for e in draws) == 1
    assert sum(e.get('trigger_source', {}).get('id') == 'DEMESNE' for e in draws) == 1
    assert '→ 触发 机器学习：抽1张' in result.text()
    assert '→ 触发 心灵腐化：回合抽牌数减少1张' in result.text()


def test_opening_draw_does_not_assign_unrealized_bonus_shares() -> None:
    deck = ['STRIKE_IRONCLAD', 'DEFEND_IRONCLAD'] * 3
    cs = rs.build_scenario_state(29, 'Silent', deck, 80, 100, ['BAG_OF_PREPARATION', 'RING_OF_THE_SNAKE'],
                                 'SLIMES_WEAK', game_version='v0.111.0', record_combat_triggers=True)
    case = Case(cs, 'Silent', Coverage())
    draws = [e for e in case.rm.combat_log() if e['kind'] == 'card_drawn' and e['from_hand_draw']]
    assert len(draws) == 6
    sourced = [e['trigger_source']['id'] for e in draws if 'trigger_source' in e]
    assert sourced == ['BAG_OF_PREPARATION']
    assert '→ 触发 准备背包：抽1张' in case.opening().page.text('第1回合', opening=True)


def test_merge_repeated_sources_preserves_unrelated_effects() -> None:
    assert merge_trigger_lines([
        '1号 打击：敌1掉6血；→ 触发 荆棘：玩家掉2血',
        '2号 打击：敌2掉6血；→ 触发 荆棘：玩家掉2血；抽到 防御',
    ]) == ['1号 打击：敌1掉6血；→ 触发 荆棘×2：玩家掉2血×2', '2号 打击：敌2掉6血；抽到 防御']