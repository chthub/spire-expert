"""局内工具预览的诚实可见性、动作校验和原生模板回归。"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
import sts2_rs

from eval.token_count import DEFAULT_TOKENIZER
from scripts.combat_turn_preview import (
    FINISHED,
    MAX_CALLS_PER_TURN,
    NEW_TURN,
    REVEAL,
    SYSTEM,
    TOOLS,
    Dialogue,
    Preview,
    Step,
    batch_result,
    bind_batch,
    breakpoints,
    observe_events,
    query_result,
    stop_reason,
    tool_call,
)


def scene() -> tuple[Preview, dict]:
    deck = ['STRIKE_IRONCLAD'] * 5 + ['DEFEND_IRONCLAD'] * 4 + ['BASH', 'ANGER', 'SHRUG_IT_OFF']
    state = sts2_rs.build_scenario_state(7, 'Ironclad', deck, 70, 80, [], 'SLIMES_WEAK',
                                        ascension=10, potions=[], game_version='v0.111.0')
    row = {'rm': {'game_version': 'v0.111.0', 'ascension': 10}, 'act': 1, 'floor': 1,
           'room_type': 'monster', 'spec': {'deck': [{'id': c} for c in deck]}}
    return Preview(row), sts2_rs.state_to_dict(state)


def board(preview: Preview, wire: dict):
    cs = sts2_rs.state_from_dict(wire)
    return preview.board(cs, cs.legal_actions())


def test_compact_player_potions_and_relic_counts() -> None:
    preview, wire = scene()
    p = wire['player']
    p['relics'] = [{'id': 'BURNING_BLOOD', 'counter': 1}]
    empty = board(preview, wire).page
    lines = empty.text('第1回合').splitlines()
    assert '玩家: 70/80|0挡|无' in lines
    assert '药水（0/2）: 无' in lines
    assert not any(line.startswith('遗物计数:') for line in lines)

    p['potions'] = ['AMBERGRIS', 'SKILL_POTION']
    p['relics'].extend([{'id': 'HAPPY_FLOWER', 'counter': 1}, {'id': 'NUNCHAKU', 'counter': 13}])
    first = board(preview, wire).page
    assert '药水（2/2）: 1.龙涎香, 2.技能药水' in first.text('第1回合').splitlines()
    assert first.head.endswith('|燃烧之血, 开心小花_1, 双截棍_3')
    p['relics'][1].pop('counter')
    p['potions'].pop()
    second = board(preview, wire).page
    changes = second.text('第1回合').splitlines()
    assert changes[0].startswith('第1回合|')
    assert changes[1] == '遗物计数: 开心小花_0, 双截棍_3'
    assert second.text('第1回合', opening=True).splitlines()[0].endswith('|燃烧之血, 开心小花_0, 双截棍_3')
    assert '药水（1/2）: 1.龙涎香' in changes
    assert '玩家: 70/80|0挡|无' in changes


def test_future_draw_order_never_enters_page_or_query() -> None:
    preview, wire = scene()
    draw = wire['deck']['draw_pile']
    assert len({c['id'] for c in draw}) >= 3
    other = deepcopy(wire)
    # 位置 0 保持为公开置顶；余下次序颠倒，已知位置表示同一张牌。
    tail = draw[1:]
    if tail[0]['id'] == tail[-1]['id']:
        i = next(i for i, c in enumerate(tail) if c['id'] != tail[0]['id'])
        draw[-1], draw[i + 1] = draw[i + 1], draw[-1]
    other['deck']['draw_pile'] = [draw[0], *reversed(draw[1:])]
    assert draw[1]['id'] != other['deck']['draw_pile'][1]['id']
    for raw in (wire, other):
        raw['deck']['pinned_top'] = [0]
        raw['deck'].pop('pinned_bottom', None)
    a, b = board(preview, wire), board(preview, other)
    assert a.page.text('第1回合', opening=True) == b.page.text('第1回合', opening=True)
    assert '已知置顶:' in a.page.text('第1回合', opening=True)
    state = a.page.text('第1回合')
    assert '牌堆: 抽牌7|弃牌0|消耗0' in state and '已知置顶:' not in state and 'rng' not in state
    args = {'对象': '抽牌堆'}
    assert query_result(a, preview.public, args) == query_result(b, preview.public, args)
    assert '结果:' not in query_result(a, preview.public, args)
    for target in ('自己', '敌1'):
        assert query_result(a, preview.public, {'对象': target}) == '查看只接受抽牌堆、弃牌堆、消耗堆；状态和敌人说明请用百科查名称'
    read_tools = {t['function']['name']: t['function']['parameters']['properties']
                  for t in TOOLS if t['function']['name'] in {'查看', '百科'}}
    assert read_tools['查看']['对象']['enum'] == ['抽牌堆', '弃牌堆', '消耗堆']
    assert list(read_tools['百科']) == ['关键词'] and read_tools['百科']['关键词']['type'] == 'string'


def test_invalid_tail_keeps_prior_execution_and_explains_action() -> None:
    preview, wire = scene()
    d = wire['deck']
    card = next(c for pile in (d['hand'], d['draw_pile']) for c in pile if c['id'] == 'DEFEND_IRONCLAD')
    d['draw_pile'] = [c for c in d['draw_pile'] if c is not card]
    d['hand'] = [card, *[c for c in d['hand'] if c is not card]]
    wire['player']['energy'] = 1
    a = board(preview, wire)
    items = [1, 1]
    key = bind_batch(a, '出牌', items, 0)
    assert key == ('play', 0, None)
    # 只执行已校验的第一项，下一项在新的真实局面校验。
    cs = sts2_rs.state_from_dict(wire)
    assert cs.apply_step({'action': 'play', 'card_index': 0}) == 'advanced'
    b = preview.board(cs, cs.legal_actions())
    calls = []

    def advance(action: tuple) -> Step:
        calls.append(action)
        assert calls == [key]
        return Step(a, b, key, [], set(), 1, '第1回合', '第1回合')

    result = batch_result(preview.public, a, '出牌', items, advance, end_turn=True)
    assert calls == [key]
    assert result.reason == '第2项不合法：1号牌已打出'
    assert len(result.summaries) == 1 and result.rest == [1]
    assert '能量: 0/3' in result.state and '手牌:' in result.state
    assert all(f'{i}. {line}' in result.state for i, line in enumerate(b.page.hand, 1))
    assert '停在: 第2项不合法：1号牌已打出\n未执行: [1]\n' + '第1回合|' in result.text()
    with pytest.raises(ValueError, match='牌号不在'):
        bind_batch(a, '出牌', [999], 0)


@pytest.mark.parametrize('known', [False, True], ids=['未知牌', '已知置顶'])
def test_only_unknown_draw_stops(known: bool) -> None:
    preview, wire = scene()
    d = wire['deck']
    card = next(c for pile in (d['hand'], d['draw_pile']) for c in pile if c['id'] == 'SHRUG_IT_OFF')
    d['draw_pile'] = [c for c in d['draw_pile'] if c is not card]
    d['hand'] = [card, *[c for c in d['hand'] if c is not card]]
    if known:
        d['pinned_top'] = [0]
    manager = sts2_rs.RunManager(seed=7, character='Ironclad', ascension_level=10, game_version='v0.111.0')
    manager.debug_enter_combat(sts2_rs.state_from_dict(wire), 'monster')
    manager.set_record_combat_log(True)
    cs = manager.combat_state()
    before = preview.board(cs, cs.legal_actions())
    items = [1]
    offset = len(manager.combat_log())

    current = before

    def advance(key: tuple) -> Step:
        nonlocal current, offset
        end = key == ('end_turn',)
        manager.take_action({'action': 'end_turn'} if end else {'action': 'play_card', 'hand_idx': 0, 'target_index': None})
        state = manager.combat_state()
        after = preview.board(state, state.legal_actions())
        log = manager.combat_log()
        events = log[offset:]
        offset = len(log)
        flags = breakpoints(current, after, events, key, end=end, terminal=False)
        step = Step(current, after, key, events, flags, 1, '第1回合', '第2回合' if end else '第1回合')
        current = after
        if not end:
            assert '效果抽牌' in flags and stop_reason(step) == (FINISHED if known else REVEAL)
        return step

    payload = batch_result(preview.public, before, '出牌', items, advance, end_turn=True)
    assert payload.reason == (NEW_TURN if known else REVEAL)
    assert not payload.rest
    if known:
        assert len(payload.summaries) == 2
        assert '第2回合' in payload.state and '能量: 3/3' in payload.state
    else:
        assert len(payload.summaries) == 1 and '第1回合' in payload.state
    assert '抽到' in payload.summaries[0]
    assert '抽到' not in before.page.text('第1回合', opening=True)


@pytest.mark.parametrize('last_target', [1, 2], ids=['再次指定退场敌人', '转打其他敌人'])
def test_kill_continues_until_illegal_target_or_end_turn(last_target: int) -> None:
    preview, wire = scene()
    wire['encounter'][0].update(hp=12, max_hp=12)
    wire['encounter'][1].update(hp=34, max_hp=34)
    d = wire['deck']
    strikes = [c for pile in (d['hand'], d['draw_pile']) for c in pile if c['id'] == 'STRIKE_IRONCLAD']
    d['hand'] = [*strikes[:3], *[c for c in d['hand'] if c not in strikes[:3]]]
    d['draw_pile'] = [c for c in d['draw_pile'] if c not in strikes[:3]]
    wire['player']['energy'] = 3
    state = sts2_rs.state_from_dict(wire)
    current = before = preview.board(state, state.legal_actions())
    items = [[1, 1], [2, 1], [3, last_target]]

    def advance(key: tuple) -> Step:
        nonlocal current
        end = key == ('end_turn',)
        state.apply_step({'action': 'end_turn'} if end else {'action': 'play', 'card_index': key[1], 'target_index': key[2]})
        after = preview.board(state, state.legal_actions())
        flags = breakpoints(current, after, [], key, end=end, terminal=False)
        step = Step(current, after, key, [], flags, 1, '第1回合', '第2回合' if end else '第1回合')
        current = after
        return step

    payload = batch_result(preview.public, before, '出牌', items, advance, end_turn=True)
    assert '2号 打击→敌1' in payload.summaries[1] and '敌1 ' not in payload.state
    if last_target == 1:
        assert len(payload.summaries) == 2 and payload.reason.startswith('第3项不合法：目标当前不合法')
        assert payload.rest == [items[2]]
    else:
        assert len(payload.summaries) == 4 and not payload.rest
        assert '手牌:' in payload.state and '第2回合' in payload.state


@pytest.mark.parametrize(('power', 'expected'), [('STRENGTH', 8), ('WEAK', 4), ('VULNERABLE', 9), ('FRAIL', 3)])
def test_status_hand_value_matches_actual_combat(power: str, expected: int) -> None:
    preview, _ = scene()
    encounter = 'THE_KIN_BOSS' if power == 'WEAK' else 'FLYCONID_NORMAL' if power == 'FRAIL' else 'SLIMES_WEAK'
    deck = ['DEFEND_IRONCLAD' if power == 'FRAIL' else 'STRIKE_IRONCLAD'] * 15
    potions = [f'{power}_POTION'] if power in {'STRENGTH', 'VULNERABLE'} else []
    state = sts2_rs.build_scenario_state(2, 'Ironclad', deck, 80, 80, [], encounter, ascension=10,
                                        potions=potions, game_version='v0.111.0')
    manager = sts2_rs.RunManager(seed=2, character='Ironclad', ascension_level=10, game_version='v0.111.0')
    manager.debug_enter_combat(state, 'monster')
    manager.set_record_combat_log(True)
    if potions:
        manager.take_action({'action': 'drink_potion', 'potion_slot': 0,
                             'target_index': 0 if power == 'VULNERABLE' else None})
    else:
        for _ in range(2 if power == 'WEAK' else 1):
            manager.take_action({'action': 'end_turn'})
    cs = manager.combat_state()
    b = preview.board(cs, cs.legal_actions())
    owner = b.raw['encounter'][0] if power == 'VULNERABLE' else b.raw['player']
    assert power in {p['name'] for p in owner['powers']}
    card_id = 'DEFEND_IRONCLAD' if power == 'FRAIL' else 'STRIKE_IRONCLAD'
    index = next(i for i, c in enumerate(b.raw['deck']['hand']) if c['id'] == card_id)
    offset = len(manager.combat_log())
    assert manager.take_action({'action': 'play_card', 'hand_idx': index,
                                'target_index': None if power == 'FRAIL' else 0}) == 'advanced'
    kind = 'block' if power == 'FRAIL' else 'damage'
    event = next(e for e in manager.combat_log()[offset:] if e['kind'] == kind)
    face = b.page.hand[index]
    if kind == 'block':
        assert event['amount'] == b.view['hand'][index]['block'] == expected and f'获得{expected}点格挡' in face
    else:
        assert event['blocked'] + event['unblocked'] == expected == b.view['hand'][index]['per_target_damage'][0]['damage']
        assert f'造成{expected}点伤害' in face and '实值:' not in face
        if power == 'VULNERABLE':
            assert '｜对敌2: 6｜对敌3: 6' in face


@pytest.mark.parametrize(('upgraded', 'expected'), [(False, 25), (True, 30)])
def test_squeeze_uses_actual_damage_not_self_count(upgraded: bool, expected: int) -> None:
    preview, _ = scene()
    deck = ['SQUEEZE', 'BODYGUARD'] + ['DEFEND_NECROBINDER'] * 3
    state = sts2_rs.build_scenario_state(1, 'Necrobinder', deck, 60, 66, [], 'FLYCONID_NORMAL',
                                        game_version='v0.111.0')
    raw = sts2_rs.state_to_dict(state)
    index = next(i for i, c in enumerate(raw['deck']['hand']) if c['id'] == 'BODYGUARD')
    assert state.apply_step({'action': 'play', 'card_index': index, 'target_index': None}) == 'advanced'
    raw = sts2_rs.state_to_dict(state)
    raw['player']['energy'] = 3
    index, card = next((i, c) for i, c in enumerate(raw['deck']['hand']) if c['id'] == 'SQUEEZE')
    card['upgraded'] = upgraded
    state = sts2_rs.state_from_dict(raw)
    wire = sts2_rs.state_to_dict(state)
    assert wire['deck']['hand'][index]['calculated_value'] > expected
    before = preview.board(state, state.legal_actions())
    assert '友1 奥斯提' in before.page.text('第1回合') and f'奥斯提造成{expected}点伤害' in before.page.hand[index]
    actual = sts2_rs.RunManager(seed=1, character='Necrobinder', ascension_level=10, game_version='v0.111.0')
    actual.debug_enter_combat(state, 'monster')
    actual.set_record_combat_log(True)
    assert actual.take_action({'action': 'play_card', 'hand_idx': index, 'target_index': 0}) == 'advanced'
    event = next(e for e in actual.combat_log() if e['kind'] == 'damage')
    assert event['blocked'] + event['unblocked'] == expected


@pytest.mark.parametrize('enabled', [False, True])
def test_discard_uses_real_player_choices_action(enabled: bool) -> None:
    preview, raw = scene()
    raw['player']['potions'] = ['AMBERGRIS', 'AMBERGRIS']
    manager = sts2_rs.RunManager(seed=7, character='Ironclad', ascension_level=10, game_version='v0.111.0',
                                 player_choices=enabled)
    manager.debug_enter_combat(sts2_rs.state_from_dict(raw), 'monster')

    def current() -> Any:
        cs = manager.combat_state()
        discards = [a for a in manager.available_actions() if a['action'] == 'discard_potion']
        return preview.board(cs, [*cs.legal_actions(), *discards])

    before = current()
    args = {'药水': 2, '动作': '丢弃'}
    assert bind_batch(before, '药水', [{'药水': 2}], 0) == ('potion', 1, None)
    if not enabled:
        with pytest.raises(ValueError, match='当前不能丢弃'):
            bind_batch(before, '药水', [args], 0)
        return

    def advance(key: tuple) -> Step:
        assert manager.take_action({'action': key[0], 'potion_slot': key[1]}) == 'advanced'
        return Step(before, current(), key, [], set(), 1, '第1回合', '第1回合')

    result = batch_result(preview.public, before, '药水', [args], advance)
    assert result.summaries == ['丢弃2号药水 龙涎香'] and '药水（1/2）: 1.龙涎香' in result.state
    assert current().view['player']['hp'] == before.view['player']['hp']
    assert current().view['turn'] == before.view['turn']


def test_cumulative_hp_loss_and_previous_enemy_moves_are_carried() -> None:
    preview, wire = scene()
    rm = sts2_rs.RunManager(seed=7, character='Ironclad', ascension_level=10, game_version='v0.111.0')
    rm.debug_enter_combat(sts2_rs.state_from_dict(wire), 'monster')
    rm.set_record_combat_log(True)
    cs = rm.combat_state()
    before = preview.board(cs, cs.legal_actions())
    rm.take_action({'action': 'end_turn'})
    cs = rm.combat_state()
    after = preview.board(cs, cs.legal_actions())
    events = rm.combat_log()
    assert '上回合:' not in before.page.text('第1回合', opening=True)
    pending: dict[int, str] = {}
    observe_events(preview.public, before, after, events, pending, new_turn=True)
    assert after.page.hp_lost == 70 - after.view['player']['hp'] > 0
    assert after.page.last_moves and not pending
    opening, result = (after.page.text('第2回合', opening=opening) for opening in (True, False))
    assert f'第2回合|本场已掉{after.page.hp_lost}血' in opening
    assert '上回合:' in opening and '上回合:' in result
    assert opening.split('\n', 1)[1].split('\n抽牌堆（')[0] == result.split('\n牌堆:')[0]
    extra = preview.board(cs, cs.legal_actions())
    observe_events(preview.public, after, extra, [], pending, new_turn=True)
    assert extra.page.hp_lost == after.page.hp_lost and not extra.page.last_moves


def test_hologram_merges_discard_options_and_renumbers_hand() -> None:
    from scripts.combat_harness_audit import Case, Coverage, prepared

    case = Case(prepared('HOLOGRAM', 'Defect', False), 'Defect', Coverage())
    before = case.board()
    assert '充能球 1/3（先生成的先激发）: 1.闪电（被动3／激发8）' in before.page.text('第1回合', opening=True)
    result, step = case.invoke(before, '出牌', 1)
    assert result.reason == '需要选择'
    assert any(len(group) > 1 for group in step.after.choice_groups)
    option = next(i for i, group in enumerate(step.after.choice_groups, 1) if len(group) > 1)
    assert '×2' in step.after.page.options[option] and '1费' in step.after.page.options[option]
    picked, follow = case.invoke(step.after, '选择', {'选项': [option]})
    assert picked.reason == '执行完' and not follow.after.choice_kind
    assert len(follow.after.page.hand_ids) == len(step.after.page.hand_ids) + 1
    assert f'{len(follow.after.page.hand)}. ' in picked.state


def test_missing_target_lists_legal_enemies_without_annotating_all_cards() -> None:
    from scripts.combat_harness_audit import Case, Coverage, prepared
    from scripts.combat_turn_preview import batch_result, face

    case = Case(prepared('STRIKE_IRONCLAD', 'Ironclad', False, focus=True), 'Ironclad', Coverage())
    before = case.board()
    assert before.page.hand[0] == '打击（1费）造成6点伤害。'

    def unexpected(_: tuple):
        pytest.fail('缺目标时不应执行')

    result = batch_result(case.view.public, before, '出牌', [1], unexpected)
    assert result.reason == '第1项不合法：需要指定目标（可选：敌1、敌2、敌3）'
    assert result.rest == [1]
    assert face(before.view['hand'][0], before.slots, targets=['敌2'], subset=True).endswith('｜可选目标: 敌2')


def test_result_does_not_repeat_drawn_or_generated_card_faces() -> None:
    from scripts.combat_harness_audit import Case, Coverage, fixture, prepared

    case = Case(fixture('Ironclad', monsters=['LeafSlimeM'], moves=['SLIME']), 'Ironclad', Coverage())
    result, _ = case.invoke(case.board(), '结束回合', {})
    assert any('2张黏液加入你的弃牌堆' in line for line in result.enemy_moves)
    assert not any('消耗' in line for line in result.enemy_moves)
    case = Case(prepared('POMMEL_STRIKE', 'Ironclad', False), 'Ironclad', Coverage())
    result, _ = case.invoke(case.board(), '出牌', [1, 1])
    assert '抽到 ' in result.summaries[0] and '费' not in result.summaries[0]


@pytest.mark.parametrize('kind', ['card_select', 'exhaust_pile'])
def test_injected_choice_menu(kind: str) -> None:
    from scripts.combat_harness_audit import Coverage, injected_choice_audit

    injected_choice_audit(Coverage(), kind)


def test_live_route_only_on_opening_page() -> None:
    from scripts.combat_turn_preview import route_example

    rendered = route_example(Dialogue(DEFAULT_TOKENIZER))
    assert '计划路线: [战(1,1)]→战(0,2)' in rendered
    preview, wire = scene()
    page = board(preview, wire).page
    assert '计划路线:' not in page.text('第1回合', opening=True)
    page.route = '战(1,1)→[精(0,2)]→火→首领(3,16)'
    assert page.text('第2回合', opening=True).splitlines()[1] == '计划路线: ' + page.route
    assert '计划路线:' not in page.text('第2回合')


def test_qwen27b_native_tool_parameters_and_return() -> None:
    preview, wire = scene()
    d = Dialogue('models/Qwen3.8-27B')
    page = board(preview, wire).page
    d.prepare(page, '第1回合', 1)
    d.exchange(1, '出牌', {'序列': [[1, 2]]}, '停在: 执行完')
    d.prepare(page, '第1回合', 1)
    rendered = d.render_text(d.history)
    assert '<function=出牌>' in rendered and '<parameter=序列>' in rendered
    assert '<tool_response>' in rendered and '每次只调用一个工具' in rendered
    assert 'You may call one or more functions' not in rendered


def test_native_chat_template_and_round_isolation() -> None:
    preview, wire = scene()
    state = board(preview, wire)
    d = Dialogue(DEFAULT_TOKENIZER)
    first, base, added = d.prepare(state.page, '第1回合', 1)
    assert base == len(d.stable) and added > 0
    assert first and first['role'] == 'user'
    assert '金币' not in first['content'] and '抽牌堆（无序，' in first['content']
    assert '丢药' not in {t['function']['name'] for t in TOOLS}
    payload = '结果:\n1. 2号 防御：玩家获得5格挡\n停在: 执行完\n' + state.page.text('第1回合')
    call, reply, count = d.exchange(1, '出牌', {'序列': [2]}, payload)
    formatted = d.render_text(d.history, prompt=True)
    assert 'Call only one function at a time' in formatted and 'You may call one or more functions' not in formatted
    assert '<tools>' in formatted and '<tool_call>\n{"name": "出牌", "arguments": {"序列":[2]}}' in formatted
    assert '<tool_response>' in formatted and formatted.endswith('<|im_start|>assistant\n')
    assert call['tool_calls'][0] == tool_call('出牌', {'序列': [2]}, reply['tool_call_id'])
    assert reply['content'] == payload and '<tool_response>\n结果:' in formatted and count > 0 and d.definition_tokens() > 0
    second, prefix, _ = d.prepare(state.page, '第1回合', 1)
    assert second is None and prefix == base and d.history[-1] == reply
    for _ in range(d.requests, MAX_CALLS_PER_TURN):
        d.prepare(state.page, '第1回合', 1)
    with pytest.raises(RuntimeError, match='超过12次工具调用，终止战斗'):
        d.prepare(state.page, '第1回合', 1)
    anchor, prefix, _ = d.prepare(state.page, '第1回合（额外）', 2)
    assert anchor and d.history == [{'role': 'system', 'content': SYSTEM}, anchor]
    assert d.requests == 1 and prefix == base
    assert '第1回合（额外）|本场已掉0血' in anchor['content'] and '结果:' not in anchor['content']
    assert '抽牌堆（无序，' in anchor['content'] and '牌堆: 抽牌' not in anchor['content']
