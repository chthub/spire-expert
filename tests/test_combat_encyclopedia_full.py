"""百科招式、引用、实测问题和充能球的引擎回归。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import sts2_rs as rs

from scripts.replay_combat_encyclopedia import assess, blocks, target_names
from sim import combat_encyclopedia as book

FIXTURE = Path(__file__).parent / 'fixtures' / 'encyclopedia_queries.json'


def unmark(text: str) -> str:
    return text.replace('【', '').replace('】', '')


def test_living_fog_and_suggestions() -> None:
    enemy = blocks(book.encyclopedia('活雾'))[0]
    assert enemy[:2] == ('活雾', '敌人')
    assert '第1回合：【先进毒气】；之后循环：【膨胀】→【超级毒气爆炸】' in enemy[2]
    assert '膨胀：召唤1个【气态炸弹】' in enemy[2]
    move = blocks(book.encyclopedia('先进毒气'))[0]
    assert move[:2] == ('先进毒气', '招式·活雾')
    assert '对你造成8点伤害（进阶9–10：9），给予你1层【烟雾弥漫】' in move[2]
    assert '每回合最多打出1张技能牌' in move[2]
    bomb = blocks(book.encyclopedia('气态炸弹'))[0][2]
    for fragment in ('生命：进阶0–7 7；进阶8–10 8', '对你造成8点伤害（进阶9–10：9），然后自身死亡', '被动机制：'):
        assert fragment in bomb
    lines = book.encyclopedia('小雾').splitlines()
    assert lines[0] == '无完全匹配，相近条目：'
    assert 1 < len(lines) <= 6 and '活雾|敌人' in lines
    assert all(line.count('|') == 1 for line in lines[1:])
    assert book.encyclopedia('§🧿§') == '无匹配'


def test_enemy_and_move_references_and_coverage() -> None:
    names = {e.name for e in book.entries()}
    enemy_names = {e.name for e in book.entries() if e.category == '敌人'}
    data = book.enemy_data()
    for row in book.load('monsters'):
        known = data[row['id']]
        for move in row['moves'] or []:
            built = next(e for e in known['moves'] if e['id'] == move['id'])
            assert built['effect'], (row['id'], move['id'])
        for record in (known, *known['moves']):
            assert not set(record['references']) - names, (row['id'], record['references'])
            for name in record['references']:
                assert any(n == name for n, _, _ in blocks(book.encyclopedia(name))), (row['id'], name)
        for move in known['moves']:
            if '召唤' in move['effect'] and '个' in move['effect']:
                assert enemy_names.intersection(move['references']), (row['id'], move['id'])
            if move['index']:
                assert any(n == move['name'] and k == f'招式·{row["name"]["zhs"]}' and unmark(t) == move['effect']
                           for n, k, t in blocks(book.encyclopedia(move['name'])))


def test_all_round_page_intents() -> None:
    for label in ['攻击', '防御', '强化', '施加负面效果', '强力负面效果', '睡眠', '眩晕', '塞入状态牌',
                  '召唤', '治疗', '逃跑', '未知', '未知意图', '无', '攻击（伤害未知）', '濒死一击（伤害未知）']:
        assert any(n == label and k == '意图' and '敌人名' in t for n, k, t in blocks(book.encyclopedia(label)))


def test_real_trace_replay() -> None:
    data = json.loads(FIXTURE.read_text())
    assert {'小雾', '先进毒气', '闪电', '闪电充能球', '易伤', '黑暗仪式'} <= data['queries'].keys()
    assert data['queries'].keys() == data['expected'].keys()
    for query, expected in data['expected'].items():
        result = book.encyclopedia(query)
        assert assess(result, target_names(data, query))[0] == expected, query


def test_kin_priest_and_kin_follower() -> None:
    for name, fragment in [('脆弱法球', '给予你1层脆弱'), ('虚弱法球', '给予你1层虚弱'),
                           ('灵魂光束', '对你造成3点伤害3次'), ('黑暗仪式', '自身获得2层力量')]:
        assert any(n == name and k == '招式·同族神官' and fragment in unmark(t) for n, k, t in blocks(book.encyclopedia(name)))
    for move in book.enemy_data()['KIN_FOLLOWER']['moves']:
        assert move['index'] and not move['gaps'], move
        assert any(n == move['name'] and k == '招式·同族信徒' and unmark(t) == move['effect']
                   for n, k, t in blocks(book.encyclopedia(move['name'])))


def play(rm: rs.RunManager, card: str, target: int | None = None) -> None:
    raw = rs.state_to_dict(rm.combat_state())
    index = next(i for i, c in enumerate(raw['deck']['hand']) if c['id'].removesuffix('_CARD') == card)
    rm.take_action({'action': 'play_card', 'hand_idx': index, 'target_index': target})


def sandpit_case() -> rs.RunManager:
    state = rs.build_scenario_state(914, 'Necrobinder', ['DEFEND_NECROBINDER'] * 8, 500, 500, [],
                                    'THE_INSATIABLE_BOSS', game_version='v0.111.0')
    rm = rs.RunManager(character='Necrobinder', seed=914, game_version='v0.111.0')
    rm.debug_enter_combat(state, 'boss')
    rm.set_record_combat_log(True)
    return rm


def snapshot(rm: rs.RunManager) -> dict:
    return rs.state_to_dict(rm.combat_state())


def sandpit(raw: dict) -> int:
    return next((p['amount'] for p in raw['encounter'][0]['powers'] if p['name'] == 'SANDPIT'), 0)


def escapes(raw: dict, pile: str) -> dict[int, int]:
    return {c['stable_idx']: c['cost_override'] for c in raw['deck'][pile] if c['id'] == 'FRANTIC_ESCAPE'}


def test_insatiable_countdown_forces_death_before_attack() -> None:
    rm = sandpit_case()
    observed = []
    for _ in range(4):
        rm.take_action({'action': 'end_turn'})
        observed.append(sandpit(snapshot(rm)))
    assert observed == [4, 3, 2, 1]
    assert snapshot(rm)['player']['hp'] == 456
    play(rm, 'DEFEND_NECROBINDER')
    assert snapshot(rm)['player']['block'] == 5
    before = len(rm.combat_log())
    rm.take_action({'action': 'end_turn'})
    assert sandpit(snapshot(rm)) == snapshot(rm)['player']['hp'] == 0
    assert not any(e['kind'] == 'damage' for e in rm.combat_log()[before:])


def test_frantic_escape_piles_and_cost_of_each_copy() -> None:
    rm = sandpit_case()
    rm.take_action({'action': 'end_turn'})
    generated = [e['pile'] for e in rm.combat_log() if e['kind'] == 'card_generated' and e['card'] == 'FRANTIC_ESCAPE']
    assert generated == ['draw'] * 3 + ['discard'] * 3
    first = escapes(snapshot(rm), 'hand')
    played = next(iter(first))
    assert set(first.values()) == {1} and len(first) == 3
    play(rm, 'FRANTIC_ESCAPE')
    assert sandpit(snapshot(rm)) == 5
    assert escapes(snapshot(rm), 'discard_pile')[played] == 2
    assert escapes(snapshot(rm), 'hand') == {i: 1 for i in first if i != played}
    rm.take_action({'action': 'end_turn'})
    raw = snapshot(rm)
    assert sandpit(raw) == 4
    all_cards = {i: n for pile in ('draw_pile', 'discard_pile', 'hand') for i, n in escapes(raw, pile).items()}
    assert len(all_cards) == 6 and all_cards[played] == 2
    assert all(all_cards[i] == 1 for i in first if i != played)
    assert not escapes(raw, 'exhaust_pile')
    for _ in range(8):
        hand = snapshot(rm)['deck']['hand']
        index = next((i for i, c in enumerate(hand) if c['stable_idx'] == played), None)
        if index is not None:
            rm.take_action({'action': 'play_card', 'hand_idx': index, 'target_index': None})
            assert escapes(snapshot(rm), 'discard_pile')[played] == 3
            break
        if escapes(snapshot(rm), 'hand'):
            play(rm, 'FRANTIC_ESCAPE')
        rm.take_action({'action': 'end_turn'})
    else:
        pytest.fail('加费的同一张狂乱逃离未重新抽到')
    assert len([e for e in rm.combat_log() if e['kind'] == 'card_generated' and e['card'] == 'FRANTIC_ESCAPE']) == 6


def test_sandpit_queries_explain_player_consequences() -> None:
    for query, name, parts in [
        ('沙坑', '沙坑', ('敌方回合开始', '减1', '强制击杀', '格挡或生命')),
        ('将沙坑的计数', '沙坑', ('减到0', '强制击杀')),
        ('无厌沙虫', '无厌沙虫', ('被动机制：', '强制击杀', '计数加1')),
        ('液化地面', '液化地面', ('抽牌堆、3张加入弃牌堆，共6张', '不会再加入')),
        ('狂乱逃离', '狂乱逃离', ('计数加1', '其他同名牌不涨费', '回合结束时弃掉')),
        ('远离', '狂乱逃离', ('计数加1', '回合结束时弃掉')),
    ]:
        targets = [unmark(body) for title, _, body in blocks(book.encyclopedia(query)) if title == name]
        assert targets and all(part in targets[0] for part in parts), query


def orb_case(seed: int, card: str, focus: bool = True, *, lower_second: bool = False) -> rs.RunManager:
    deck = [card, 'DUALCAST', 'DEFEND_DEFECT'] + (['DEFRAGMENT'] if focus else [])
    state = rs.build_scenario_state(seed, 'Defect', deck, 500, 500, [], 'SLIMES_WEAK',
                                    monsters=['LIVING_FOG', 'LIVING_FOG'], game_version='v0.111.0')
    if lower_second:
        raw = rs.state_to_dict(state)
        raw['encounter'][1]['hp'] -= 1
        state = rs.state_from_dict(raw)
    rm = rs.RunManager(character='Defect', seed=seed, game_version='v0.111.0')
    rm.debug_enter_combat(state, 'monster')
    rm.set_record_combat_log(True)
    if focus:
        play(rm, 'DEFRAGMENT')
    play(rm, card, 0 if card == 'COLD_SNAP' else None)
    return rm


def hits(rm: rs.RunManager, offset: int) -> list[tuple[int, int]]:
    return [(e['receiver']['uid'], e['unblocked'] + e['blocked']) for e in rm.combat_log()[offset:]
            if e['kind'] == 'damage' and e['receiver']['kind'] == 'monster']


@pytest.mark.parametrize('focus', [False, True])
def test_lightning_samples_both_enemies_for_passive_and_each_evoke(focus: bool) -> None:
    passives, evokes = set(), set()
    two_targets_in_one_dualcast = False
    for seed in range(29, 49):
        rm = orb_case(seed, 'ZAP', focus)
        before = len(rm.combat_log())
        rm.take_action({'action': 'end_turn'})
        passive = hits(rm, before)
        assert len(passive) == 1 and passive[0][1] == 3 + focus
        passives.add(passive[0][0])
        before = len(rm.combat_log())
        play(rm, 'DUALCAST')
        evoke = hits(rm, before)
        assert len(evoke) == 2 and all(a == 8 + focus for _, a in evoke)
        evokes.update(t for t, _ in evoke)
        two_targets_in_one_dualcast |= evoke[0][0] != evoke[1][0]
    assert passives == evokes == {1, 2} and two_targets_in_one_dualcast


@pytest.mark.parametrize('focus', [False, True])
def test_glass_frost_dark_plasma_engine(focus: bool) -> None:
    for card in ['GLASSWORK', 'COLD_SNAP', 'DARKNESS', 'FUSION']:
        rm = orb_case(29, card, focus, lower_second=card == 'DARKNESS')
        before = len(rm.combat_log())
        raw = rs.state_to_dict(rm.combat_state())
        orb = raw['player']['orbs'][0]
        rm.take_action({'action': 'end_turn'})
        later = rs.state_to_dict(rm.combat_state())
        after = later['player']['orbs'][0]
        passive = hits(rm, before)
        before = len(rm.combat_log())
        play(rm, 'DUALCAST')
        final = rs.state_to_dict(rm.combat_state())
        evoke = hits(rm, before)
        if card == 'GLASSWORK':
            assert (orb['passive'], after['passive']) == (4 + focus, 3 + focus)
            assert sorted(passive) == [(1, 4 + focus), (2, 4 + focus)]
            assert sorted(evoke) == sorted([(1, 2 * (3 + focus)), (2, 2 * (3 + focus))] * 2)
        elif card == 'COLD_SNAP':
            assert (orb['passive'], orb['evoke']) == (2 + focus, 5 + focus)
            assert final['player']['block'] == 2 * (5 + focus)
            assert not passive and not evoke
            assert any(e['kind'] == 'block' and e['amount'] == 2 + focus for e in rm.combat_log()[:before])
        elif card == 'DARKNESS':
            # 黑暗牌本身先触发一次被动，因此新球已储存6＋(6＋集中)。
            assert orb['evoke'] == 12 + focus and after['evoke'] == 18 + 2 * focus
            target = later['encounter'][1]['uid']
            assert not passive and evoke == [(target, 18 + 2 * focus)] * 2
        else:
            assert (orb['passive'], orb['evoke']) == (1, 2)
            assert later['player']['energy'] == 4 and final['player']['energy'] == 7
            assert not passive and not evoke


def test_orb_and_power_category_first() -> None:
    for query, expected in [('闪电', ('闪电', '充能球')), ('闪电充能球', ('闪电', '充能球')), ('易伤', ('易伤', '能力与状态'))]:
        assert blocks(book.encyclopedia(query))[0][:2] == expected
    text = blocks(book.encyclopedia('闪电'))[0][2]
    assert all(s in text for s in ('回合结束', '随机选1名', '3点', '8点', '集中'))


def test_export_and_all_reference_links() -> None:
    from scripts.audit_encyclopedia_shells import shells
    from scripts.export_combat_encyclopedia import PATH, data_rows

    stored = [json.loads(line) for line in PATH.read_text().splitlines()]
    assert stored == json.loads(json.dumps(data_rows(), ensure_ascii=False))
    assert not shells(stored)
    entries = book.entries()
    names = {entry.name for entry in entries}
    linked = set()
    for entry in entries:
        text = entry.text().split('|', 2)[2]
        labels = re.findall(r'【([^】]+)】', text)
        assert len(labels) == len(set(labels))
        assert entry.name not in labels and set(labels) <= names
        linked.update(labels)
        body = unmark(text).replace('\n  ', '\n')
        expected = {m[0] for m in book.reference_pattern().finditer(body)} - {entry.name} - book.COMMON_WORDS
        assert expected <= set(labels), (entry.name, expected - set(labels))
    assert len(linked) > 300
    for name in linked:
        assert any(n == name for n, _, _ in blocks(book.encyclopedia(name))), name


def test_missing_tiers_are_accounted_for() -> None:
    for enemy in book.enemy_data().values():
        for move in enemy['moves']:
            assert move['observed_ascensions'] == list(range(11)) or move['evidence_exception'], move
            assert not re.search(r'攻击\d+|伤害\d+×', move['effect']), move
