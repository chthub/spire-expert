from pathlib import Path

import pytest
import sts2_rs as rs

from harness.combat import Combat, enter
from harness.tools import dispatch
from scripts.combat_decision_trace import configure, read_entries
from scripts.combat_harness_audit import Case, Coverage, fixture, prepared
from sim.combat_encyclopedia import entries
from sim.combat_preview_faces import PLACEHOLDER, calculation_rows


@pytest.mark.parametrize(('relic', 'expected'), [(None, 148), ('BOWLER_HAT', 154), ('ECTOPLASM', 123), ('DRAGON_FRUIT', 148)])
def test_hand_of_greed_credits_immediately(relic, expected):
    d = rs.state_to_dict(prepared('HAND_OF_GREED', 'Ironclad', True))
    d['player']['gold'] = 123
    d['player']['relics'] = [{'id': relic}] if relic else []
    d['encounter'][0]['hp'] = 1
    seen = []
    for trace in (False, True):
        case = Case(rs.state_from_dict(d), 'Ironclad', Coverage(), trace=trace)
        board = case.board()
        opening = board.page.text('第1回合', opening=True)
        assert opening.splitlines()[opening[:opening.index('金币:')].count('\n') - 1].startswith('药水')
        assert '\n金币: 123\n' in opening
        result, step = case.invoke(board, '出牌', [1, 1])
        assert '金币:' not in result.text() and case.rm.gold == expected
        if trace and expected != 123:
            assert f'敌1阵亡 → 金币123→{expected}' in result.summaries[0]
        if relic == 'DRAGON_FRUIT':
            assert step.after.raw['player']['max_hp'] == d['player']['max_hp'] + 1
        seen.append((step.after.raw, case.rm.available_actions(),
                     [{k: v for k, v in e.items() if k != 'trigger_source'} for e in case.rm.combat_log()]))
    assert seen[0] == seen[1]


@pytest.mark.parametrize(('gold', 'expected'), [(0, 0), (7, 0), (123, 103)])
def test_gremlin_merc_takes_only_available_gold(gold, expected):
    d = rs.state_to_dict(fixture('Ironclad', encounter='GREMLIN_MERC_NORMAL'))
    d['player']['gold'] = gold
    case = Case(rs.state_from_dict(d), 'Ironclad', Coverage())
    board = case.board()
    assert '偷至多20金币' in board.page.enemies[1]
    result, _ = case.invoke(board, '结束回合', {})
    assert case.rm.gold == expected
    assert (f'金币{gold}→{expected}' in result.enemy_moves[0]) == bool(gold)
    assert '【醒来】后的下一次行动' in next(e.text() for e in entries() if e.name == '拿来' and '地精佣兵' in e.category)


def test_gremlin_gold_goes_to_reward_on_carrier_death():
    d = rs.state_to_dict(prepared('BASH', 'Ironclad', False))
    merc = rs.state_to_dict(fixture('Ironclad', encounter='GREMLIN_MERC_NORMAL'))['encounter'][0]
    d['encounter'] = [{**merc, 'hp': 1}]
    d['encounter'][0]['powers'][1]['counter'] = 20
    d['player']['gold'] = 103
    case = Case(rs.state_from_dict(d), 'Ironclad', Coverage())
    _, step = case.invoke(case.board(), '出牌', [1, 1])
    fat = next(i for i, e in enumerate(step.after.raw['encounter']) if e['kind'] == 'FatGremlin')
    assert '携带20赃款' in step.after.page.enemies[step.after.slots[fat]]
    raw = step.after.raw
    raw['encounter'][fat]['hp'] = 1
    raw['player']['energy'] = 5
    b = Case(rs.state_from_dict(raw), 'Ironclad', Coverage())
    board = b.board()
    slot = next(i for i, x in board.page.enemies.items() if x.startswith('胖地精'))
    strike = next(i for i, c in enumerate(board.raw['deck']['hand'], 1) if c['id'] == 'STRIKE_IRONCLAD')
    result, _ = b.invoke(board, '出牌', [strike, slot])
    assert '盗窃：20金币加入战后奖励' in result.summaries[0]
    assert b.rm.gold == 103


@pytest.mark.parametrize(('gold', 'relic', 'card', 'expected'), [(3, 'SEAL_OF_GOLD', 'BASH', '黄金印：金币3→0，你获得1能量'),
                                                                (2, 'SEAL_OF_GOLD', 'BASH', ''),
                                                                (7, None, 'DEBT', '债务：金币7→0')])
def test_gold_turn_boundaries(gold, relic, card, expected):
    d = rs.state_to_dict(prepared(card, 'Ironclad', False))
    d['player']['gold'] = gold
    d['player']['relics'] = [{'id': relic}] if relic else []
    case = Case(rs.state_from_dict(d), 'Ironclad', Coverage())
    result, _ = case.invoke(case.board(), '结束回合', {})
    if expected:
        lines = result.turn_start if relic else result.summaries
        assert any(expected in line for line in lines)
    else:
        assert case.rm.gold == gold and '黄金印：' not in result.text()


def test_real_914_calculations_and_affix():
    configure()
    key = 'A_Necrobinder_02_13'
    row, _ = read_entries(Path('data/combat_prior/entries'), [key])[key]
    game = Combat(enter(row, 914), row)
    dispatch(game, '出牌', {'序列': [2, 3, 1]})
    result, stop, _ = dispatch(game, '出牌', {'序列': [3], '结束回合': True})
    assert stop == '新回合开始' and '手牌:' not in result
    text = game.board.page.text(game.label(), opening=True)
    assert '榨取（3费）奥斯提造成35点伤害（基础25，每有另一张奥斯提攻击牌+5）' in text
    assert '出击（1费）奥斯提造成8点伤害（基础6，奥斯提当前生命+2）' in text
    assert '完美契合' in text and not PLACEHOLDER.search(text)


@pytest.mark.parametrize('ident', sorted(calculation_rows()))
def test_counted_card_does_not_lose_printed_increment(ident):
    row = calculation_rows()[ident]
    role = {'ironclad': 'Ironclad', 'silent': 'Silent', 'necrobinder': 'Necrobinder', 'regent': 'Regent',
            'defect': 'Defect'}.get(row['character'], 'Ironclad')
    upgrades = (False, True) if row.get('upgrade') or row.get('upgraded_cost') is not None else (False,)
    for upgraded in upgrades:
        case = Case(prepared(ident, role, upgraded, focus=True), role, Coverage())
        board = case.board()
        line = board.page.hand[0]
        assert not PLACEHOLDER.search(line)
        printed = (row.get('vars_upgraded') if upgraded else None) or row.get('vars') or {}
        if isinstance(printed.get('CalculationBase'), int) and printed['CalculationBase'] > 0 and ident != 'NORMALITY':
            assert str(printed['CalculationBase']) in line, (ident, line)
        if ident == 'SQUEEZE':
            assert f"每有另一张奥斯提攻击牌+{printed['ExtraDamage']}" in line


def test_real_914_sandpit_death_ledger():
    configure()
    key = 'A_Necrobinder_02_13'
    row, _ = read_entries(Path('data/combat_prior/entries'), [key])[key]
    game = Combat(enter(row, 914), row)
    for sequence, end in [([2, 3, 1], False), ([3], True), ([4, 5, 6], False), ([4], True), ([1], False),
                          ([2], False), ([6, 4], True), ([5], True), ([1, 4], False), ([3], True),
                          ([1], False), ([5, 3], False), ([4, 5, 2], True)]:
        text, _, _ = dispatch(game, '出牌', {'序列': sequence, '结束回合': end})
    assert '沙坑计数1→0' in text and '→ 触发 沙坑：计数归零，你被直接击杀' in text
    out = game.outcome()
    assert (out['hp_start'], out['hp_end'], out['enemy_loss'], out['negative_unlogged_delta']) == (59, 0, 28, 0)
    assert out['non_damage_deaths'] == [{'cause': 'SANDPIT', 'source': 'TheInsatiable', 'hp_before': 31}]


def test_encyclopedia_has_no_internal_markers():
    markers = [(entry.name, PLACEHOLDER.findall(entry.text())) for entry in entries() if PLACEHOLDER.search(entry.text())]
    assert markers == []


@pytest.mark.parametrize(('power', 'kind', 'move', 'count', 'expected', 'trigger'), [
    ('THE_BOMB', 'LEAF_SLIME_S', None, 1, '炸弹计数1→0', '敌1掉8血'),
    ('ASLEEP', 'LAGAVULIN_MATRIARCH', None, 1, '沉睡计数1→0', '计数归零，结束沉睡'),
    ('SLUMBER', 'SLUMBERING_BEETLE', None, 1, '熟睡计数1→0', '计数归零，苏醒'),
    ('HATCH', 'TOUGH_EGG', 'HATCH_MOVE', 1, '孵化计数1→0', '敌1 孵化：'),
    ('ESCAPE_ARTIST', 'THIEVING_HOPPER', None, 2, '逃脱大师计数2→1', '敌1 偷盗：'),
    ('BATTLEWORN_DUMMY_TIME_LIMIT', 'LEAF_SLIME_S', None, 1, '时间限制计数1→0', '计数归零，敌人离场'),
    ('FLUTTER', 'THIEVING_HOPPER', None, 1, '振翅计数1→0', '计数归零，敌人被眩晕'),
])
def test_countdowns_render_changes(power, kind, move, count, expected, trigger):
    d = rs.state_to_dict(fixture('Ironclad', monsters=[kind], moves=[move]))
    amount = {'name': power, 'amount': count, 'counter': 8}
    owner = d['player'] if power == 'THE_BOMB' else d['encounter'][0]
    owner['powers'] = [amount]
    case = Case(rs.state_from_dict(d), 'Ironclad', Coverage())
    board = case.board()
    if power == 'FLUTTER':
        number = next(i for i, c in enumerate(board.raw['deck']['hand'], 1) if c['id'] == 'STRIKE_IRONCLAD')
        result, _ = case.invoke(board, '出牌', [number, 1])
    else:
        result, _ = case.invoke(board, '结束回合', {})
    text = result.text().partition('停在:')[0]
    assert expected in text and trigger in text


def test_sandpit_ticks_and_directly_kills_without_damage():
    d = rs.state_to_dict(prepared('FRANTIC_ESCAPE', 'Ironclad', False))
    boss = rs.state_to_dict(fixture('Ironclad', encounter='THE_INSATIABLE_BOSS'))['encounter'][0]
    d['encounter'] = [{**boss, 'powers': [{'name': 'SANDPIT', 'amount': 1}]}]
    case = Case(rs.state_from_dict(d), 'Ironclad', Coverage())
    before = case.board()
    shown = before.page.text('第1回合', opening=True).splitlines()
    i = next(i for i, line in enumerate(shown) if line.startswith('敌方攻击合计:'))
    assert shown[i + 1].startswith('倒计时: 敌1 沙坑1（')
    assert '减到0时它会立即吞下并强制击杀你' in shown[i + 1]
    act, played = case.invoke(before, '出牌', 1)
    assert '沙坑计数1→2' in act.text()
    act, ticked = case.invoke(played.after, '结束回合', {})
    assert '沙坑计数2→1' in act.text()
    act, killed = case.invoke(ticked.after, '结束回合', {})
    assert '沙坑计数1→0' in act.text()
    assert '→ 触发 沙坑：计数归零，你被直接击杀' in act.text()
    event = next(e for e in killed.events if e['kind'] == 'execution')
    assert event['hp_before'] > 0 and event['power'] == 'SANDPIT'
    assert killed.after.raw['player']['hp'] == 0
