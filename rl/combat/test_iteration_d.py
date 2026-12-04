"""纠偏标注的首动作、用药丢弃和入场配额。"""
from collections import Counter
from types import SimpleNamespace

import pytest

from rl.combat import iteration_d as d
from rl.combat.iteration_d_report import ORDER, diagnostics
from rl.combat.iteration_plan import slots
from rl.combat.iteration_round2_report import comparisons, potion_report
from scripts.combat_turn_preview import Board, Page


def test_teacher_active_and_automatic_potions_drop_whole_turn(monkeypatch):
    original = SimpleNamespace(segment=4, ledger=[])
    for action, kind in (('potion', 'used'), ('end_turn', 'automatic')):
        combat = SimpleNamespace(ledger=[], board=SimpleNamespace(choice_groups=()))

        def advance(_, direct=None, *, game=combat, mode=kind, played=action):
            game.ledger.append({'potions': [{'mode': mode}]})
            return SimpleNamespace(key=(played,))

        combat.advance = advance
        monkeypatch.setattr(d, 'clone', lambda _, game=combat: game)
        reason, first, row, n = d.demonstration(original, SimpleNamespace(step=None), 'demo')
        assert (reason, first, row, n) == ('用药', (action,), None, 0)
        assert original.ledger == []


def test_teacher_executes_public_representative_of_grouped_choice(monkeypatch):
    page = Page('', {}, {}, [], {}, ('选择一张牌',))
    board = Board(page, {}, {}, {}, (0, 3), 'discard', {('choose', (0,)), ('choose', (3,)), ('choose', (5,))},
                  False, ((0,), (3, 5)))
    original_pick = SimpleNamespace(key=('choose', (5,)), before=board)
    picked_game = SimpleNamespace(advance=lambda key, direct: original_pick)
    monkeypatch.setattr(d, 'clone', lambda _: picked_game)
    game = SimpleNamespace(board=board, advance=lambda key: key)
    assert d.teacher_advance(game, SimpleNamespace(step=None)) == ('choose', (3,))


def test_bad_teacher_turn_drops_and_model_replay_continues(tmp_path, monkeypatch):
    path = tmp_path / 'sample/metrics/fight.json'
    path.parent.mkdir(parents=True)
    traces = tmp_path / 'sample/traces'
    traces.mkdir()
    (traces / 'fight.jsonl.gz').touch()
    out = tmp_path / 'labels'
    out.mkdir()
    end = {'outcome': 'win'}
    d.store(path, {'job': {'id': 'fight', 'category': '精英'}, 'result': end})
    game = SimpleNamespace(segment=1, label=lambda: '', outcome=lambda: end,
                           board=SimpleNamespace(page=SimpleNamespace(text=lambda *a, **kw: '开场')))
    rows = [{'segment': i, 'messages': [{}, {'content': '开场'}]} for i in (1, 2)]
    monkeypatch.setattr(d, 'enter', lambda _: game)
    monkeypatch.setattr(d, 'requests', lambda _: rows)
    monkeypatch.setattr(d, 'CombatTeacher', lambda **_: SimpleNamespace(agent=None))

    def demonstrate(g, teacher, ident):
        if g.segment == 1:
            raise d.TurnValidationError('结算不符', '示例', ('play', 0, 0))
        return '入训', ('end_turn',), {'id': ident}, 12

    def replay(g, request):
        g.segment += 1
        return [('end_turn',)]

    monkeypatch.setattr(d, 'demonstration', demonstrate)
    monkeypatch.setattr(d, 'replay_call', replay)
    assert d.label_fight(path, out) == (12, 2, Counter({'结算不符': 1}), None)
    saved = d.load(out / path.name)
    assert len(saved['rows']) == 1 and saved['rows'][0]['id'].endswith('/2')
    assert saved['turns'][0]['status'] == '校验失败：结算不符' and saved['turns'][0]['tokens'] == 0
    assert saved['turns'][0]['model'] == ['end_turn']


def test_model_replay_only_ignores_object_key_order(monkeypatch):
    reply = '结果:\n未执行: [{"目标":2,"药水":3}]\n血量: 10'
    row = {'number': 8, 'call': ['药水', {'药水': 3, '目标': 2}], 'stop': '下一项不合法', 'applied': [],
           'return': '结果:\n未执行: [{"药水":3,"目标":2}]\n血量: 10'}
    monkeypatch.setattr(d, 'dispatch', lambda *a: (reply, '下一项不合法', []))
    assert d.replay_call(None, row) == []
    with pytest.raises(d.FightDataError) as error:
        d.replay_call(None, row | {'return': row['return'].replace('血量: 10', '血量: 9')})
    assert error.value.reason == '模型重放返回不符'


def test_fight_discard_has_no_supervision(tmp_path, monkeypatch):
    def bad(*_):
        raise d.FightDataError('模型重放停点不符', '第 8 次调用')

    monkeypatch.setattr(d, 'label_fight_checked', bad)
    path = tmp_path / 'fight.json'
    assert d.label_fight(path, tmp_path) == (0, 0, Counter(), '模型重放停点不符')
    data = d.load(path)
    assert data['rows'] == data['turns'] == []
    assert data['discard'] == '模型重放停点不符'


def test_failure_cap_and_resume_keeps_existing_files(tmp_path, monkeypatch):
    wave = tmp_path / 'wave-001'
    for name in ('labels', 'sample/metrics'):
        (wave / name).mkdir(parents=True)
    (wave / 'sample/metrics/one.json').touch()
    d.store(wave / 'sample/batch.json', {'jobs': 1})
    path = wave / 'labels/one.json'
    d.store(path, {'turns': [{'tokens': 1, 'status': '入训'}], 'rows': []})
    before = path.stat().st_mtime_ns
    monkeypatch.setattr(d, 'ProcessPoolExecutor', None)
    d.label(wave, 1)
    assert path.stat().st_mtime_ns == before
    assert d.load(wave / 'label-timing.json')['reused_fights'] == 1
    d.check_failure_rate(20, Counter({'停点不符': 1}), final=True)
    with pytest.raises(RuntimeError, match='超过 5%'):
        d.check_failure_rate(20, Counter({'停点不符': 2}), final=True)
    with pytest.raises(RuntimeError, match='超过 5%'):
        d.check_failure_rate(100, Counter({'停点不符': 6}))


def test_forecast_quotas_and_budget():
    names = [src for src, _ in slots(400)]
    assert (names.count('train'), names.count('A'), names.count('event')) == (280, 100, 20)
    assert [d.budget({'category': c}) for c in d.NAMES] == [1000, 1000, 1000, 4000, 1000]
    assert d.key(['choose', [1, 2]]) == ('choose', (1, 2))


def test_five_way_diagnostics():
    base = {'id': 'a', 'category': '首领', 'role': '储君', 'act': 1, 'net': -4, 'cost': 12, 'adjusted': -16,
            'reward_net': -16, 'used': [], 'held': True, 'damage': 7, 'legal': 3, 'requests': 4,
            'first_match': True, 'potions_at_death': 1, 'outcome': 'loss'}
    rows = [base | {'policy': name} for name in ORDER]
    assert any(line.startswith('| 全体 | 试验 D |') for line in comparisons(rows, ORDER))
    assert '试验 D瓶数' in '\n'.join(potion_report(rows, ORDER))
    text = '\n'.join(diagnostics(rows, {category: {} for category in d.NAMES}))
    assert '| 首领 | 试验 D | 1/1（100.0%） | 1/1（100.0%） |' in text
