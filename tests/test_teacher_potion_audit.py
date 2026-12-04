from __future__ import annotations

import json
from types import SimpleNamespace

from scripts.teacher_potion_audit import arm_stats, mcnemar, paired, rows, six, step


def test_paired_statistics():
    assert mcnemar(0, 0) == 1
    assert mcnemar(0, 5) == mcnemar(5, 0) == 0.0625
    assert paired([-2, 2]) == [0, 2]
    assert six([1, 3]) == [2, 1, 1.5, 2, 2.5, 3]
    assert six([]) == []


def test_root_replacement_uses_best_visited_legal_action():
    drink = {'action': 'drink_potion', 'potion_slot': 0, 'target_index': None}
    play = {'action': 'play', 'card_index': 0, 'target_index': None}
    end = {'action': 'end_turn'}
    unavailable = {'action': 'play', 'card_index': 1, 'target_index': None}
    executed = []
    state = SimpleNamespace(clone=lambda: object(), available_actions=lambda: [drink, play, end],
                            take_action=executed.append)
    search = {'actions': [{'action': a, 'q': q, 'visits': n} for a, q, n in
                          [(drink, 1.0, 10), (play, 0.8, 10), (end, 0.9, 0), (unavailable, 0.99, 10)]]}
    agent = SimpleNamespace(step=lambda _: {'action': drink, 'combat_search': search})
    _, record = step(agent, state, True)
    assert executed == [play]
    assert record is not None and record['action'] == play and record['deferred']


def test_inventory_coverage_and_incomplete_append(tmp_path):
    old = {'won': False, 'floor': 4, 'seconds': 1, 'potions': {'overflow': 1}, 'uses': [],
           'terminal': [], 'fights': [{'room': 'boss', 'belt': []}]}
    new = dict(old, usage_version=3, overflow_by_kind={'FIRE_POTION': 1}, discarded_by_kind={},
               acquired_by_kind={'FIRE_POTION': 1}, fights=[{'room': 'boss', 'belt': ['FIRE_POTION']}])
    path = tmp_path / 'batch.jsonl'
    path.write_text(json.dumps(old) + '\n' + json.dumps(new) + '\n{"unfinished":')
    stats = arm_stats(rows(path))
    assert (stats['n'], stats['tracked_runs'], stats['untyped_overflow']) == (2, 1, 1)
    assert (stats['bosses'], stats['empty']) == (2, 1)
    assert stats['occupancy']['FIRE_POTION']['fights_per_gain'] == 1
