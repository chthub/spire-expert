"""训练／验证分池与永久留出回归。"""
from collections import Counter

from rl.combat.encounters import database
from rl.combat.rl_pool_report import map_catalog
from rl.combat.rl_pools import (
    CATEGORIES,
    WORLD_SKIP,
    allocate_worlds,
    panel_provenance,
    run_id,
    safe,
    take_validation,
    train_manifest,
    validation_order,
)


def entry(seed, fight=0, asc=0, encounter='TUNNELERWEAK'):
    return {'key': f'{seed}-{fight}-{asc}', 'run_seed': seed, 'character': 'Defect',
            'encounter': encounter, 'ascension': asc, 'kind': '原采集'}


def test_holdout_is_by_entire_run_and_allows_sft_for_training():
    materials = [entry(1), entry(200), entry(233), entry(233, 4, 5), entry(233, 2, 10, 'TUNNELERNORMAL')]
    assert safe(materials, {('Defect', 200)}) == materials[2:]
    val = {'permanent_holdout_runs': [['Defect', 233]], 'entries': [materials[2]]}
    got = train_manifest(materials, val)
    assert got['entries'] == [materials[1]]
    assert got['excluded_validation_entries'] == 3
    assert len(panel_provenance()[0]) == 35


def test_validation_has_distinct_map_entries_and_worlds():
    materials = [entry(210), entry(210, 2, 5), entry(211, 4, 10), entry(212, 0, 0, 'TUNNELERNORMAL')]
    ordered = validation_order(materials)
    selected = take_validation(ordered, {e['key']: e for e in materials})
    assert len(selected) == 2 and len({run_id(e) for e in selected}) == 2
    assert {e['encounter'] for e in selected} == {'TUNNELERWEAK'}
    v = allocate_worlds(selected)
    assert v == allocate_worlds(selected)
    seeds = {w for e in v for w in e['worlds']}
    assert len(seeds) == 4 and not seeds & WORLD_SKIP


def test_authentic_map_catalog():
    db = database()
    assert len(db) == 90
    counts = Counter(x['category'] for x in db.values())
    assert [counts[k] for k in CATEGORIES] == [15, 41, 12, 12]
    rendered = '\n'.join(map_catalog(db))
    assert '地道虫' in rendered and '地道组合' not in rendered and '历战假人' not in rendered
