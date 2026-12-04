from scripts.teacher_potion_audit import config
from scripts.teacher_potion_followup import (
    combat_stats,
    course_compare,
    pct7,
    replication_keys,
    valid_uses,
)


def test_fight_distribution_signed_net_loss_and_missing_uses():
    def fight(hp, dead=False, uses=0):
        return {'room': 'monster', 'hp': hp, 'entry_hp': 10, 'dead': dead, 'uses': [{}] * uses}

    complete = {'potions': {'used': 1}, 'fights': [fight(15, uses=1), fight(10)]}
    incomplete = {'potions': {'used': 1}, 'fights': [fight(0, dead=True)]}
    assert valid_uses(complete) and not valid_uses(incomplete)
    z = combat_stats([complete, incomplete])['monster']
    assert z['loss'] == [-5, -4, -2.5, 0, 5, 8, 10]
    assert (z['dead'], z['zero_loss'], z['net_heal']) == (1, 1, 1)
    assert (z['potion_fights'], z['potion_total'], z['mean_potions']) == (2, 1, 0.5)
    assert pct7([4]) == [4] * 7


def test_paired_keys_are_separate_by_difficulty():
    data = {('base', 'Ironclad', 5, 20): {'floor': 8, 'won': False},
            ('base', 'Ironclad', 10, 20): {'floor': 44, 'won': True},
            ('net-hold8', 'Ironclad', 5, 20): {'floor': 45, 'won': True}}
    result = course_compare(data, 'net-hold8', (5, 10), 20, 20)
    assert result['pairs'] == 1 and result['flip'] == [1, 0]
    assert result['paired_floors'] == [37, None]
    assert len(set(replication_keys())) == 1800


def test_combined_arm_only_changes_leaf_weight_and_rollout_net():
    held = config('net-hold8', 'Ironclad')
    combined = config('net-hold8+w20', 'Ironclad')
    assert combined == held | {'STS2_RUNAI_POTION_WEIGHT': '20'}
