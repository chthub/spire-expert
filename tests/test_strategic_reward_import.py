"""隔离Rust公开奖励导入与概率只读回归。"""
import pytest
import sts2_rs


def manager():
    rm=sts2_rs.RunManager(string_seed='VR0JD11AVL',character='Defect',ascension_level=10,neow_start=False,game_version='v0.111.0',mode='agent',player_choices=True)
    if not hasattr(rm,'debug_restore_reward_menu'):
        pytest.skip('此回归要求隔离native-public-import-v5模块')
    return rm


def test_restore_generated_reward_slots_and_claim():
    rm=manager()
    original=rm.master_deck_detailed()[0]
    card=original if isinstance(original,dict) else {'id':original[0],'upgraded':original[1]}
    rm.debug_restore_reward_menu([None,{'kind':'PotionReward','id':'BLOCK_POTION'},{'kind':'CardReward','cards':[card]}])
    assert [row['slot'] for row in rm.reward_menu()]==[1,2]
    before=len(rm.master_deck_detailed())
    action={'action':'claim_reward','slot':2,'idx':0}
    assert action in rm.available_actions()
    rm.take_action(action)
    assert len(rm.master_deck_detailed())==before+1
    assert [row['slot'] for row in rm.reward_menu()]==[1]


def test_potion_probability_getter_is_read_only():
    rm=manager()
    rm.debug_restore_potion_reward_odds(0.8)
    before=(rm.rng_counters(),rm.current_hp,rm.gold,rm.master_deck_detailed(),rm.potions)
    for _ in range(10):
        odds,normal,elite=rm.potion_reward_odds
        assert odds==pytest.approx(0.8)
        assert not normal and not elite
    assert before==(rm.rng_counters(),rm.current_hp,rm.gold,rm.master_deck_detailed(),rm.potions)
    rm.debug_set_loadout(relics=['WHITE_BEAST_STATUE'])
    assert rm.potion_reward_odds[1:]==(True,True)
