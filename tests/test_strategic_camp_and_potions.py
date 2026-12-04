"""篝火目标资格/数量与新药水奖励停点。"""
import pytest

from sim.strategic_tool_game import StrategicToolGame, Surface
from sim.strategic_tools import CHOICE, FINISHED, INVALID, dispatch


class Camp(StrategicToolGame):
    def __init__(self, option, roots=(), count=0, repeat=False, names=None):
        super().__init__()
        self.option=option
        self.names=names or ['打击+','防御','进阶之灾']
        self.roots=roots
        self.count=count
        self.repeat=repeat
        self.started=False
        self.picks=[]
        self.done=False

    def surface(self):
        names=self.names
        if self.done:
            return Surface('map_choice',1,{},[],[],deck_size=3,deck_names=names)
        if not self.started:
            return Surface('rest_site',0,{},[{'action':'rest_option','idx':0}],[self.option],deck_size=3,deck_names=names,upgrade_roots=[1])
        return Surface('selection',0,{},[{'action':'remove_deck_card','idx':i} for i in self.roots],[],target_roots=[(i,) for i in self.roots],deck_size=3,deck_names=names)

    def submit(self, action):
        if action['action']=='rest_option':
            self.started=True
            if not self.count:
                self.done=not self.repeat
                self.started=False
        else:
            root=action['_root_deck_index']
            assert root in self.roots and root not in self.picks
            self.picks.append(root)
            if len(self.picks)==self.count:
                self.done=True
        step=self.native_step
        self.native_step+=1
        return [step]


@pytest.mark.parametrize('option',['休息','克隆','挖掘','锻炼','孵化','添火'])
def test_targetless_camp_options(option):
    game=Camp(option)
    assert dispatch(game,'篝火',{'序列':[1]}).reason!=INVALID
    assert game.picks==[] and game.native_step==1


def test_cooking_two_removable_cards_in_one_call_including_upgraded():
    game=Camp('烹饪',(0,1),2)
    result=dispatch(game,'篝火',{'序列':[[1,'打击+','防御']]})
    assert result.reason!=INVALID
    assert game.picks==[0,1] and game.native_step==3


def test_smith_uses_actual_upgrade_candidates_and_number():
    game=Camp('锻造',(1,),1)
    dispatch(game,'篝火',{'序列':[[1,'防御']]})
    assert game.picks==[1]


def test_smith_count_two_uses_two_engine_targets():
    game=Camp('锻造',(0,1),2,names=['打击','防御','进阶之灾'])
    dispatch(game,'篝火',{'序列':[[1,'打击','防御']]})
    assert game.picks==[0,1] and game.native_step==3


def test_cooking_does_not_allow_unremovable_card():
    game=Camp('烹饪',(0,1),2)
    result=dispatch(game,'篝火',{'序列':[[1,'进阶之灾','防御']]})
    assert not game.picks
    assert result.reason in {INVALID,'运行错误'}


def test_small_tent_rebinds_remaining_option_after_indices_change():
    class Tent(StrategicToolGame):
        def __init__(self):
            super().__init__()
            self.options=['休息','锻炼']
            self.chosen=[]

        def surface(self):
            return Surface('rest_site',0,{},[{'action':'rest_option','idx':i} for i in range(len(self.options))],list(self.options))

        def submit(self, action):
            self.chosen.append(self.options.pop(action['idx']))
            return [len(self.chosen)-1]

    game=Tent()
    result=dispatch(game,'篝火',{'序列':[1,2]})
    assert game.chosen==['休息','锻炼'] and result.reason==FINISHED


def test_mend_is_not_a_legal_single_player_option():
    game=Camp('休息')
    assert dispatch(game,'篝火',{'序列':[2]}).reason==INVALID


class PotionSource(StrategicToolGame):
    def __init__(self, phase):
        super().__init__()
        self.phase=phase
        self.open=False

    def surface(self):
        return Surface('rewards' if self.open else self.phase,0,{},[{'action':'shop_buy_relic','idx':0}],[],rewards=[{'slot':0,'kind':'potion'}] if self.open else [])

    def submit(self, action):
        self.open=True
        return [0]


@pytest.mark.parametrize('source,phase',[('大锅购买','shop'),('事件给多瓶','event'),('遗物给药','event'),('战后多瓶','rewards')])
def test_multiple_potions_are_a_choice_stop(source,phase):
    assert source
    game=PotionSource(phase)
    result=game.perform('购买',{'action':{'action':'shop_buy_relic','idx':0}})
    if phase!='rewards':
        assert result.reason==CHOICE
    assert result.result is not None
