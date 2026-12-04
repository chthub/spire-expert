"""共用状态拥有者：稳定引用、整字段对话与新信息停点。"""
from eval.compact_conversation import CompactRoomConversation, reconstruct_compact
from sim.strategic_tool_game import StrategicToolGame, Surface, information_changed
from sim.strategic_tools import FINISHED, INVALID, dispatch


class RemovalGame(StrategicToolGame):
    def __init__(self):
        super().__init__()
        self.deck=['甲','乙','丙']
        self.removed=[]
    def surface(self):
        actions=[{'action':'remove_deck_card','idx':index} for index in range(len(self.deck))]
        return Surface('selection',(0,(1,1)),{},actions,list(self.deck),target_roots=[(index,) for index in range(len(self.deck))],deck_size=len(self.deck))
    def submit(self,action):
        self.removed.append(self.deck.pop(action['idx']))
        self.native_step+=1
        return [self.native_step]


def test_selection_binds_original_roots_after_prior_removal():
    game=RemovalGame()
    result=dispatch(game,'选择',{'选项':[1,3]})
    assert result.reason==FINISHED
    assert game.removed==['甲','丙']
    assert game.deck==['乙']


def test_one_group_with_two_roots_is_not_one_complete_decision():
    from sim.strategic_auto import single_action_is_automatic
    assert not single_action_is_automatic([{'action':'remove_deck_card','idx':0}],[(0,2)])


def test_grouped_identical_cards_keep_exact_root_reference():
    class Grouped(RemovalGame):
        def surface(self):
            return Surface('selection',(0,(1,1)),{},[{'action':'remove_deck_card','idx':0}],['同牌'],target_roots=[(0,2)],deck_size=3)
        def submit(self,action):
            assert action['_root_deck_index']==2
            self.removed.append(self.deck.pop(action['_root_deck_index']))
            self.native_step+=1
            return [self.native_step]
    game=Grouped()
    assert dispatch(game,'选择',{'选项':[3]}).reason==FINISHED
    assert game.removed==['丙']


def test_usable_potion_prevents_forced_only_map_move():
    from eval.strategic_tool_harness import StrategicToolHarness
    class Map:
        def surface(self):
            return Surface('map_choice',(0,(1,1)),{},[{'action':'move','col':2},{'action':'use_potion','potion_slot':0}],['前往','果汁'])
        def follow_plan(self):
            return None
        def submit(self,action):
            raise AssertionError('可用药水仍是当前完整决定，不能自动前往')
    harness=StrategicToolHarness(Map(),lambda messages:len(repr(messages)),100000,100)
    harness.automatic()
    assert harness.trace==[]


def test_minigame_list_stops_after_first_reveal():
    from sim.strategic_tools import REVEAL
    class Mini(StrategicToolGame):
        def __init__(self):
            super().__init__()
            self.clicked=[]
        def surface(self):
            return Surface('minigame',(0,(1,1)),{},[{'action':'choose_minigame_cell','x':0,'y':0,'big':False},{'action':'choose_minigame_cell','x':1,'y':0,'big':False}],['格1','格2'])
        def submit(self,action):
            self.clicked.append(action['x'])
            self.native_step+=1
            return [self.native_step]
    game=Mini()
    result=dispatch(game,'选择',{'选项':[1,2]})
    assert result.reason==REVEAL and result.first_unapplied==1
    assert game.clicked==[0]


def test_rest_embedded_target_keeps_exact_grouped_instance():
    class Rest(StrategicToolGame):
        opened=False
        done=False
        def surface(self):
            if self.done:
                return Surface('map_choice',(0,(1,1)),{},[],[],deck_size=3)
            if self.opened:
                return Surface('selection',(0,(1,1)),{},[{'action':'smith_card','idx':0}],['同牌'],target_roots=[(0,2)],deck_size=3)
            return Surface('rest',(0,(1,1)),{},[{'action':'rest_option','id':'SMITH'}],['锻造'],deck_size=3)
        def submit(self,action):
            if self.opened:
                assert action['_root_deck_index']==2
                self.done=True
            self.opened=True
            self.native_step+=1
            return [self.native_step]
    game=Rest()
    result=dispatch(game,'篝火',{'序列':[[1,3]]})
    assert result.native_steps==[1,2]
    assert game.done


class ShopGame(StrategicToolGame):
    def __init__(self):
        super().__init__()
        self.stock=[True,True]
        self.bought=[]
    def surface(self):
        actions=[{'action':'shop_buy_card','idx':index} for index,stock in enumerate(self.stock) if stock]
        inventory={('cards',index):{'id':str(index),'price':1,'stock':stock} for index,stock in enumerate(self.stock)}
        return Surface('shop',(0,(1,1)),{},actions,[],inventory=inventory)
    def submit(self,action):
        if not 0<=action['idx']<2 or not self.stock[action['idx']]:
            raise ValueError('商品不可购买')
        self.stock[action['idx']]=False
        self.bought.append(action['idx'])
        self.native_step+=1
        return [self.native_step]


def test_shelf_numbers_do_not_shift_after_first_purchase():
    game=ShopGame()
    result=dispatch(game,'购买',{'序列':[1,2]})
    assert result.reason==FINISHED
    assert game.bought==[0,1]


def test_invalid_shelf_tail_keeps_first_purchase():
    game=ShopGame()
    result=dispatch(game,'购买',{'序列':[1,9]})
    assert result.reason==INVALID
    assert game.bought==[0]


def test_restock_and_price_change_are_new_information():
    before=ShopGame().surface()
    after=ShopGame().surface()
    assert information_changed(before,after,{'action':'shop_buy_card','idx':0})
    after.inventory['cards',1]['price']=2
    assert information_changed(before,after,{'action':'shop_remove_card','deck_idx':0})


def test_tool_messages_and_whole_field_updates_round_trip():
    room=CompactRoomConversation(lambda messages:len(repr(messages)),100000,100)
    first={'公开局面':{'概要':'v0.111.0|故障机器人|进阶10','玩家':'10/20|金币0|药水（0/2）: 无','当前决策':{'标题':'奖励','奖励':[{'奖励号':1,'类别':'药水','名称':'果汁'}],'选项':[]}}}
    room.prepare((0,1),first)
    room.tool_call('奖励','{"领取":[1]}','call_1')
    room.tool_result('执行完','call_1')
    second={'公开局面':{**first['公开局面'],'玩家':'15/25|金币0|药水（0/2）: 无'}}
    messages,metrics=room.prepare((0,1),second)
    assert not metrics['context_reset']
    assert [message['role'] for message in messages]==['system','user','assistant','tool','user']
    assert reconstruct_compact(messages)==second
