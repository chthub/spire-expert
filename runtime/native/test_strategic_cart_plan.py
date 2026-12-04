"""购物原过程的净调用：取消删牌不生成不存在的根目标。"""
from types import SimpleNamespace

from strategic_shop_plan import cart_operations


class Adapter:
    def render(self,row):
        action={'action':'shop_remove_card','deck_idx':None} if row['step']==0 else {'action':'leave_shop'}
        return SimpleNamespace(native_groups=((0,),),actions=[action],target_deck_indices=[()])


def test_cancelled_removal_is_removed_from_net_cart():
    rows=[
        {'step':0,'decision':'SHOP','action':0},
        {'step':1,'decision':'CARD_SELECT','action':0,'state':{'choices':[['cancel']]},'public_details':{'choices':[{'deck_index':-1}]}},
        {'step':2,'decision':'SHOP','action':0},
    ]
    assert cart_operations(rows,Adapter())==[('离开',None)]
