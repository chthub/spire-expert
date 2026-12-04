"""八工具的参数、执行前缀、停点及部分调用回归。"""
from sim.strategic_tools import CHOICE, FINISHED, INVALID, REVEAL, StepResult, bind_items, dispatch


class Game:
    def __init__(self,stop=None):
        self.steps=[]
        self.stop=stop
    def bind(self,name,args):
        return bind_items(name,args)
    def perform(self,name,item):
        if item==99:
            raise ValueError('当前不合法')
        self.steps.append((name,item))
        return StepResult([{'工具':name,'参数':item}],self.stop or FINISHED,{'已执行项数':len(self.steps)},[len(self.steps)])
    def inspect(self,obj):
        return {'对象':obj}
    def encyclopedia(self,keyword):
        return {'关键词':keyword}


def test_rewards_discard_first_and_leave_only_when_requested():
    game=Game()
    result=dispatch(game,'奖励',{'弃药':[2],'领取':[[1,3],4]})
    assert result.reason==FINISHED
    assert game.steps==[('药水',{'药水':2,'动作':'丢弃'}),('奖励',[1,3]),('奖励',4)]
    dispatch(game,'奖励',{'离开':True})
    assert game.steps[-1]==('离开奖励',None)


def test_shop_keeps_order_and_stops_at_new_information():
    game=Game(REVEAL)
    result=dispatch(game,'购买',{'序列':[1,['移除',3],5],'离开':True})
    assert result.reason==REVEAL and len(game.steps)==1 and result.first_unapplied==1


def test_invalid_later_item_keeps_committed_prefix():
    game=Game()
    result=dispatch(game,'选择',{'选项':[1,99,2]})
    assert result.reason==INVALID and result.first_unapplied==1
    assert game.steps==[('选择',1)]


def test_waiting_choice_and_parameter_validation_do_not_execute_tail():
    game=Game(CHOICE)
    result=dispatch(game,'篝火',{'序列':[[2,7],1]})
    assert result.reason==CHOICE and len(game.steps)==1
    other=Game()
    assert dispatch(other,'购买',{'序列':[['移除',0]]}).reason==INVALID
    assert dispatch(other,'选择',{'选项':[True]}).reason==INVALID
    assert dispatch(other,'奖励',{'领取':[1],'不认识':1}).reason==INVALID
    assert other.steps==[]


def test_query_does_not_advance_or_change_room():
    game=Game()
    assert dispatch(game,'查看',{'对象':'主牌组'}).reason=='查询'
    assert dispatch(game,'百科',{'关键词':'力量'}).reason=='查询'
    assert game.steps==[]
