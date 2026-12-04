"""查看仅返回当前公开快照；对象别名不推进游戏。"""
import pytest

from sim.strategic_tool_game import StrategicToolGame, Surface
from sim.strategic_tools import dispatch


class Public(StrategicToolGame):
    def surface(self):
        return Surface('event',0,{'概要':'版本|角色|进阶|地图|先古|首领|灯笼_1|打击×2、防御','玩家':'生命70/80|金币20|药水（1/3）: 1:鲜血药水','本幕完整地图':'战(0,1)→火(0,2)'},[],[])

    def submit(self, action):
        raise AssertionError('查看不能推进游戏')


@pytest.mark.parametrize('obj,expected',[
    ('牌组','打击×2、防御'),('主牌组','打击×2、防御'),
    ('遗物','灯笼_1'),('药水','药水（1/3）: 1:鲜血药水'),
    ('地图','战(0,1)→火(0,2)'),('本幕地图','战(0,1)→火(0,2)'),
])
def test_public_inspect_aliases(obj,expected):
    game=Public()
    result=dispatch(game,'查看',{'对象':obj})
    assert result.reason=='查询'
    assert result.result==expected
    assert game.native_step==0
