"""多利之镜使用既有选择工具与可选牌面，资格只认原生候选。"""
import json
from pathlib import Path

from sim.native_strategic import NativeStrategicAdapter
from sim.native_strategic_game import NativeStrategicGame


def test_dollys_mirror_single_copy_target_public_page():
    W=Path('local/alphadefect')
    row=json.loads((Path(__file__).parent/'fixtures/strategic_dollys_mirror.json').read_text())
    adapter=NativeStrategicAdapter(W/'out/game/res/localization/zhs',vocabulary=tuple((W/'out/strategic-host-xver7/engine/catalog/vocab.txt').read_text().splitlines()))
    game=NativeStrategicGame(None,adapter,lambda step:row)
    surface=game.surface()
    assert all(action['action']=='copy_deck_card' for action in surface.actions)
    assert surface.snapshot['当前决策']['标题'].startswith('复制目标：选 1..1 张')
    assert '孤注一掷' in surface.snapshot['当前决策']['可选牌面']
    assert row['public_details']['select_info']['min']==row['public_details']['select_info']['max']==1
    bound=game.bind('选择',{'选项':['孤注一掷']})
    assert bound and bound[0][1]['action']['action']=='copy_deck_card'
    assert '多利之镜' in str(game.inspect('遗物'))
    assert '孤注一掷' in str(game.inspect('牌组'))
    assert game.inspect('药水')
    assert game.inspect('本幕地图')
    assert game.surface().snapshot==surface.snapshot
