"""纠偏宿主补丁与自动奖励编译的离线回归。"""
import pytest
from release_tools.native_dagger_build import patch_server


def test_checkpoint_rpc_patch():
    result = patch_server('run = null; decision = null;\nelse if (op == "state") {}')
    assert 'ProgressState()' in result
    assert 'dagger_rng_restore' in result
    assert 'dagger_rng"' in result
    assert patch_server(result) == result
    # 控制接口也会关闭工具，计数不能与reset内的修复混淆。
    assert patch_server('StrategicBridge.ToolsEnabled = false;\n' + result) == 'StrategicBridge.ToolsEnabled = false;\n' + result
    with pytest.raises(ValueError):
        patch_server('run = null; decision = null;\nelse if (op == "state") {}\n// op == "dagger_rng"')


def test_reward_auto_relic_keeps_order():
    from runtime.native.dagger_collect.rewards_fix import reward_compile_rows
    entry = {'state': {'run': {'relics': ['a']}}, 'public_details': {'reward_items': [
        {'kind':'RelicReward', 'selected':False, 'slot':1, 'relic':{'id':'b'}},
        {'kind':'RelicReward', 'selected':False, 'slot':2, 'relic':{'id':'b'}},
    ]}}
    initial = {'run': {'relics':['a','b','b']}}
    rows = [{'decision':'REWARDS', 'marker':'after_auto'}]
    compiled, automatic, slots = reward_compile_rows(entry, rows, initial)
    assert slots == [1,2]
    assert compiled == automatic + rows
    assert all(r['public_details']['reward_items'][0]['selected'] for r in automatic)
    assert not entry['public_details']['reward_items'][0]['selected']
