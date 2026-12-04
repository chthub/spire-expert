"""第三版安全数据接口的纯CPU小样本回归。"""
import json
import numpy as np
import pytest
from train.sft.unified_v3_protocol import CONFIG, dump
from train.sft.unified_v3_data import unique


def test_v3_configuration_and_strict_json(tmp_path):
    assert CONFIG['optimizer_reset'] and CONFIG['requires_independent_data_review']
    assert CONFIG['microbatches_per_update'] == 8
    target = tmp_path/'manifest.json'
    dump(target, {'rows': 2})
    assert json.loads(target.read_text()) == {'rows':2}
    with pytest.raises(ValueError):
        dump(tmp_path/'invalid.json', {'value':float('nan')})


def test_replay_unique_rejects_conflicting_ids():
    vector = {'input_ids':np.array([1,2]), 'completion_mask':np.array([0,1])}
    pair = ({'id':'fixture'}, vector)
    assert len(unique([pair,pair])) == 1
    with pytest.raises(ValueError):
        unique([pair, ({'id':'fixture'}, {**vector, 'input_ids':np.array([2,3])})])
