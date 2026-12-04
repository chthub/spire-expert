"""统一留出与165格配额回归。"""
import hashlib

from datagen.strategic_reading.test_v2 import fixture
from datagen.strategic_reading.v2_source import contexts
from datagen.strategic_reading.v3 import CELLS, holdout, quotas


def test_holdout_uses_exact_utf8_seed_string():
    for seed in ['R800_100000','0','00','种子甲']:
        assert holdout(seed)==(int(hashlib.sha256(seed.encode('utf-8')).hexdigest(),16)%20==0)


def test_quotas_cover_roles_ascensions_and_acts():
    assert len(CELLS)==165
    for total in (20000,2000):
        q=quotas(total)
        assert sum(q.values())==total
        assert max(q.values())-min(q.values())<=1
        assert {sum(n for (role,_,_),n in q.items() if role==r) for r in {c[0] for c in CELLS}}=={total//5}
        state=quotas(total//10)
        assert sum(state.values())==total//10
        assert all(q[c]>=state[c] for c in CELLS)


def test_training_usable_is_required_and_index_is_respected():
    viewer,raw=fixture()
    assert not list(contexts(viewer,raw,room_indices={0},require_training_usable=True))
    viewer['rooms'][0]['training_usable']=False
    assert not list(contexts(viewer,raw,room_indices={0},require_training_usable=True))
    viewer['rooms'][0]['training_usable']=True
    assert list(contexts(viewer,raw,room_indices={0},require_training_usable=True))
    assert not list(contexts(viewer,raw,room_indices=set(),require_training_usable=True))
