"""已验证存档即时释放；评测与恢复从共享指针读取。"""

import json
import os
import signal
import time
from types import SimpleNamespace

import pytest

from train.sft.checkpoint_publish import manifest
from train.sft.unified_disk import preflight, retire_checkpoint, shared_checkpoint


def test_verified_checkpoint_retired_immediately_keeps_shared_bytes(tmp_path, monkeypatch):
    root=tmp_path/'unified-v2-unfiltered'
    local=root/'formal/step-001000';local.mkdir(parents=True)
    shared=tmp_path/'shared/step-001000';shared.mkdir(parents=True)
    for name in ('adapter_model.safetensors','state.pt','adapter_config.json'):
        (local/name).write_bytes(b'fixed')
        (shared/name).write_bytes(b'fixed')
    receipt=local.parent/'step-001000.publish.json'
    receipt.write_text(json.dumps({'status':'verified','destination':str(shared),'files':manifest(shared)}))
    monkeypatch.setenv('STS2_UNIFIED_ROOT',str(root))
    retire_checkpoint(local,verify=True)
    assert list(local.iterdir())==[local/'shared-checkpoint.json']
    assert (shared/'state.pt').read_bytes()==b'fixed'
    assert shared_checkpoint(local)==shared
    retire_checkpoint(local)
    assert shared_checkpoint(local)==shared


def test_preflight_refuses_second_unmirrored_checkpoint(tmp_path,monkeypatch):
    root=tmp_path/'unified-v2-unfiltered';local=root/'formal/step-001000';local.mkdir(parents=True)
    (local/'state.pt').write_bytes(b'pending')
    monkeypatch.setenv('STS2_UNIFIED_ROOT',str(root))
    with pytest.raises(ValueError,match='禁止生成第二份'):
        preflight(root)
    assert (local/'state.pt').read_bytes()==b'pending'


def test_low_space_only_cleans_old_cache_of_this_round(tmp_path,monkeypatch):
    from train.sft import unified_disk
    root=tmp_path/'unified-v2-unfiltered';cache=root/'triton-cache';cache.mkdir(parents=True)
    old=cache/'old.cubin';old.write_bytes(b'cache')
    recent=cache/'recent.cubin';recent.write_bytes(b'cache')
    lock=cache/'active.lock';lock.write_bytes(b'lock')
    other=tmp_path/'unified-v2';other.mkdir();(other/'keep').write_bytes(b'other')
    os.utime(old,(time.time()-3600,time.time()-3600))
    os.utime(lock,(time.time()-3600,time.time()-3600))
    free=iter([6*2**30,8*2**30])
    monkeypatch.setenv('STS2_UNIFIED_ROOT',str(root))
    monkeypatch.setattr(unified_disk.shutil,'disk_usage',lambda _:SimpleNamespace(free=next(free)))
    preflight(root)
    assert not old.exists()
    assert recent.exists() and lock.exists() and (other/'keep').read_bytes()==b'other'
    assert json.loads((root/'disk-preflight.jsonl').read_text())['passed']


@pytest.mark.parametrize('failed',[False,True])
def test_mirror_pause_always_resumes_only_verified_own_group(tmp_path,monkeypatch,failed):
    from train.sft import unified_disk
    calls=[]
    monkeypatch.setattr(unified_disk,'own_training_group',lambda _:12345)
    monkeypatch.setattr(unified_disk.os,'killpg',lambda pid,sig:calls.append((pid,sig)))
    def paths(_):
        if failed:
            raise RuntimeError('copy inspection failed')
        return []
    monkeypatch.setattr(unified_disk,'checkpoint_dirs',paths)
    if failed:
        with pytest.raises(RuntimeError,match='copy inspection'):
            unified_disk.pause_for_copy(tmp_path)
    else:
        unified_disk.pause_for_copy(tmp_path)
    assert calls==[(12345,signal.SIGSTOP),(12345,signal.SIGCONT)]
    assert json.loads((tmp_path/'mirror-pause.jsonl').read_text())['pid']==12345


def test_guard_exits_after_final_update_without_signalling_finished_training(tmp_path,monkeypatch):
    from train.sft import unified_disk
    root=tmp_path/'unified-v2-unfiltered';(root/'formal').mkdir(parents=True)
    (root/'controller.json').write_text(json.dumps({'pid':os.getpid()}))
    (root/'planned.json').write_text(json.dumps({'updates':12074}))
    (root/'formal/curve.jsonl').write_text(json.dumps({'step':12074})+'\n')
    monkeypatch.setenv('STS2_UNIFIED_ROOT',str(root))
    monkeypatch.setattr(unified_disk,'checkpoint_dirs',lambda _:[])
    monkeypatch.setattr(unified_disk,'pause_for_copy',lambda _:pytest.fail('final update must not pause exited training'))
    unified_disk.main()


def test_unverified_or_other_task_is_not_deleted(tmp_path,monkeypatch):
    root=tmp_path/'unified-v2-unfiltered';local=root/'formal/step-001000';local.mkdir(parents=True)
    (local/'state.pt').write_bytes(b'fixed')
    monkeypatch.setenv('STS2_UNIFIED_ROOT',str(root))
    retire_checkpoint(local)
    assert (local/'state.pt').exists()
    monkeypatch.setenv('STS2_UNIFIED_ROOT',str(tmp_path/'unified-v2'))
    retire_checkpoint(local)
    assert (local/'state.pt').exists()
