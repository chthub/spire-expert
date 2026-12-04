"""只清理本轮已镜像验证的本地冗余，旧版本与未验证存档不动。"""

import ast
import json
from pathlib import Path

from train.sft.checkpoint_publish import prune_local_cache


def prepare(tmp_path, monkeypatch):
    root = tmp_path / 'unified-v2-unfiltered'
    parent = root / 'formal'
    parent.mkdir(parents=True)
    paths = [parent / f'step-{step:06d}' for step in (1000, 2000, 3000)]
    for path in paths:
        path.mkdir()
        (path / 'weights').write_bytes(b'unchanged')
        (tmp_path / 'archive' / path.name).mkdir(parents=True)
        (parent / f'{path.name}.publish.json').write_text(json.dumps({'status': 'verified', 'source': str(path), 'destination': str(tmp_path / 'archive' / path.name)}))
    (parent / 'curve.jsonl').write_text(json.dumps({'step': 3001}) + '\n')
    monkeypatch.setenv('STS2_UNIFIED_ROOT', str(root))
    monkeypatch.setenv('STS2_UNIFIED_GPUS', '0,1,2,3')
    return root, paths


def test_only_latest_verified_copy_can_trigger_pruning(tmp_path, monkeypatch):
    root, paths = prepare(tmp_path, monkeypatch)
    prune_local_cache(paths[0])
    assert all(p.exists() for p in paths)
    receipt = paths[1].parent / f'{paths[1].name}.publish.json'
    row = json.loads(receipt.read_text())
    row['status'] = 'failed'
    receipt.write_text(json.dumps(row))
    prune_local_cache(paths[2])
    assert not paths[0].exists()
    assert paths[1].exists() and paths[2].exists()
    assert (paths[2] / 'weights').read_bytes() == b'unchanged'
    assert 'keep_local' in (root / 'local-cache-pruning.jsonl').read_text()


def test_older_version_and_other_gpu_policy_are_untouched(tmp_path, monkeypatch):
    _, paths = prepare(tmp_path, monkeypatch)
    monkeypatch.setenv('STS2_UNIFIED_GPUS', '0,1,2,3,4,5,6,7')
    prune_local_cache(paths[-1])
    assert all(p.exists() for p in paths)
    monkeypatch.setenv('STS2_UNIFIED_GPUS', '0,1,2,3')
    monkeypatch.setenv('STS2_UNIFIED_ROOT', str(tmp_path / 'unified-v2'))
    prune_local_cache(paths[-1])
    assert all(p.exists() for p in paths)


def test_unverified_latest_preserves_all_fallbacks(tmp_path, monkeypatch):
    _, paths = prepare(tmp_path, monkeypatch)
    receipt = paths[-1].parent / f'{paths[-1].name}.publish.json'
    row = json.loads(receipt.read_text())
    row['status'] = 'failed'
    receipt.write_text(json.dumps(row))
    prune_local_cache(paths[-1])
    assert all(p.exists() for p in paths)


def test_pruning_waits_for_training_save_cleanup_to_finish(tmp_path, monkeypatch):
    _, paths = prepare(tmp_path, monkeypatch)
    curve = paths[-1].parent / 'curve.jsonl'
    curve.write_text(json.dumps({'step': 3000}) + '\n')
    prune_local_cache(paths[-1])
    assert all(p.exists() for p in paths)
    (paths[-1].parent / 'done.json').write_text(json.dumps({'updates': 3000}))
    prune_local_cache(paths[-1])
    assert paths[-1].exists() and not paths[0].exists()


def test_gradient_sample_slices_clone_their_storage():
    tree = ast.parse(Path('train/sft/unified_gradient_probe.py').read_text())
    saves = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'save']
    assert len(saves) == 1
    values = saves[0].args[0]
    assert isinstance(values, ast.Dict)
    assert len(values.values) == 3
    assert all(isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == 'clone' for v in values.values)
