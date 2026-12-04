"""统一训练的异步发布、调度下限与整局隔离回归。"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from train.sft.checkpoint_publish import (
    checkpoint_dirs,
    enqueue,
    manifest,
    publish,
    require_local,
)
from train.sft.unified_protocol import (
    STRATEGIC_SYSTEM,
    held_out,
    reading_training_row,
    split_index,
)


def checkpoint(tmp_path):
    source = tmp_path / 'local' / 'step-000020'
    source.mkdir(parents=True)
    (source / 'adapter_model.safetensors').write_bytes(b'weights')
    (source / 'state.pt').write_bytes(b'optimizer')
    return source


def test_publish_verified_idempotent_and_corruption_rejected(tmp_path):
    source = checkpoint(tmp_path)
    destination = tmp_path / 'shared' / source.name
    assert publish(source, destination) == manifest(source)
    assert publish(source, destination) == manifest(source)
    (destination / 'state.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='不同内容'):
        publish(source, destination)
    assert (source / 'state.pt').read_bytes() == b'optimizer'


def test_checkpoint_selection_ignores_publisher_sidecars(tmp_path):
    first = checkpoint(tmp_path)
    second = first.with_name('step-000500')
    second.mkdir()
    for suffix in ('json', 'log', 'lock'):
        second.with_name(second.name + '.publish.' + suffix).touch()
    (first.parent / 'step-incoming').mkdir()
    assert checkpoint_dirs(first.parent) == [first, second]


def test_background_worker_and_receipt(tmp_path):
    source = checkpoint(tmp_path)
    destination = tmp_path / 'shared' / source.name
    receipt = tmp_path / 'receipt.json'
    subprocess.run([sys.executable, '-m', 'train.sft.checkpoint_publish', str(source),
                    str(destination), str(receipt)], check=True)
    record = json.loads(receipt.read_text())
    assert record['status'] == 'verified'
    assert record['files'] == manifest(source) == manifest(destination)


def test_enqueue_does_not_wait_or_write_shared(tmp_path, monkeypatch):
    source = checkpoint(tmp_path)
    calls = []

    class Worker:
        pid = 123

        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

        def wait(self):
            raise AssertionError('主训练进程不等待拷贝')

    monkeypatch.setattr(subprocess, 'Popen', Worker)
    destination = tmp_path / 'shared' / source.name
    assert enqueue(source, destination) == 123
    assert not destination.parent.exists()
    assert calls[0][1]['start_new_session'] is True
    original_resolve = Path.resolve

    def local_only(path, *args, **kwargs):
        if str(path).startswith('/nfs'):
            raise AssertionError('主训练进程不能解析共享盘目标的文件系统元数据')
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', local_only)
    assert enqueue(source, Path('local/checkpoint-test-must-not-touch')) == 123


def test_reject_network_source():
    with pytest.raises(ValueError, match='本地盘'):
        require_local(Path('outputs'))


def test_seed_rule_and_same_seed_across_characters(tmp_path):
    seeds = [f'R800_{i}' for i in range(1000)]
    for seed in seeds:
        assert held_out(seed) == (int(hashlib.sha256(seed.encode()).hexdigest(), 16) % 20 == 0)
        assert reading_training_row({'seed': seed, 'split': 'train'}) == (not held_out(seed))
        assert not reading_training_row({'seed': seed, 'split': 'exam'})
    validation_seed = next(seed for seed in seeds if held_out(seed))
    train_seed = next(seed for seed in seeds if not held_out(seed))
    assert reading_training_row({'seed': validation_seed, 'map_id': train_seed, 'origin': 'generated', 'split': 'train'})
    assert not reading_training_row({'seed': train_seed, 'map_id': validation_seed, 'origin': 'generated', 'split': 'train'})
    source = tmp_path / 'rooms.jsonl'
    rows = [{'dialogue': f'runs/{role}/A00/{seed}/dialogue.json', 'training_usable': True}
            for role in ('DEFECT', 'SILENT') for seed in seeds[:100]]
    source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    result = split_index(source, tmp_path / 'split')
    assert result['seed_overlap'] == 0
    assert sum(result['rooms'].values()) == 200
    assert result['strategic_system'] == STRATEGIC_SYSTEM
    for split in ('train', 'holdout'):
        for line in (tmp_path / 'split' / f'{split}-rooms.jsonl').read_text().splitlines():
            assert held_out(json.loads(line)['dialogue'].split('/')[-2]) == (split == 'holdout')
    with pytest.raises(ValueError):
        held_out('')
