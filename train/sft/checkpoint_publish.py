"""本地检查点异步发布；独立进程复制、逐文件读回校验并原子改名。"""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from train.sft.checkpoint_files import checkpoint_dirs, manifest, require_local


def publish(source, destination):
    """失败保留本地原件和错误回执；重跑可验证已发布目录。"""
    expected = manifest(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if manifest(destination) != expected:
            raise ValueError(f'共享盘已有不同内容：{destination}')
        return expected
    temporary = destination.with_name(f'.{destination.name}.{os.getpid()}.partial')
    shutil.copytree(source, temporary)
    if manifest(temporary) != expected:
        raise ValueError(f'共享盘读回校验失败：{temporary}')
    temporary.rename(destination)
    return expected


def enqueue(source, destination):
    """只能从本地文件系统发起，不等待共享盘操作。"""
    source, destination = source.resolve(), destination.absolute()
    require_local(source)
    receipt = source.parent / f'{source.name}.publish.json'
    log = source.parent / f'{source.name}.publish.log'
    with log.open('ab') as stream:
        worker = subprocess.Popen(
            [sys.executable, '-m', 'train.sft.checkpoint_publish', str(source), str(destination), str(receipt)],
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        )
    return worker.pid


def prune_local_cache(source):
    """本轮四卡仅清理已读回验证的冗余本地镜像；共享存档全部保留。"""
    root = Path(os.environ.get('STS2_UNIFIED_ROOT', '/nonexistent')).resolve()
    if root.name != 'unified-v2-unfiltered' or source.parent.resolve() != root / 'formal':
        return
    if os.environ.get('STS2_UNIFIED_GPUS') != '0,1,2,3':
        return
    require_local(source.parent)
    paths = checkpoint_dirs(source.parent)
    if not paths or paths[-1] != source or source.is_symlink():
        return
    current = source.parent / f'{source.name}.publish.json'
    if not current.exists():
        return
    latest = json.loads(current.read_text())
    if latest.get('status') != 'verified' or not Path(latest['destination']).is_dir():
        return
    # 不与训练进程自身的存档后清理并发：只在下一步已完成且远离下一存档时清理。
    step = int(source.name[5:])
    done = source.parent / 'done.json'
    finished = done.exists() and json.loads(done.read_text()).get('updates') == step
    if not finished:
        curve = source.parent / 'curve.jsonl'
        if not curve.exists():
            return
        try:
            completed = json.loads(curve.read_text().splitlines()[-1])['step']
        except (ValueError, IndexError):
            return
        if not step < completed < step + 500:
            return
    for old in paths[:-1]:
        receipt = old.parent / f'{old.name}.publish.json'
        if old.is_symlink() or not receipt.exists():
            continue
        record = json.loads(receipt.read_text())
        if record.get('status') == 'verified' and Path(record['source']).resolve() == old.resolve() and Path(record['destination']).is_dir():
            shutil.rmtree(old)
            with (root / 'local-cache-pruning.jsonl').open('a') as stream:
                stream.write(json.dumps({'time': time.time(), 'local_removed': str(old), 'verified_archive': record['destination'], 'keep_local': 1}) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    started = time.time()
    record: dict[str, object] = {'status': 'failed', 'source': str(args.source), 'error': '发布进程中断'}
    try:
        with args.receipt.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            files = publish(args.source, args.destination)
        record = {'status': 'verified', 'source': str(args.source), 'destination': str(args.destination), 'files': files}
    except Exception as error:
        record = {'status': 'failed', 'error': repr(error), 'source': str(args.source)}
        raise
    finally:
        record.update({'started_at': started, 'completed_at': time.time(), 'pid': os.getpid()})
        temporary = args.receipt.with_suffix('.partial')
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(args.receipt)
    if record['status'] == 'verified':
        root = Path(os.environ.get('STS2_UNIFIED_ROOT', '/nonexistent')).resolve()
        if root.name == 'unified-v2-unfiltered' and args.source.parent.resolve() == root / 'formal':
            from train.sft.unified_disk import retire_checkpoint
            retire_checkpoint(args.source)
        else:
            prune_local_cache(args.source)


if __name__ == '__main__':
    main()
