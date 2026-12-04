"""本轮本地存档即时释放、共享恢复及7GiB存档前余量检查。"""

import json
import os
import shutil
import signal
import time
from pathlib import Path

from train.sft.checkpoint_files import checkpoint_dirs, manifest, require_local


def shared_checkpoint(path, wait=False):
    receipt = path.parent / f'{path.name}.publish.json'
    while True:
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if record['status'] == 'failed':
                raise ValueError(f'存档镜像失败：{receipt}')
            if record['status'] == 'verified':
                target = Path(record['destination'])
                if not target.is_dir():
                    raise ValueError(f'镜像目录缺失：{target}')
                return target
        if not wait:
            return None
        time.sleep(3)


def retire_checkpoint(path, verify=False):
    """只删本轮已逐字节核验的本地文件，留下微小共享指针目录。"""
    root = Path(os.environ.get('STS2_UNIFIED_ROOT', '/nonexistent')).resolve()
    if root.name != 'unified-v2-unfiltered' or path.parent.resolve() != root / 'formal' or path.is_symlink():
        return
    require_local(path.parent)
    receipt = path.parent / f'{path.name}.publish.json'
    if not receipt.exists():
        return
    record = json.loads(receipt.read_text())
    if record['status'] != 'verified':
        return
    target = shared_checkpoint(path)
    if verify and manifest(target) != record['files']:
        raise ValueError('共享存档SHA读回与回执不同，禁止清本地')
    if not path.is_dir():
        return
    marker = path / 'shared-checkpoint.json'
    marker.write_text(json.dumps({'destination': str(target), 'files': record['files']}, indent=2)+'\n')
    for name in record['files']:
        local = path / name
        if local.is_file() and not local.is_symlink():
            local.unlink(missing_ok=True)
    with (root / 'local-cache-pruning.jsonl').open('a') as stream:
        stream.write(json.dumps({'time':time.time(),'local_removed':str(path),'verified_archive':str(target),'keep_local':0,'pointer_only':True})+'\n')


def preflight(root):
    minimum = 7 * 2**30
    for path in checkpoint_dirs(root/'formal'):
        if (path/'state.pt').exists():
            if shared_checkpoint(path) is None:
                raise ValueError('上一存档尚未完成镜像，禁止生成第二份本地存档')
            retire_checkpoint(path,verify=True)
    free = shutil.disk_usage(root).free
    if free < minimum:
        cache = root/'triton-cache'
        cutoff = time.time()-1800
        if cache.exists():
            for path in cache.rglob('*'):
                try:
                    if path.is_file() and not path.is_symlink() and path.suffix != '.lock' and path.stat().st_mtime < cutoff:
                        path.unlink(missing_ok=True)
                except FileNotFoundError:
                    continue
        free = shutil.disk_usage(root).free
    with (root/'disk-preflight.jsonl').open('a') as stream:
        stream.write(json.dumps({'time':time.time(),'free_bytes':free,'minimum_bytes':minimum,'passed':free>=minimum})+'\n')
    if free < minimum:
        raise ValueError('本轮可清内容清理后仍不足7GiB，禁止新存档')


def own_training_group(root):
    record = root/'formal.process.json'
    if not record.exists():
        return
    process = json.loads(record.read_text())['pid']
    proc = Path(f'/proc/{process}')
    if proc.exists() and b'train.sft.unified_train' in (proc/'cmdline').read_bytes() and (b'STS2_UNIFIED_ROOT='+str(root).encode()) in (proc/'environ').read_bytes().split(b'\0') and os.getpgid(process) == process:
        return process
    return None


def stop_own_training(root):
    process = own_training_group(root)
    if process is not None:
        os.killpg(process,signal.SIGTERM)


def pause_for_copy(root, seconds=180):
    """末两个存档间隔短时等自己的镜像；短暂停顿后至少推进一步再等。"""
    process = own_training_group(root)
    if process is None:
        raise ValueError('无法核实自己的训练进程组，禁止发送信号')
    started = time.monotonic()
    os.killpg(process,signal.SIGSTOP)
    try:
        while time.monotonic()-started < seconds:
            pending = [p for p in checkpoint_dirs(root/'formal') if (p/'state.pt').exists() and shared_checkpoint(p) is None]
            if not pending:
                break
            time.sleep(3)
    finally:
        if own_training_group(root) == process:
            os.killpg(process,signal.SIGCONT)
        with (root/'mirror-pause.jsonl').open('a') as stream:
            stream.write(json.dumps({'time':time.time(),'pid':process,'seconds':time.monotonic()-started,'reason':'wait_for_own_checkpoint_mirror'})+'\n')


def main():
    root = Path(os.environ['STS2_UNIFIED_ROOT']).resolve()
    controller = json.loads((root/'controller.json').read_text())['pid']
    checked = None
    wait_after_pause = -1
    while Path(f'/proc/{controller}').exists():
        pending_copy = False
        for path in checkpoint_dirs(root/'formal'):
            if (path/'state.pt').exists():
                try:
                    if shared_checkpoint(path) is not None:
                        retire_checkpoint(path)
                    else:
                        pending_copy = True
                except ValueError:
                    stop_own_training(root)
                    raise
        curve = root/'formal/curve.jsonl'
        if curve.exists():
            try:
                step = json.loads(curve.read_text().splitlines()[-1])['step']
                limit = json.loads((root/'planned.json').read_text())['updates']
                target = min(((step//1000)+1)*1000,limit)
                if step >= limit:
                    return
                if step <= wait_after_pause:
                    time.sleep(3)
                    continue
                near_save = (step % 1000 >= 970 or step >= limit-24) and target != checked
                saving = any((root/'formal').glob('.step-*.partial'))
                if near_save and pending_copy and not saving:
                    try:
                        pause_for_copy(root)
                    except ValueError:
                        stop_own_training(root)
                        raise
                    wait_after_pause = step
                    continue
                low_before_save = shutil.disk_usage(root).free < 7*2**30 and not pending_copy
                if not saving and (near_save or low_before_save):
                    with (root/'disk-guard-schedule.jsonl').open('a') as log:
                        log.write(json.dumps({'time':time.time(),'completed_step':step,'next_checkpoint':target})+'\n')
                    try:
                        preflight(root)
                    except ValueError:
                        stop_own_training(root)
                        raise
                    checked=target
            except (IndexError,json.JSONDecodeError):
                pass
        time.sleep(5)


if __name__ == '__main__':
    main()
