"""在本地盘原子发布一个只读、逐文件 SHA-256 校验的模型快照。"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

GIB = 1 << 30
CHUNK = 4 << 20


class CacheManifest(TypedDict):
    source: str
    fingerprints: dict[str, list[int]]
    sha256: dict[str, str]
    bytes: int
    verified_public_mirror: list[str] | None


def atomic_json(path, data, *, durable_directory=False):
    part = path.with_suffix('.partial')
    with part.open('w') as dst:
        json.dump(data, dst, sort_keys=True)
        dst.flush()
        os.fsync(dst.fileno())
    part.replace(path)
    if durable_directory:
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def fingerprint(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns, s.st_ino


def check_space(directory, size, reserve):
    free = shutil.disk_usage(directory).free
    if free < size + reserve:
        raise RuntimeError(f'{directory} 可用 {free} 字节，需 {size} 字节另保留 {reserve} 字节')


def read_chunk(path, at, size):
    with path.open('rb', buffering=0) as f:
        chunk = os.pread(f.fileno(), size, at)
    if len(chunk) != size:
        raise OSError(f'源文件读取长度不符：{path.name}@{at}')
    return chunk


def pinned_shards(source, repo, revision, snapshot) -> dict[str, tuple[str, str, int]]:
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', repo) or not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('仅接受公开模型仓库和已钉住的 40 位 commit')
    base = f'https://huggingface.co/{repo}/resolve/{revision}'
    api = f'https://huggingface.co/api/models/{repo}/tree/{revision}?expand=true'
    cmd = ['curl', '-qfsSL', '--proto', '=https']
    rows = json.loads(subprocess.check_output([*cmd, '--max-time', '30', api]))
    entries = {r['path']: r for r in rows if r['type'] == 'file'}
    shards = {}
    for name, (size, _, _) in snapshot.items():
        if not name.endswith('.safetensors'):
            continue
        r = entries[name]
        commit, sha, timestamp = (source / '.cache/huggingface/download' / f'{name}.metadata').read_text().splitlines()
        mtime = (source / name).stat().st_mtime
        if commit != revision or r['size'] != size or r['lfs']['oid'] != sha or mtime > float(timestamp) + 2:
            raise ValueError(f'冻结下载记录和公开 LFS SHA-256 不符：{name}')
        if not re.fullmatch(r'[\w.-]+', name) or not re.fullmatch(r'[0-9a-f]{64}', sha):
            raise ValueError('LFS 文件名或摘要不合法')
        shards[name] = (f'{base}/{name}?download=true', sha, size)
    if not shards:
        raise ValueError('冻结源缺少 LFS 分片')
    return shards


def download_pinned(dst, url, sha, size):
    subprocess.run(['curl', '-qfsSL', '--proto', '=https', '--retry', '2', '--max-time', '1800',
                    '--max-filesize', str(size), '--output', str(dst), url], check=True)
    with dst.open('rb') as f:
        if dst.stat().st_size != size or hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise ValueError(f'镜像分片校验失败：{dst.name}')
        os.fsync(f.fileno())
    dst.chmod(0o400)
    return sha


def cache(source, published, progress, workers, reserve, mirror: tuple[str, str] | None = None) -> CacheManifest:
    source = source.resolve(strict=True)
    parent = published.parent.resolve(strict=True)
    if source.stat().st_dev == parent.stat().st_dev:
        raise ValueError('缓存须与模型源位于不同文件系统')
    with (parent / f'.{published.name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = sorted(p for p in source.iterdir() if p.is_file())
        if not files or any(p.is_dir() and not p.name.startswith('.') for p in source.iterdir()):
            raise ValueError('只接受模型所在的平面文件目录')
        snapshot = {p.name: list(fingerprint(p)) for p in files}
        total = sum(s[0] for s in snapshot.values()); committed = 0
        if published.exists():
            manifest = json.loads((published / 'cache-manifest.json').read_bytes())
            if manifest['source'] != str(source) or manifest['fingerprints'] != snapshot:
                raise ValueError('已发布缓存对应的源不同；须使用新目录')
            for name, digest in manifest['sha256'].items():
                with (published / name).open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                        raise ValueError(f'已发布缓存损坏：{name}')
            return manifest
        check_space(parent, total, reserve)
        partial = parent / f'.{published.name}.{time.time_ns()}.staging'
        partial.mkdir(mode=0o700)
        digests = {}
        last = 0.0
        shards = pinned_shards(source, mirror[0], mirror[1], snapshot) if mirror else {}

        def tick(name, force=False, inflight=0):
            nonlocal last
            if force or time.monotonic() - last >= 5:
                atomic_json(progress, {'copied_bytes': committed + inflight, 'total_bytes': total, 'current_file': name,
                                       'complete_files': len(digests), 'epoch': time.time()})
                last = time.monotonic()

        tick('', force=True)
        with ThreadPoolExecutor(min(4, workers)) as downloads:
            pending = {name: downloads.submit(download_pinned, partial / name, *args) for name, args in shards.items()}
            while pending:
                for name, task in tuple(pending.items()):
                    if task.done():
                        digests[name] = task.result()
                        committed += shards[name][2]
                        del pending[name]
                inflight = sum((partial / name).stat().st_size for name in pending if (partial / name).is_file())
                tick('public-lfs-mirror', inflight=inflight)
                if pending:
                    time.sleep(2)
        with ThreadPoolExecutor(workers) as pool:
            for src in files:
                if src.name in shards:
                    continue
                size = snapshot[src.name][0]
                dst = partial / src.name
                digest = hashlib.sha256()
                check_space(parent, total - committed, reserve)
                with dst.open('xb') as out:
                    # 多个不重叠的读取范围共享有界队列；写入和源 SHA 都按字节顺序。
                    for lo in range(0, size, CHUNK * workers):
                        pending = [pool.submit(read_chunk, src, at, min(CHUNK, size - at))
                                   for at in range(lo, min(size, lo + CHUNK * workers), CHUNK)]
                        for task in pending:
                            buf = task.result()
                            out.write(buf)
                            digest.update(buf)
                            committed += len(buf)
                            tick(src.name)
                    out.flush()
                    os.fsync(out.fileno())
                with dst.open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').digest() != digest.digest():
                        raise ValueError(f'本地文件校验失败：{src.name}')
                digests[src.name] = digest.hexdigest()
                dst.chmod(0o400)
                tick(src.name, force=True)
        if {p.name: list(fingerprint(p)) for p in source.iterdir() if p.is_file()} != snapshot:
            raise ValueError('复制期间源文件变化；不发布')
        manifest: CacheManifest = {'source': str(source), 'fingerprints': snapshot, 'sha256': digests, 'bytes': total,
                    'verified_public_mirror': list(mirror) if mirror else None}
        atomic_json(partial / 'cache-manifest.json', manifest)
        (partial / 'cache-manifest.json').chmod(0o400)
        partial.chmod(0o500)
        partial.rename(published)
        fd = os.open(parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        tick('published', force=True)
        return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument('progress', type=Path)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--reserve-gib', type=int, default=32)
    p.add_argument('--mirror', nargs=2, metavar=('PUBLIC_REPO', 'FROZEN_COMMIT'))
    a = p.parse_args()
    if not 1 <= a.workers <= 64 or a.reserve_gib < 1:
        p.error('需 1–64 个读取线程，且至少保留 1 GiB')
    mirror = (a.mirror[0], a.mirror[1]) if a.mirror else None
    m = cache(a.source, a.destination, a.progress, a.workers, a.reserve_gib * GIB, mirror)
    print(json.dumps({'source':m['source'], 'bytes':m['bytes'], 'files':len(m['sha256'])}), flush=True)


if __name__ == '__main__':
    main()
