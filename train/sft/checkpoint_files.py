"""存档本地文件系统与逐文件SHA检查；不依赖发布或训练模块。"""

import hashlib
from pathlib import Path


def checkpoint_dirs(root):
    """发布回执、日志和锁文件不参与断点选择。"""
    return sorted((p for p in root.glob('step-*') if p.is_dir() and p.name[5:].isdigit()),
                  key=lambda p: int(p.name[5:]))


def manifest(root):
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'检查点中含符号链接：{path}')
        if path.is_file():
            with path.open('rb') as stream:
                result[str(path.relative_to(root))] = hashlib.file_digest(stream, 'sha256').hexdigest()
    if not result:
        raise ValueError('检查点为空')
    return result


def require_local(source):
    source = source.resolve()
    # /proc/mounts 中最长匹配项决定实际挂载类型。
    mounts = []
    for line in Path('/proc/mounts').read_text().splitlines():
        _, mount, kind, *_ = line.split()
        if source.is_relative_to(mount):
            mounts.append((len(mount), kind))
    if max(mounts)[1] in ('nfs', 'nfs4', 'cifs'):
        raise ValueError('检查点源必须在本地盘')


