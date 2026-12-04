"""归档排除凭据，并扫描普通与压缩日志中的凭据内容。"""
import gzip
import tarfile

import pytest

from train.sft.unified_publish import contains_secret, pack


def test_archive_excludes_key_files_and_secret_directories(tmp_path):
    root = tmp_path / 'source'
    root.mkdir()
    (root / 'public.json').write_text('{"n":1}')
    (root / 'key').write_bytes(b'test-credential')
    (root / 'secrets').mkdir()
    (root / 'secrets/private.txt').write_bytes(b'test-credential')
    destination = tmp_path / 'data.tar.gz'
    pack(destination, [(root, 'data')], b'test-credential')
    with tarfile.open(destination) as archive:
        names = archive.getnames()
    assert 'data/public.json' in names
    assert not any('/key' in name or '/secrets' in name for name in names)


def test_secret_scan_catches_chunk_boundary_and_gzip(tmp_path):
    secret = b'test-credential'
    content = b'x' * ((1 << 20)-3) + secret + b'after'
    plain = tmp_path / 'request.log'
    plain.write_bytes(content)
    compressed = tmp_path / 'trace.jsonl.gz'
    with gzip.GzipFile(filename=compressed, mode='wb') as stream:
        stream.write(content)
    assert contains_secret(plain, secret)
    assert contains_secret(compressed, secret)
    with pytest.raises(ValueError, match='凭据'):
        pack(tmp_path / 'blocked.tar.gz', [(plain, 'request.log')], secret)
