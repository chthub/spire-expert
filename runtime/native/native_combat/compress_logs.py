"""只压缩已结算且退出的对局日志，原始字节校验后才删除未压缩副本。"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path


def digest(path, compressed=False):
    h = hashlib.sha256()
    with gzip.open(path, "rb") if compressed else path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            assert isinstance(block, bytes)
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    saved = 0
    count = 0
    for result in a.root.glob("*/*/panel-result.json"):
        folder = result.parent
        if (pidfile := folder / "process.pid").exists() and Path(
            "/proc", pidfile.read_text().strip()
        ).exists():
            continue
        for source in folder.rglob("*.jsonl"):
            target = source.with_suffix(".jsonl.gz")
            temp = target.with_suffix(".gz.tmp")
            expected = digest(source)
            with (
                source.open("rb") as stream,
                gzip.open(temp, "wb", compresslevel=5) as output,
            ):
                shutil.copyfileobj(stream, output)
            if digest(temp, True) != expected:
                raise RuntimeError("压缩校验失败:" + str(source))
            saved += source.stat().st_size - temp.stat().st_size
            temp.replace(target)
            source.unlink()
            count += 1
    print(json.dumps({"files": count, "saved_bytes": saved}))


if __name__ == "__main__":
    main()
