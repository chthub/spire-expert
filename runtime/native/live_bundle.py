"""将大量静态依赖合成一个运行时包，避免NFS逐小文件写入。"""

import tarfile
import time
from pathlib import Path

from live_copy import DEST, STATIC, W, copy_file


def main():
    target = W / "out/runtime.tar.gz"
    temporary = target.with_suffix(".gz.building")

    def filtered(info):
        if "__pycache__" in Path(info.name).parts or info.name.endswith(
            (".pyc", ".pyo")
        ):
            return None
        return info

    with tarfile.open(temporary, "w:gz", compresslevel=1, dereference=True) as archive:
        for relative in STATIC + ["out/jobs.json", "out/baseline", "out/teacher-tools"]:
            print(time.strftime("%FT%T"), relative, flush=True)
            archive.add(W / relative, arcname=relative, filter=filtered)
    temporary.replace(target)
    print("打包完成，复制单一文件", target.stat().st_size, flush=True)
    copy_file(target, DEST / "out/runtime.tar.gz")
    print("运行时包已复制", flush=True)


if __name__ == "__main__":
    main()
