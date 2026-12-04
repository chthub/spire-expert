"""正式与诊断原文打包，字节保留；不打包密钥及临时运行目录。"""

import tarfile
import time
from pathlib import Path

W = Path(__file__).resolve().parents[1]


def main():
    target = W / "out/raw-data.tar.gz"
    temp = W / "out/raw-data.tar.gz.building"
    with tarfile.open(temp, "w:gz", compresslevel=1, dereference=True) as archive:
        for name in ["replay", "random", "llm", "diagnostics", "attempts"]:
            source = W / "out" / name
            if source.exists():
                print(time.strftime("%FT%T"), name, flush=True)
                archive.add(source, arcname=name)
        for path in sorted((W / "out/hosts").glob("*/host.log")):
            archive.add(path, arcname=str(path.relative_to(W / "out")))
    temp.replace(target)
    print("原始数据已打包", target.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
