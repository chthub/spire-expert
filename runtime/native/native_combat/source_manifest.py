"""核对本地只读渲染镜像与源文件，记录实际引擎及依赖文件哈希。"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mirror",
        type=Path,
        default=release_path('SOURCE_MANIFEST_LOCAL_RENDER_SOURCE', 'local/render-source'),
    )
    p.add_argument(
        "--source", type=Path, default=release_path('SOURCE_MANIFEST_LOCAL_COMBAT_27B', 'local/training-27b')
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    files = []
    for path in sorted(a.mirror.rglob("*.py")):
        relative = path.relative_to(a.mirror)
        source = a.source / relative
        local = sha(path)
        original = sha(source) if source.is_file() else None
        files.append(
            {
                "path": str(relative),
                "local_sha256": local,
                "source_sha256": original,
                "equal": local == original,
            }
        )
    engine = release_path('SOURCE_MANIFEST_LOCAL_STS2_RS_SO', 'local/sts2_rs.so')
    result = {
        "files": files,
        "total": len(files),
        "all_equal": all(r["equal"] for r in files),
        "engine_sha256": sha(engine),
        "engine_src_hash": "fc8d8d5100e603c0",
        "engine_source": "local/libsts2_rs.so",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "files"}))
    if not result["all_equal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
