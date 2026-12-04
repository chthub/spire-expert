"""从固定 AlphaDefect 提交准备支持全部角色观测格式的 Python 后端。"""

import argparse
import json
import subprocess
from pathlib import Path


def prepare(alpha: Path, output: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    config = json.loads((repo / "configs/native-upstream.json").read_text())
    commit = config["commit"]
    alpha, output = alpha.resolve(), output.resolve()
    actual = subprocess.check_output(["git", "-C", str(alpha), "rev-parse", "HEAD"]).decode().strip()
    if actual != commit:
        raise ValueError("AlphaDefect 提交不匹配")
    records = subprocess.check_output(["git", "-C", str(alpha), "ls-tree", "-r", "-z", commit, "python"]).split(b"\0")
    files = []
    for record in records:
        if not record:
            continue
        metadata, name = record.decode().split("\t", 1)
        mode, kind, digest = metadata.split()
        if kind != "blob" or mode == "120000":
            continue
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(["git", "-C", str(alpha), "show", digest]))
        files.append({"path": name, "blob": digest})
    engine = output / "engine"
    engine.mkdir(parents=True, exist_ok=True)
    (engine / "game_version.txt").write_text("v0.111.0\n")
    catalog = engine / "catalog"
    if not catalog.exists():
        catalog.symlink_to(alpha / config["engine"] / "catalog", target_is_directory=True)
    (output / "python-source-manifest.json").write_text(json.dumps({"commit": commit, "game_version": "v0.111.0", "files": files}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.alpha, args.out)
    print("固定 Python 后端与 v0.111.0 内容目录已准备")


if __name__ == "__main__":
    main()
