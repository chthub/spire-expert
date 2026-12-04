"""从固定 AlphaDefect 工作副本建立本地构建树；上游文件不进入发布树。"""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, help="使用者本地准备的内容表目录")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    config = json.loads((repo / "configs/native-upstream.json").read_text())
    alpha = args.alpha.resolve()
    environment = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    commit = subprocess.check_output(["git", "-C", str(alpha), "rev-parse", "HEAD"], env=environment, text=True).strip()
    if commit != config["commit"]:
        raise ValueError("AlphaDefect 提交与 configs/native-upstream.json 不同")
    paths = [config["engine"], *["engine/" + name for name in config["overlay_from_engine"]]]
    tree = subprocess.check_output(["git", "-C", str(alpha), "ls-tree", "-rz", "HEAD", "--", *paths], env=environment)
    output = args.out.resolve()
    if output.exists():
        raise ValueError("构建目录已存在；请使用新的输出目录")
    output.mkdir(parents=True)
    entries = [entry for entry in tree.split(b"\0") if entry]
    # 先建旧版本逻辑树，再应用同提交的显式覆盖文件。
    entries.sort(key=lambda entry: not entry.split(b"\t", 1)[1].decode().startswith(config["engine"] + "/"))
    for entry in entries:
        metadata, encoded_name = entry.split(b"\t", 1)
        mode, kind, digest = metadata.decode().split()
        name = encoded_name.decode()
        source = alpha / name
        if kind != "blob" or mode == "120000" or "catalog" in Path(name).parts:
            continue
        if source.suffix not in {".cs", ".csproj", ".props", ".targets"} and source.name != "game_version.txt":
            continue
        data = source.read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if actual != digest:
            raise ValueError("上游源码与固定提交不同：" + name)
        relative = name.removeprefix(config["engine"] + "/") if name.startswith(config["engine"] + "/") else name.removeprefix("engine/")
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    catalog = (args.catalog or alpha / config["engine"] / "catalog").resolve()
    (output / "catalog").symlink_to(catalog, target_is_directory=True)
    subprocess.run(["patch", "--batch", "--forward", "-p1", "-i", str(repo / config["patch"])], cwd=output, check=True)
    server = output / "Sts2Headless/Server.cs"
    source = server.read_text()
    marker = 'else if (op == "state")'
    if source.count(marker) != 1:
        raise ValueError("固定上游的 state RPC 入口数量不同")
    server.write_text(source.replace(marker, 'else if (op == "content_export") reply = ContentExport.Export();\n                else if (op == "ui_capabilities") reply = ContentExport.UiCapabilities();\n                else if (op == "ui_probe") reply = ContentExport.UiCapabilities(true);\n                ' + marker))
    (output / "spire-build-input.json").write_text(json.dumps({"upstream": config["repository"], "commit": commit, "game_version": "v0.111.0", "game_files_included": False}, indent=2) + "\n")
    print("原生宿主构建树已建立；游戏程序集由 native_build 的 --game-dir 提供")


if __name__ == "__main__":
    main()
