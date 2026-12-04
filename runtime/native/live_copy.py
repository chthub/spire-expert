"""本地完成文件原子复制到专属交付区；可重跑，不复制密钥与服务缓存。"""

from release_config import path as release_path

import argparse
import os
import shutil
import time
from pathlib import Path

W = Path(__file__).resolve().parents[1]
DEST = release_path('LIVE_COPY_LOCAL_LIVE_RUN', 'local/native-runtime')
STATIC = ["project", "upstream", "deps"] + [
    "out/" + name
    for name in [
        "game",
        "dotnet",
        "weights",
        "xver-runtime",
        "combat-runtime",
        "combat-host",
        "strategic-host-v8",
        "strategic-host-xver7",
        "tokenizer",
        "adapter",
    ]
]


def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    stat = src.stat()
    if (
        dst.is_file()
        and dst.stat().st_size == stat.st_size
        and dst.stat().st_mtime_ns == stat.st_mtime_ns
    ):
        return
    tmp = dst.with_name(dst.name + ".copying")
    shutil.copy2(src, tmp, follow_symlinks=True)
    tmp.replace(dst)


def copy_tree(src, dst):
    if src.is_file():
        copy_file(src, dst)
        return
    for root, dirs, files in os.walk(src, followlinks=True):
        dirs[:] = [d for d in dirs if d not in {"__pycache__", ".git", "node_modules"}]
        for name in files:
            if name.endswith((".pyc", ".pyo")) or name in {"key"}:
                continue
            source = Path(root) / name
            copy_file(source, dst / source.relative_to(src))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--static", action="store_true")
    a = p.parse_args()
    assert DEST.resolve() == release_path('LIVE_COPY_LOCAL_LIVE_RUN', 'local/native-runtime')
    DEST.mkdir(parents=True, exist_ok=True)
    if a.static:
        for relative in STATIC:
            print(time.strftime("%FT%T"), relative, flush=True)
            copy_tree(W / relative, DEST / relative)
    else:
        assert (W / "out/verification.json").exists(), "先完成最终验收"
        copy_tree(W / "ours", DEST / "ours")
        copy_tree(W / "service/scripts", DEST / "service/scripts")
        for relative in [
            "project/eval/strategic_tool_harness.py",
            "project/sim/native_strategic_game.py",
        ]:
            copy_file(W / relative, DEST / relative)
        copy_file(W / "out/raw-data.tar.gz", DEST / "out/raw-data.tar.gz")
        for name in ["baseline", "teacher-tools", "replay", "random", "llm"]:
            source = W / "out" / name
            for path in source.glob("*/result.json"):
                copy_file(path, DEST / "out" / name / path.relative_to(source))
            for filename in ["summary.json", "games.csv"]:
                if (source / filename).exists():
                    copy_file(source / filename, DEST / "out" / name / filename)
        viewer = DEST / "out/viewer"
        viewer.mkdir(exist_ok=True)
        for path in (W / "out/llm").glob("*/tool-trace.json"):
            copy_file(path, viewer / (path.parent.name + ".json"))
        for file in (W / "out").iterdir():
            if (
                file.is_file()
                and file.suffix in {".json", ".csv", ".log", ".exit", ".sha256"}
                and file.name != "delivery.exit"
            ):
                copy_file(file, DEST / "out" / file.name)
        for name in [
            "REPORT.md",
            "README.md",
            "requirements-runtime.txt",
            "pyrightconfig.json",
        ]:
            if (W / name).exists():
                copy_file(W / name, DEST / name)
        (DEST / "out/delivery.exit").write_text("0\n")
        print("交付复制完成", flush=True)


if __name__ == "__main__":
    main()
