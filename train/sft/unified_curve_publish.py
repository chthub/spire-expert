"""打包本轮真实响应与轨迹，按存档压缩后共享盘SHA读回。"""

import fcntl
import shutil
import sys
import tarfile
import time
from pathlib import Path

from train.sft.checkpoint_publish import publish
from train.sft.combat_27b_data import digest
from train.sft.unified_curve_protocol import LOCAL, PUBLISH, dump, load


def archive(completed_only=False):
    if not completed_only and not (LOCAL / "ALL-DONE").exists():
        raise ValueError("曲线未全完成")
    stage = LOCAL / "archive-stage"
    stage.mkdir(exist_ok=True)
    secret = (LOCAL / "key").read_bytes().strip()
    models = load(LOCAL / "models.json")
    ids = ["initial", *[m["id"] for m in models]]
    if completed_only:
        completed = set(load(LOCAL / "summary.json")["records"]) | {"initial"}
        ids = [ident for ident in ids if ident in completed]
    for ident in ids:
        source = LOCAL / ident
        target = stage / f"{ident}.tar.gz"
        if target.exists():
            continue
        tmp = target.with_suffix(".partial")
        with tarfile.open(tmp, "w:gz", compresslevel=3) as archive:
            for p in sorted(source.rglob("*")):
                if not p.is_file() or p.is_symlink():
                    continue
                if p.suffix in (".log", ".json", ".jsonl") and secret in p.read_bytes():
                    raise ValueError(f"日志含密钥：{p}")
                archive.add(p, arcname=str(p.relative_to(LOCAL)), recursive=False)
        tmp.rename(target)
    if completed_only:
        dump(LOCAL / "archive-progress.json", {"completed": ids, "time": time.time()})
        return
    for name in (
        "protocol.json",
        "models.json",
        "targets.jsonl",
        "combat-100.json",
        "training-tokens.json",
        "summary.json",
        "curves.md",
    ):
        shutil.copyfile(LOCAL / name, stage / name)
    for p in LOCAL.glob("services-*.json"):
        shutil.copyfile(p, stage / p.name)
    for name in ("controller.log", "source-prefetch.log", "stop-to-use-free-gpus.json"):
        p = LOCAL / name
        if p.exists():
            if secret in p.read_bytes():
                raise ValueError(f"日志含密钥：{p}")
            shutil.copyfile(p, stage / p.name)
    code = stage / "code"
    code.mkdir(exist_ok=True)
    for p in Path("train/sft").glob("unified_curve_*.py"):
        shutil.copyfile(p, code / p.name)
    tests = code / "tests"
    tests.mkdir(exist_ok=True)
    for p in Path("tests").glob("test_unified_curve*.py"):
        shutil.copyfile(p, tests / p.name)
    plots = stage / "plots"
    if not plots.exists():
        shutil.copytree(LOCAL / "plots", plots)
    hashes = publish(stage, PUBLISH / "artifacts")
    dump(
        LOCAL / "publication.json",
        {
            "status": "verified",
            "sha256": hashes,
            "models": len(models),
            "subsets_sha256": digest(LOCAL / "targets.jsonl"),
        },
    )


def main(completed_only=False):
    # 后台预压缩与最终发布使用同一锁，已完成波次的原件不再写入。
    with (LOCAL / "archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        archive(completed_only)


if __name__ == "__main__":
    main("--completed-only" in sys.argv[1:])
