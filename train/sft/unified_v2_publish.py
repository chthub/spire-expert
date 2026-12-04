"""第二版只读归档：不复制密钥、模型缓存或旧版日志，逐文件SHA读回。"""

import argparse
import hashlib
import os
import shutil
from pathlib import Path

from train.sft.checkpoint_publish import manifest, publish
from train.sft.unified_v2_protocol import LOCAL, PUBLISH, REPORT, SOURCE, dump, load


def link_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with target.open("rb") as left, source.open("rb") as right:
            if (
                hashlib.file_digest(left, "sha256").hexdigest()
                != hashlib.file_digest(right, "sha256").hexdigest()
            ):
                raise ValueError(f"归档暂存文件不同：{target}")
        return
    try:
        os.link(source, target, follow_symlinks=False)
    except OSError:
        shutil.copyfile(source, target)


def artifacts():
    if not (LOCAL / "ALL-DONE").exists():
        raise ValueError("全套未完成，不归档")
    receipt = LOCAL / "publication.json"
    if receipt.exists():
        record = load(receipt)
        if manifest(PUBLISH / "artifacts") != record["sha256"]:
            raise ValueError("已发布归档发生变化")
        return record
    stage = LOCAL / "archive-stage"
    stage.mkdir(exist_ok=True)
    references = {}
    sources = []
    selected = {"features.pkl", "raw.pkl", "DATA-FROZEN", "ALL-DONE"}
    for source in LOCAL.iterdir():
        if source.name in (
            "publication.json",
            "report-summary.json",
            "finalizer.log",
        ) or source.name.endswith(".pid"):
            continue
        if source.is_file() and (
            source.name in selected
            or source.suffix in (".json", ".jsonl", ".log", ".path")
        ):
            # 清单符号链接只复制文件实值；不沿目录链接复制旧版模型或旧日志。
            sources.append((source.resolve(), stage / source.name))
    roots = [
        "formal",
        "smoke",
        "gradient-probe",
        "eval",
        "live/out/baseline",
        "live/out/hosts",
        "live/out/attempts",
        "live/ours",
        "live/project",
        "live/service/scripts",
    ]
    for name in roots:
        root = LOCAL / name
        if not root.exists():
            continue
        for folder, dirs, files in os.walk(root, followlinks=False):
            folder = Path(folder)
            for item in list(dirs):
                path = folder / item
                if path.is_symlink():
                    references[str(path.relative_to(LOCAL))] = str(path.resolve())
                    dirs.remove(item)
                elif item.startswith(("step-", "scratch-")) or item in (
                    "__pycache__",
                    ".git",
                ):
                    dirs.remove(item)
            for item in files:
                source = folder / item
                if source.is_symlink():
                    references[str(source.relative_to(LOCAL))] = str(source.resolve())
                    continue
                if item.endswith((".pyc", ".lock", ".partial")) or item == "key":
                    continue
                sources.append((source, stage / source.relative_to(LOCAL)))
    for source in Path("train/sft").glob("unified_v2_*.py"):
        sources.append((source, stage / "code" / source.name))
    for name in (
        "UNIFIED_V2.md",
        "unified_train.py",
        "unified_gpu.py",
        "unified_disk.py",
        "unified_gradient_probe.py",
        "unified_gradient_storage.py",
        "unified_resource_watch.py",
        "unified_combat_eval.py",
        "UNIFIED_V2_UNFILTERED.md",
        "unified_protocol.py",
        "unified_data.py",
        "unified_eval.py",
        "checkpoint_publish.py",
        "checkpoint_files.py",
    ):
        source = Path("train/sft") / name
        sources.append((source, stage / "code" / name))
    secret = (LOCAL / "live/service/key").read_bytes().strip()
    for source, target in sources:
        if (
            source.suffix in (".json", ".jsonl", ".log", ".md", ".py", ".path")
            and secret
            and secret in source.read_bytes()
        ):
            raise ValueError(f"检测到密钥，拒绝归档：{source}")
        link_file(source, target)
    dump(
        stage / "source-references.json",
        {
            "paths": references,
            "v1": str(SOURCE),
            "v1_initial": str(SOURCE / "eval/initial"),
            "v1_offline": str(SOURCE / "eval/final/offline.jsonl"),
            "v1_combat": str(SOURCE / "eval/final/combat"),
            "notes": "旧版原件只引用；本版新增轨迹及600局第二版轨迹实存。临时分词缓存与服务密钥不归档。",
        },
    )
    checkpoints = []
    for path in sorted((LOCAL / "formal").glob("step-*.publish.json")):
        item = load(path)
        if item["status"] != "verified":
            raise ValueError(f"检查点未验证：{path}")
        checkpoints.append(item)
    final = Path((LOCAL / "final-adapter.path").read_text().strip())
    if not any(Path(r["source"]).name == final.name for r in checkpoints):
        raise ValueError("末步检查点缺验证回执")
    dump(stage / "checkpoints-verified.json", checkpoints)
    hashes = publish(stage, PUBLISH / "artifacts")
    record = {
        "status": "verified",
        "destination": str(PUBLISH / "artifacts"),
        "files": len(hashes),
        "sha256": hashes,
        "checkpoints": len(checkpoints),
    }
    dump(receipt, record)
    return record


def report():
    if load(LOCAL / "publication.json")["status"] != "verified":
        raise ValueError("原件归档未通过")
    stage = LOCAL / "report-stage"
    stage.mkdir(exist_ok=True)
    for source in [
        REPORT,
        LOCAL / "report-summary.json",
        LOCAL / "verification.json",
        LOCAL / "resource-release.json",
        LOCAL / "publication.json",
    ]:
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copyfile(source, stage / source.name)
    hashes = publish(stage, PUBLISH / "report")
    dump(
        LOCAL / "report-publication.json",
        {
            "status": "verified",
            "destination": str(PUBLISH / "report"),
            "sha256": hashes,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("artifacts", "report"))
    args = parser.parse_args()
    {"artifacts": artifacts, "report": report}[args.mode]()
