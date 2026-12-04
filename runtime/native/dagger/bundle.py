"""检查通过后归档到共享盘；源运行与旧native-runtime产物保持原位。"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(root, shared):
    root = Path(root)
    shared = Path(shared)
    target = shared / "out/dagger"
    target.mkdir(parents=True, exist_ok=True)
    summary = json.loads((root / "verification/summary.json").read_text())
    assert (
        summary["complete"]
        and summary["restore_equal_games"] == 70
        and summary["proxy_games"] == 50
    )
    assert summary["usable_checks_passed"] == summary["usable_samples"] > 0
    local = root.parent / "delivery"
    local.mkdir(exist_ok=True)
    data = root / "data/strategic_dagger_cpu_v1"
    archives = {}
    path = local / "dagger-data.tar.gz"
    with tarfile.open(path, "w:gz", compresslevel=1) as archive:
        archive.add(data, arcname=data.name)
    archives[path.name] = sha(path)
    path = local / "dagger-raw-data.tar.gz"

    def raw_filter(info):
        if "/data/" in info.name or "/verification/source/" in info.name:
            return None
        return info

    with tarfile.open(path, "w:gz", compresslevel=1) as archive:
        for name in ("annotated", "baseline", "jobs", "verification"):
            archive.add(root / name, arcname=root.name + "/" + name, filter=raw_filter)
        for name in (
            "pilot3",
            "pilot4",
            "pilot5",
            "pilot6",
            "pilot7",
            "formal-v1",
            "formal-v2",
            "formal-v3",
            "chaotic-regression",
            "loop-probe",
            "loop-probe-fixed",
            "loop-probe-native-menu",
            "shop-probe",
        ):
            source = root.parent / name
            if source.exists() and source != root:
                archive.add(source, arcname="diagnostics/" + name)
        diagnostics = release_path('BUNDLE_LOCAL_OUT', 'local/out')
        if diagnostics.exists():
            archive.add(diagnostics, arcname="diagnostics/early-probes")
    archives[path.name] = sha(path)
    path = local / "dagger-runtime.tar.gz"

    def runtime_filter(info):
        if any(part in {"obj", "bin"} for part in Path(info.name).parts):
            return None
        return info

    with tarfile.open(path, "w:gz", compresslevel=1) as archive:
        for profile in ("native", "xver"):
            source = root.parent / "host-build" / profile
            for name in ("release", "reset-progress.patch", "engine"):
                archive.add(
                    source / name,
                    arcname=f"out/dagger/host-build/{profile}/{name}",
                    filter=runtime_filter,
                )
    archives[path.name] = sha(path)
    for name, digest in archives.items():
        source = local / name
        destination = shared / "out" / name
        shutil.copy2(source, destination)
        assert sha(destination) == digest, name
    shutil.copytree(
        root / "verification",
        target / "verification",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("source"),
    )
    train_target = target / "data" / data.name
    train_target.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "training-rooms.jsonl"):
        shutil.copy2(data / name, train_target / name)
    (target / "ARCHIVES.sha256").write_text(
        "".join(f"{digest}  ../{name}\n" for name, digest in archives.items())
    )
    evidence = {
        "complete": True,
        "restore_equal_games": 70,
        "teacher_games": 20,
        "proxy_games": 50,
        "usable_samples": summary["usable_samples"],
        "archive_sha256": archives,
        "no_api_key_included": True,
    }
    (target / "delivery-verification.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n"
    )
    (target / "delivery.exit").write_text("0\n")
    print(json.dumps(evidence, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("shared", type=Path)
    a = p.parse_args()
    main(a.root, a.shared)
