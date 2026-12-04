"""复制冻结的第一版 harness；新日志、密钥与宿主均落到第二版本地目录。"""

import shutil

from train.sft.unified_v2_protocol import LOCAL, SOURCE, dump, load


def stage():
    source = (SOURCE / "live").resolve()
    target = LOCAL / "live"
    target.mkdir(exist_ok=True)
    for name in ("ours", "project"):
        destination = target / name
        if not destination.exists():
            shutil.copytree(
                source / name,
                destination,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
            )
    for name in ("deps", "upstream"):
        destination = target / name
        if not destination.exists():
            destination.symlink_to(source / name, target_is_directory=True)
    out = target / "out"
    out.mkdir(exist_ok=True)
    for name in (
        "dotnet",
        "game",
        "weights",
        "tokenizer",
        "strategic-host-v8",
        "strategic-host-xver7",
        "combat-host",
        "combat-runtime",
        "xver-runtime",
    ):
        destination = out / name
        if not destination.exists():
            destination.symlink_to(source / "out" / name, target_is_directory=True)
    for name in ("baseline", "hosts", "locks", "attempts"):
        (out / name).mkdir(exist_ok=True)
    for job in load(LOCAL / "live-jobs-original.json"):
        name = job["key"]
        directory = source / "out/baseline" / name
        if not load(directory / "result.json")["complete"]:
            raise ValueError(f"原老师轨迹不完整：{name}")
        destination = out / "baseline" / name
        if not destination.exists():
            destination.symlink_to(directory, target_is_directory=True)
        directory = SOURCE / "eval/final/live" / name
        destination = LOCAL / "eval/v1/live" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            destination.symlink_to(directory, target_is_directory=True)
    service = target / "service"
    service.mkdir(exist_ok=True)
    if not (service / "scripts").exists():
        shutil.copytree(
            source / "service/scripts",
            service / "scripts",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    (service / "cache").mkdir(exist_ok=True)
    dump(
        LOCAL / "runtime.json",
        {
            "source": str(source),
            "target": str(target),
            "copied": ["ours", "project", "service/scripts"],
            "read_only_reused": [
                "deps",
                "upstream",
                "native hosts",
                "game",
                "weights",
                "original 300 teacher and model logs",
            ],
            "private": [
                "service/key",
                "service/cache",
                "out/hosts",
                "out/baseline for added seeds",
                "eval",
            ],
        },
    )


if __name__ == "__main__":
    stage()
