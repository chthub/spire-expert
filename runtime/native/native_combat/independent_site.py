"""独立部署验收的sitecustomize：禁止读原运行时/外部worktree源码，密钥只允许显式单文件。"""

from __future__ import annotations

import atexit
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ["NATIVE_INDEPENDENT_ROOT"]).resolve()
KEY = Path(os.environ["NATIVE_INDEPENDENT_KEY_FILE"]).resolve()
LOG = ROOT / "out/independent-audit"
LOG.mkdir(parents=True, exist_ok=True)
BLOCKED = []


def forbidden(value):
    if not isinstance(value, (str, bytes)):
        return False
    path = str(Path(os.fsdecode(value)).resolve())
    if path == str(KEY) or path.startswith(str(ROOT) + "/"):
        return False
    if (
        "/.venv/" in path
        or "/site-packages/" in path
        or path.startswith("local/alphadefect-xver/venv/")
    ):
        return False
    return path.startswith(
        (
            "local/native-runtime/",
            "local/local/sts2_wt/",
            "",
            "local/hybrid-policy/",
            "local/alphadefect-xver/python/",
        )
    )


def save(final=False):
    foreign = {
        name: filename
        for name, module in tuple(sys.modules.items())
        if isinstance(filename := getattr(module, "__file__", None), str)
        and not (
            name in {"torch.ops", "torch.classes"}
            and not Path(filename).is_absolute()
            and not Path(filename).is_file()
        )
        and forbidden(filename)
    }
    (LOG / f"{os.getpid()}.json").write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "final": final,
                "root": str(ROOT),
                "blocked": BLOCKED,
                "foreign_modules": foreign,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    return foreign


def audit(event, args):
    if event == "open" and args and forbidden(args[0]):
        BLOCKED.append(os.fsdecode(args[0]))
        save()
        raise PermissionError("独立验收禁止外部源码/运行时读取:" + os.fsdecode(args[0]))


initial = save()
if initial:
    raise RuntimeError("sitecustomize之前已导入外部源码")
sys.addaudithook(audit)
os.environ["NATIVE_INDEPENDENT_AUDIT_PID"] = str(os.getpid())
atexit.register(lambda: save(final=True))
