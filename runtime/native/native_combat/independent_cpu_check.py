"""核验解包文件与独立CPU检查；源码模块必须来自解包树，外部仅允许Python安装环境。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    root = a.runtime.resolve()
    manifest = json.loads((root / "NATIVE_RUNTIME_MANIFEST.json").read_text())
    for row in manifest["files"]:
        path = root / row["path"]
        if (
            path.stat().st_size != row["size"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
        ):
            raise RuntimeError("解包文件SHA不符:" + row["path"])
    for key in (
        "NATIVE_COMBAT_HOME",
        "NATIVE_COMBAT_SOURCE",
        "NATIVE_COMBAT_ENGINE",
        "NATIVE_COMBAT_ASSETS",
    ):
        os.environ.pop(key, None)
    sys.path[:0] = [
        str(root / "ours/native_combat"),
        str(root / "upstream/game-v0.111.0/python"),
    ]
    # 移除验证器所在源码目录，导入待测模块时只能使用解包副本。
    original = Path(__file__).resolve().parent
    if not original.is_relative_to(root):
        sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != original]
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        [
            "test_bridge",
            "test_protocol",
            "test_metrics",
            "test_repairs",
            "test_scheduler",
            "test_report",
            "test_layout_source",
            "test_baseline_analysis",
        ]
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    import runtime_paths

    import import_state

    foreign = {}
    for name, module in tuple(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if not filename or name == "__main__":
            continue
        path = str(Path(filename).resolve())
        if (
            "local/sts2_wt" in path or path.startswith("local/native-runtime")
        ) and not path.startswith(str(root) + "/"):
            foreign[name] = path
        if (
            path.startswith("local/sts2")
            and "/site-packages/" not in path
        ):
            foreign[name] = path
    report = {
        "complete": result.wasSuccessful() and not foreign,
        "tests": result.testsRun,
        "files_verified": len(manifest["files"]),
        "foreign_source_modules": foreign,
        "native_home": str(import_state.NATIVE_HOME),
        "assets": str(runtime_paths.data_root()),
        "engine": import_state.engine.__file__,
    }
    if import_state.NATIVE_HOME != root / "out/native-combat":
        raise AssertionError("独立原生资源根未生效")
    if not str(import_state.engine.__file__).startswith(str(root) + "/"):
        raise AssertionError("Rust扩展借用了运行时以外文件")
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
    if not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
