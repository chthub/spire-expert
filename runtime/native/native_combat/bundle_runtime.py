"""原子生成独立LV2运行时；仅单一归档写共享盘，不含服务密钥、27B权重或完整评测日志。"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path

RUNTIME = release_path('BUNDLE_RUNTIME_LOCAL_LIVE_RUN', 'local/native-runtime')
SOURCE = Path(__file__).resolve().parents[2]
DEFAULT = SOURCE / "out/native-combat-runtime-v2-2.tar.gz"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT)
    a = parser.parse_args()
    (RUNTIME / "out/native-combat/runtime-bundle.pid").write_text(
        str(os.getpid()) + "\n"
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise FileExistsError("保留已有归档，请指定新版本路径：" + str(a.out))
    secret = (RUNTIME / "out/native-combat/service/key").read_bytes().strip()
    assert len(secret) >= 16
    manifests = []
    top = [
        "project",
        "upstream",
        "deps",
        "out/game",
        "out/dotnet",
        "out/weights",
        "out/xver-runtime",
        "out/combat-runtime",
        "out/combat-host",
        "out/strategic-host-v8",
        "out/strategic-host-xver7",
        "out/tokenizer",
    ]
    native = [
        "hosts",
        "rust",
        "render-source",
        "assets",
        "live-jobs-v1.json",
        "opening-identity.json",
        "references.json",
        "source-manifest.json",
        "first-point.json",
        "repair-charge-fixture.json",
        "repair-entropy-fixture-v1.json",
        "baseline-600-completeness.json",
        "metrics-baseline-600-paired.json",
        "baseline-analysis.json",
        "baseline-analysis.md",
        "baseline-api-failure-audit.json",
        "formal/version.json",
        "formal-frozen-source-check.json",
    ]
    sources = [(RUNTIME / "ours", "ours")] + [(RUNTIME / name, name) for name in top]
    sources += [(SOURCE / "ours/native_combat", "ours/native_combat")]
    sources += [
        (RUNTIME / "out/native-combat" / name, "out/native-combat/" + name)
        for name in native
    ]
    sources += [
        (SOURCE / name, name) for name in ("README_NATIVE_COMBAT.md", "COMBAT_LLM.md")
    ]
    if (RUNTIME / "requirements-runtime.txt").exists():
        sources.append(
            (RUNTIME / "requirements-runtime.txt", "requirements-runtime.txt")
        )
    temporary = a.out.with_name(a.out.name + ".building")
    with tarfile.open(temporary, "w:gz", compresslevel=1, dereference=True) as archive:
        for source, relative in sources:
            print(time.strftime("%FT%T"), relative, flush=True)

            def filtering(info, base=source, prefix=relative):
                parts = Path(info.name).parts
                if set(parts) & {
                    "__pycache__",
                    ".git",
                    ".venv",
                    "node_modules",
                    "obj",
                    "bin",
                }:
                    return None
                if info.name.endswith((".pyc", ".pyo")) or Path(info.name).name in {
                    "key",
                    ".env",
                    "credentials",
                    "api_keys.json",
                }:
                    return None
                if prefix == "ours" and (
                    info.name == "ours/native_combat"
                    or info.name.startswith("ours/native_combat/")
                ):
                    return None
                if info.isfile():
                    actual = (
                        base / Path(info.name).relative_to(prefix)
                        if base.is_dir()
                        else base
                    )
                    digest = hashlib.sha256()
                    carry = b""
                    with actual.open("rb") as stream:
                        while block := stream.read(1024 * 1024):
                            if secret in carry + block:
                                raise RuntimeError(
                                    "发现密钥字节，拒绝归档:" + info.name
                                )
                            digest.update(block)
                            carry = block[-len(secret) :]
                    manifests.append(
                        {
                            "path": info.name,
                            "size": info.size,
                            "sha256": digest.hexdigest(),
                        }
                    )
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                return info

            archive.add(source, arcname=relative, filter=filtering)
        body = json.dumps(
            {
                "format": "native-combat-runtime-v2",
                "package": a.out.name,
                "files": manifests,
                "includes": [
                    "native_hosts",
                    "five_alphadefect_networks",
                    "frozen_rust",
                    "combat27b_render_source",
                    "strategic_harness",
                    "regression_fixtures",
                ],
                "excludes": [
                    "python_environments",
                    "27b_model_service",
                    "api_keys",
                    "full_evaluation_logs",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ).encode()
        metadata = tarfile.TarInfo("NATIVE_RUNTIME_MANIFEST.json")
        metadata.size = len(body)
        metadata.mtime = int(time.time())
        archive.addfile(metadata, io.BytesIO(body))
    temporary.replace(a.out)
    digest = hashlib.sha256()
    with a.out.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    meta = {
        "archive": str(a.out),
        "bytes": a.out.stat().st_size,
        "sha256": digest.hexdigest(),
        "files": len(manifests),
        "secret_scan": "passed",
    }
    (RUNTIME / "out/native-combat/runtime-bundle.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
