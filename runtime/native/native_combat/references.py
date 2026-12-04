"""只提取原300开局的对照结局及证据哈希，避免复制整个训练评测目录。"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root = release_path('REFERENCES_LOCAL_UNIFIED_V2', 'local/unified-v2')
    jobs = json.loads(a.jobs.read_text())
    rows = []
    for job in jobs:
        row = {"job": job}
        for name, base in [
            ("alphadefect", root / "eval/final/live"),
            ("teacher", root / "live/out/baseline"),
        ]:
            path = base / job["key"] / "result.json"
            data = path.read_bytes()
            result = json.loads(data)
            assert result["complete"], str(path)
            row[name] = {
                k: result.get(k)
                for k in (
                    "win",
                    "floor",
                    "seconds",
                    "model_requests",
                    "usage",
                    "complete",
                    "native_steps",
                    "combat_steps",
                )
            }
            row[name] |= {
                "source": str(path),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        rows.append(row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {
                    level: sum(
                        r[name]["win"] for r in rows if r["job"]["ascension"] == level
                    )
                    for level in (0, 5, 10)
                }
                for name in ("alphadefect", "teacher")
            }
        )
    )


if __name__ == "__main__":
    main()
