"""只在解包运行时中启动原live_game，先确认独立源码读取保护已生效。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if os.environ.get("NATIVE_INDEPENDENT_AUDIT_PID") != str(os.getpid()):
    raise RuntimeError("独立部署读取保护未在当前进程生效")
ROOT = Path(os.environ["NATIVE_INDEPENDENT_ROOT"])
sys.path.insert(0, str(ROOT / "ours"))
output = Path(sys.argv[sys.argv.index("--out") + 1])
output.mkdir(parents=True, exist_ok=True)
(output / "main.pid").write_text(str(os.getpid()) + "\n")

if __name__ == "__main__":
    from live_game import main

    main()
