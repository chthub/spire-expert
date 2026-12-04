"""适配器只读词表路径；不载入冻结桥的Rust扩展。"""

from release_config import path as release_path

import os
from pathlib import Path


def is_frozen():
    return False


def data_root():
    packaged = Path(__file__).resolve().parents[3] / "out/native-combat/assets"
    home = os.environ.get("NATIVE_COMBAT_HOME")
    local = (
        Path(home) / "assets"
        if home
        else (
            packaged
            if packaged.exists()
            else release_path('RUNTIME_PATHS_LOCAL_ASSETS', 'local/assets')
        )
    )
    fallback = release_path('RUNTIME_PATHS_LOCAL_COMBAT_RUNTIME', 'local/combat-runtime')
    return Path(
        os.environ.get(
            "NATIVE_COMBAT_ASSETS", str(local if local.exists() else fallback)
        )
    )
