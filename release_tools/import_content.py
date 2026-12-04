"""从使用者自备的本地化导出构建本地内容；不提供游戏导出物。"""

import argparse
from pathlib import Path

from release_config import path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--localization-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=path("localization_output", "gamedb/raw/game_loc/v0.111.1"))
    args = parser.parse_args()
    from gamedb import import_game_loc

    import_game_loc.SRC = args.localization_export
    import_game_loc.OUT = args.output
    import_game_loc.main()


if __name__ == "__main__":
    main()
