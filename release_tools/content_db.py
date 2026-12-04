"""从使用者 Steam 安装的 PCK 与程序集重建本地内容数据库。"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def export_install(game, alpha, sdk, output):
    game, alpha, sdk, output = (p.resolve() for p in (game, alpha, sdk, output))
    pcks = sorted(game.glob("*.pck"))
    if len(pcks) != 1:
        raise ValueError("An owned game installation is required: --game-dir must contain exactly one original .pck file.")
    assemblies = game / "data_sts2_windows_x86_64"
    if not assemblies.is_dir():
        assemblies = game
    for name in ("sts2.dll", "GodotSharp.dll", "0Harmony.dll"):
        if not (assemblies / name).is_file():
            raise FileNotFoundError(name)
    output.mkdir(parents=True, exist_ok=True)
    runtime = output / "runtime"
    local_game = runtime / "out/game"
    local_game.mkdir(parents=True, exist_ok=True)
    for source in assemblies.glob("*.dll"):
        dest = local_game / source.name
        if not dest.exists():
            dest.symlink_to(source)
    subprocess.run([sys.executable, "-I", str(alpha / "tools/extract_pck.py"), str(pcks[0]), str(local_game / "res"), "localization/eng/", "localization/zhs/", "localization/completion.json"], check=True)
    engine = output / "engine"
    if not engine.exists():
        subprocess.run([sys.executable, "-m", "release_tools.native_prepare", "--alpha", str(alpha), "--out", str(engine)], check=True)
    host = output / "host"
    subprocess.run([sys.executable, "-m", "release_tools.native_build", "--sdk", str(sdk), "--engine", str(engine), "--game-dir", str(local_game), "--out", str(host)], check=True)
    os.environ["STS2_NATIVE_ROOT"] = str(runtime)
    os.environ["LIVE_DOTNET"] = str(sdk / "dotnet")
    from runtime.native.strategic_json_host import JsonHost

    channel = JsonHost("content-export", dll=host / "Sts2Headless.dll", root=output / "hosts", timeout=1800)
    try:
        data = channel.json("content_export")
        channel.request({"op": "reset", "seed": "CONTENT-EXPORT-A10", "character": "IRONCLAD", "ascension": 10, "obs_format": 19})
        high = channel.json("content_export")
        high_monsters = {row["id"]: row for row in high["entities"] if row["category"] == "MONSTER"}
        for row in data["entities"]:
            if row["category"] == "MONSTER":
                match = high_monsters[row["id"]]
                row["ascension10"] = {key: match[key] for key in ("min_hp", "max_hp")}
    finally:
        channel.close()
    (output / "entities.native.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return data, local_game / "res/localization"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-dir", type=Path, required=True)
    parser.add_argument("--alpha", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Print the build plan and missing local inputs without extracting files or running a host")
    args = parser.parse_args()
    if args.dry_run:
        missing = [name for name, path in [("owned_game_installation", args.game_dir), ("pinned_AlphaDefect_checkout", args.alpha), ("dotnet_9_sdk", args.sdk)] if not path.is_dir()]
        print(json.dumps(dict(dry_run=True, status="requires_local_inputs" if missing else "inputs_present", missing=missing, steps=["extract local localization", "prepare pinned engine", "build local host", "export functional engine data", "write local database"])))
        return
    try:
        data, localization = export_install(args.game_dir, args.alpha, args.sdk, args.out)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    from release_tools.steam_tables import build

    counts = build(data, localization, args.out / "database")
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
