"""在真实原生建局后探测七个游戏 UI 入口；危险调用使用独立宿主。"""

import argparse
import json
import os
from pathlib import Path
from typing import Any

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--dotnet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--invoke-map", action="store_true")
    args = parser.parse_args()
    os.environ["STS2_NATIVE_ROOT"] = str(args.native_root.resolve())
    os.environ["LIVE_DOTNET"] = str(args.dotnet.resolve())
    from runtime.native.strategic_json_host import JsonHost

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for character in CHARACTERS:
        host = JsonHost("ui-" + character, dll=args.host.resolve(), root=args.out.resolve() / "hosts", timeout=1800)
        try:
            host.request({"op": "reset", "seed": "UI-CAPABILITIES", "character": character, "ascension": 0, "obs_format": 19})
            rows.append({"character": character, **host.json("ui_capabilities")})
        finally:
            host.close()
        (args.out / "result.json").write_text(json.dumps(rows, indent=2) + "\n")
    trials = []
    if args.invoke_map:
        for character in CHARACTERS:
            host = JsonHost("map-" + character, dll=args.host.resolve(), root=args.out.resolve() / "hosts", timeout=1800)
            trial: dict[str, Any] = {"character": character}
            try:
                host.request({"op": "reset", "seed": "UI-MAP-CALL", "character": character, "ascension": 0, "obs_format": 19})
                trial["result"] = host.json("ui_probe")
            except (RuntimeError, TimeoutError) as error:
                trial["error"] = type(error).__name__
            finally:
                host.close()
                trial["returncode"] = host.process.returncode
            trials.append(trial)
            (args.out / "map-trials.json").write_text(json.dumps(trials, indent=2) + "\n")
    print(json.dumps({"runs": len(rows), "targets": sum(len(row["targets"]) for row in rows), "instances": sum(target["instance_available"] for row in rows for target in row["targets"]), "map_trials": len(trials)}))


if __name__ == "__main__":
    main()
