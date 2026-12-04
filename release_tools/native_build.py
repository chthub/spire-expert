"""使用自备游戏引用程序集与固定上游源码编译宿主；不启动游戏。"""

import argparse
import json
import os
import subprocess
from pathlib import Path


def version(path):
    return tuple(int(part) for part in path.name.split(".") if part.isdigit())


def find_assembly(root, name):
    direct = root / name
    if direct.is_file():
        return direct
    matches = list(root.rglob(name))
    if len(matches) != 1:
        raise ValueError(f"需要唯一的 {name}，找到 {len(matches)} 个；请指定包含引用程序集的目录")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True, help="包含 dotnet、sdk、packs 的 .NET 9 安装根")
    parser.add_argument("--engine", type=Path, required=True, help="已应用本仓库补丁的 AlphaDefect engine 目录")
    parser.add_argument("--game-dir", type=Path, required=True, help="Steam 游戏的引用程序集目录")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mixed-audit", action="store_true")
    parser.add_argument("--strategic-variant", choices=["native-runtime", "hybrid-policy"], default="native-runtime")
    args = parser.parse_args()
    sdk, engine, output = args.sdk.resolve(), args.engine.resolve(), args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    own = list((repo / "runtime/native").glob("*.cs")) + list((repo / "runtime/native/native_combat").glob("*.cs"))
    if args.mixed_audit:
        own.append(repo / "runtime/native/variants/hybrid-policy/MixedAudit.cs")
    if args.strategic_variant != "native-runtime":
        own = [p for p in own if p.name != "StrategicBridge.cs"]
        own.append(repo / "runtime/native/variants" / args.strategic_variant / "StrategicBridge.cs")
    replace_names = {p.name for p in own}
    sources = [p for p in (engine / "Sts2Headless").rglob("*.cs") if not {"bin", "obj"}.intersection(p.parts) and p.name not in replace_names] + own
    compiler = sorted((sdk / "sdk").iterdir(), key=version)[-1] / "Roslyn/bincore/csc.dll"
    packs = [p for p in (sdk / "packs/Microsoft.NETCore.App.Ref").iterdir() if (p / "ref/net9.0").is_dir()]
    pack = sorted(packs, key=version)[-1]
    usings = output / "HostGlobalUsings.cs"
    usings.write_text("\n".join("global using " + namespace + ";" for namespace in ["System", "System.Collections.Generic", "System.IO", "System.Linq", "System.Net.Http", "System.Threading", "System.Threading.Tasks"]) + "\n")
    arguments = ["-nostdlib+", "-unsafe+", "-target:exe", "-optimize+", "-deterministic+", "-nullable:enable", "-langversion:latest", "-parallel-", "-define:TRACE;RELEASE;NET;NET9_0;NETCOREAPP;NET5_0_OR_GREATER;NET6_0_OR_GREATER;NET7_0_OR_GREATER;NET8_0_OR_GREATER;NET9_0_OR_GREATER", f'-out:"{output / "Sts2Headless.dll"}"']
    arguments += [f'-reference:"{p}"' for p in sorted((pack / "ref/net9.0").glob("*.dll"))]
    arguments += [f'-reference:"{find_assembly(args.game_dir, name)}"' for name in ("sts2.dll", "GodotSharp.dll", "0Harmony.dll")]
    arguments += [f'-analyzer:"{p}"' for p in sorted((pack / "analyzers/dotnet/cs").glob("*.dll"))]
    arguments += [f'"{p}"' for p in sorted(sources) + [usings]]
    response = output / "compile.rsp"
    response.write_text("\n".join(arguments) + "\n")
    environment = dict(os.environ, DOTNET_PROCESSOR_COUNT="2", DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_CLI_HOME=str(output / "dotnet-home"), NUGET_PACKAGES=str(output / "nuget"), TMPDIR=str(output), CUDA_VISIBLE_DEVICES="")
    result = subprocess.run([str(sdk / "dotnet"), "exec", str(compiler), "-noconfig", "@" + str(response)], env=environment, check=False)
    (output / "build-summary.json").write_text(json.dumps({"returncode": result.returncode, "sources": len(sources), "own_sources": len(own), "target": "net9.0", "game_started": False}, indent=2) + "\n")
    if result.returncode:
        raise SystemExit(result.returncode)
    (output / "Sts2Headless.runtimeconfig.json").write_text(json.dumps({"runtimeOptions": {"tfm": "net9.0", "framework": {"name": "Microsoft.NETCore.App", "version": "9.0.0"}, "configProperties": {"Sts2GameDir": str(args.game_dir.resolve()), "Sts2GameVersion": "v0.111.0", "Sts2Vocab": str(engine / "catalog/vocab.txt"), "Sts2NoDownsideRelics": str(engine / "catalog/no_downside_relics.txt")}}}, indent=2) + "\n")
    catalog_link = output / "catalog"
    if not catalog_link.exists():
        catalog_link.symlink_to(engine / "catalog", target_is_directory=True)
    print(json.dumps({"compiled_sources": len(sources), "own_sources": len(own), "game_started": False}))


if __name__ == "__main__":
    main()
