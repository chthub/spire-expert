"""SDK解析卡住时，使用已安装的同版Roslyn和引用包编译独立宿主，避免访问工作负载解析器。"""

from __future__ import annotations

from release_config import path as release_path

import os
from pathlib import Path

ROOT = release_path('BUILD_COPY_DIRECT_LOCAL_NATIVE', 'local/native')
SDK = release_path('BUILD_COPY_DIRECT_LOCAL_DOTNET', 'local/dotnet')


def main():
    project = ROOT / "engine/Sts2Headless"
    packs = sorted(
        (SDK / "packs/Microsoft.NETCore.App.Ref").iterdir(),
        key=lambda p: tuple(map(int, p.name.split("."))),
    )
    pack = packs[-1]
    args = [
        "-nostdlib+",
        "-unsafe+",
        "-target:exe",
        "-optimize+",
        "-deterministic+",
        "-debug:portable",
        "-nullable:enable",
        "-langversion:latest",
        "-define:TRACE;RELEASE;NET;NET9_0;NETCOREAPP;NET5_0_OR_GREATER;NET6_0_OR_GREATER;NET7_0_OR_GREATER;NET8_0_OR_GREATER;NET9_0_OR_GREATER",
        f'-out:"{ROOT}/release/Sts2Headless.dll"',
    ]
    args += [f'-reference:"{file}"' for file in (pack / "ref/net9.0").glob("*.dll")]
    args += [
        f'-reference:"local/{name}.dll"'
        for name in ("sts2", "GodotSharp", "0Harmony")
    ]
    args += [
        f'-analyzer:"{file}"' for file in (pack / "analyzers/dotnet/cs").glob("*.dll")
    ]
    sources = [
        file
        for file in project.rglob("*.cs")
        if not {"bin", "obj"}.intersection(file.relative_to(project).parts)
    ]
    generated = project / "obj/Release/net9.0"
    sources += (
        list(generated.glob("*.GlobalUsings.g.cs"))
        + list(generated.glob("*.AssemblyInfo.cs"))
        + list(generated.glob(".NETCoreApp,Version=v9.0.AssemblyAttributes.cs"))
    )
    args += [f'"{file}"' for file in sources]
    rsp = ROOT / "direct-csc.rsp"
    rsp.write_text("\n".join(args) + "\n")
    (ROOT / "direct-csc.pid").write_text(str(os.getpid()) + "\n")
    compiler = SDK / "sdk/9.0.321/Roslyn/bincore/csc.dll"
    print(
        "sources",
        len(sources),
        "reference_pack",
        pack,
        "compiler",
        compiler,
        flush=True,
    )
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"
    os.execv(
        str(SDK / "dotnet"),
        [str(SDK / "dotnet"), "exec", str(compiler), "-noconfig", "@" + str(rsp)],
    )


if __name__ == "__main__":
    main()
