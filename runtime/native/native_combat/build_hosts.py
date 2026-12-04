"""从已验收隔离宿主复制构建，仅新增战斗内的显式弃瓶候选。"""

from release_config import path as release_path

import difflib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = release_path('BUILD_HOSTS_LOCAL_HOSTS', 'local/hosts')
for profile in ("native", "xver"):
    source = release_path('BUILD_HOSTS_LOCAL_HOST_BUILD', 'local/host-build') / profile / "engine"
    dest = ROOT / profile / "engine"
    shutil.copytree(
        source, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("obj", "bin")
    )
    file = dest / "Sts2Headless/Engine/RunSession.cs"
    old = file.read_text()
    needle = "        return d;\n    }\n\n    /// <summary>卡住时补充"
    assert old.count(needle) == 1
    new = old.replace(
        needle,
        "        if (StrategicBridge.ToolsEnabled && d.Kind == DecisionKind.Combat) AddPotionDiscards(d);\n"
        + needle,
    )
    file.write_text(new)
    (ROOT / profile / "combat-discard.patch").write_text(
        "".join(
            difflib.unified_diff(
                old.splitlines(True),
                new.splitlines(True),
                fromfile="a/Engine/RunSession.cs",
                tofile="b/Engine/RunSession.cs",
            )
        )
    )
    release = ROOT / profile / "release"
    subprocess.run(
        [
            "local/dotnet",
            "build",
            str(dest / "Sts2Headless/Sts2Headless.csproj"),
            "-c",
            "Release",
            "-o",
            str(release),
            "-p:Sts2GameDir=local/game",
            "--nologo",
            "-m:1",
            "-p:UseSharedCompilation=false",
        ],
        check=True,
    )
    shutil.copytree(source / "catalog", release / "catalog", dirs_exist_ok=True)
    config = release / "Sts2Headless.runtimeconfig.json"
    body = json.loads(config.read_text())
    p = body["runtimeOptions"]["configProperties"]
    p["Sts2GameDir"] = "out/game"
    p["Sts2Vocab"] = f"out/native-combat/hosts/{profile}/release/catalog/vocab.txt"
    p["Sts2NoDownsideRelics"] = (
        f"out/native-combat/hosts/{profile}/release/catalog/no_downside_relics.txt"
    )
    config.write_text(json.dumps(body, indent=2) + "\n")
print(json.dumps({"complete": True, "root": str(ROOT)}))
