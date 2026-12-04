"""隔离宿主reset时清除跨局发现记录，保持与全新进程相同的初始档案。"""

from release_config import path as release_path

import difflib
import json
import shutil
import subprocess
from pathlib import Path

OUT = release_path('BUILD_HOSTS_LOCAL_HOST_BUILD', 'local/host-build')
SDK = "local/dotnet"
for profile in ("native", "xver"):
    source = release_path('BUILD_HOSTS_LOCAL_LOCAL_STRATEGIC_R8_HOSTS', 'local/local-strategic-r8-hosts') / profile / "engine"
    dest = OUT / profile / "engine"
    shutil.copytree(
        source, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("bin", "obj")
    )
    server = dest / "Sts2Headless/Server.cs"
    before = server.read_text()
    needle = "run = null; decision = null;"
    assert before.count(needle) == 1
    after = before.replace(
        needle,
        needle
        + "\n                        // 分支重建从空发现记录开始；全解锁仍由HeadlessRun提供。\n                        MegaCrit.Sts2.Core.Saves.SaveManager.Instance.Progress = new MegaCrit.Sts2.Core.Saves.ProgressState();\n                        StrategicBridge.ToolsEnabled = false;",
    )
    random_ops = """else if (op == "dagger_rng")
                {
                    reply = JsonSerializer.SerializeToUtf8Bytes(MegaCrit.Sts2.Core.Random.Rng.Chaotic.ToSerializable(), MegaCrit.Sts2.Core.Saves.JsonSerializationUtility.Options);
                }
                else if (op == "dagger_rng_restore")
                {
                    var saved = JsonSerializer.Deserialize<MegaCrit.Sts2.Core.Saves.SerializableRng>(req.GetProperty("value").GetRawText(), MegaCrit.Sts2.Core.Saves.JsonSerializationUtility.Options)!;
                    MegaCrit.Sts2.Core.Random.Rng.Chaotic.LoadFromSerializable(saved);
                    reply = JsonSerializer.SerializeToUtf8Bytes(new { ok = true });
                }
                else if (op == "state")"""
    assert after.count('else if (op == "state")') == 1
    after = after.replace('else if (op == "state")', random_ops)
    server.write_text(after)
    (OUT / profile / "reset-progress.patch").write_text(
        "".join(
            difflib.unified_diff(
                before.splitlines(True),
                after.splitlines(True),
                fromfile="a/Server.cs",
                tofile="b/Server.cs",
            )
        )
    )
    release = OUT / profile / "release"
    subprocess.run(
        [
            SDK,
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
    config_path = release / "Sts2Headless.runtimeconfig.json"
    config = json.loads(config_path.read_text())
    properties = config["runtimeOptions"]["configProperties"]
    properties["Sts2GameDir"] = "out/game"
    properties["Sts2Vocab"] = (
        f"out/dagger/host-build/{profile}/release/catalog/vocab.txt"
    )
    properties["Sts2NoDownsideRelics"] = (
        f"out/dagger/host-build/{profile}/release/catalog/no_downside_relics.txt"
    )
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    shutil.copytree(source / "catalog", release / "catalog", dirs_exist_ok=True)
    for name in ("sts2.dll", "GodotSharp.dll", "0Harmony.dll"):
        shutil.copy2(release_path('BUILD_HOSTS_LOCAL_GAME', 'local/game') / name, release / name)
print(json.dumps({"complete": True, "root": str(OUT)}))
