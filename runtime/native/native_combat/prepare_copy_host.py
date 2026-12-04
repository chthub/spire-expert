"""复制独立v0.111宿主并接入v0.113原地快照；不改正式评测宿主。"""

from __future__ import annotations

from release_config import path as release_path

import difflib
import hashlib
import json
import shutil
from pathlib import Path

ROOT = release_path('PREPARE_COPY_HOST_LOCAL_NATIVE', 'local/native')
SOURCE = release_path('PREPARE_COPY_HOST_LOCAL_ENGINE', 'local/engine')
CLONE = Path(
    "local/Clone"
)


def main():
    dest = ROOT / "engine"
    if dest.exists():
        raise FileExistsError("为保留诊断证据，不覆盖已有复制宿主:" + str(dest))
    shutil.copytree(SOURCE, dest, ignore=shutil.ignore_patterns("obj", "bin"))
    clone_dest = dest / "Sts2Headless/Engine/Clone"
    clone_dest.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in ("HeapSnapshot.cs", "ClonePolicy.cs", "TypeInit.cs", "ServeState.cs"):
        shutil.copy2(CLONE / name, clone_dest / name)
        manifest[name] = {
            "source": str(CLONE / name),
            "sha256": hashlib.sha256((CLONE / name).read_bytes()).hexdigest(),
        }
    shutil.copy2(
        Path(__file__).with_name("CopySolverBench.cs"),
        dest / "Sts2Headless/CopySolverBench.cs",
    )
    server = dest / "Sts2Headless/Server.cs"
    old = server.read_text()
    needle = (
        '                else if (op == "capture_poll") reply = CombatBridge.Poll();'
    )
    extra = """                else if (op == "copy_snapshot")
                {
                    int slot = req.TryGetProperty("slot", out var slotElement) ? slotElement.GetInt32() : 0;
                    var snapshot = HeapSnapshot.Capture(new ServeState(run, decision, labels, snapshots, inCombat, lastReset, tape, detailLogged));
                    CloneSlots.Put(slot, snapshot);
                    reply = JsonSerializer.SerializeToUtf8Bytes(new { slot, objects = snapshot.Objects, ms = snapshot.CaptureMs });
                }
                else if (op == "copy_restore")
                {
                    int slot = req.TryGetProperty("slot", out var slotElement) ? slotElement.GetInt32() : 0;
                    var snapshot = CloneSlots.Get(slot);
                    snapshot.Restore();
                    ((ServeState)snapshot.Extra[0]!).Load(ref run, ref decision, ref labels, ref snapshots, ref inCombat, ref lastReset, ref tape, ref detailLogged);
                    reply = Observation.Build(run!, decision!, labels).Serialize();
                }
                else if (op == "copy_drop")
                {
                    CloneSlots.Clear();
                    reply = JsonSerializer.SerializeToUtf8Bytes(new { ok = true });
                }
                else if (op == "cs_copy_bench") reply = CopySolverBench.Run();
                else if (op == "cs_rollout_bench") reply = CopySolverBench.Rollout();
"""
    assert old.count(needle) == 1
    new = old.replace(needle, extra + needle)
    server.write_text(new)
    (ROOT / "snapshot-port.patch").write_text(
        "".join(
            difflib.unified_diff(
                old.splitlines(True),
                new.splitlines(True),
                fromfile="a/Server.cs",
                tofile="b/Server.cs",
            )
        )
    )
    (ROOT / "clone-source-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps({"prepared": str(dest), "formal_host_unchanged": True}))


if __name__ == "__main__":
    main()
