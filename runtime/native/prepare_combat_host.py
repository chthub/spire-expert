"""Build inputs for evaluation instrumentation; never modify either upstream tree."""

import hashlib
import json
import shutil
from pathlib import Path

W = Path(__file__).resolve().parents[1]
SRC = W / "upstream/game-v0.111.0/engine"
DST = W / "out/combat-host/engine"
HELPER = Path(
    "local/Sts2Headless.dll"
)


def copy_file(src, dst):
    # Plain reads/writes avoid very slow server-side NFS copy offloads.
    Path(dst).write_bytes(Path(src).read_bytes())
    return str(dst)


def replace(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new))


def main():
    DST.mkdir(parents=True, exist_ok=True)
    for name in (
        "Directory.Build.props",
        "Directory.Build.targets",
        "game_version.txt",
    ):
        copy_file(SRC / name, DST / name)
    for name in ("Sts2Headless", "catalog"):
        shutil.copytree(
            SRC / name,
            DST / name,
            ignore=shutil.ignore_patterns("bin", "obj"),
            copy_function=copy_file,
            dirs_exist_ok=True,
        )
    project = DST / "Sts2Headless"
    copy_file(W / "ours/CombatBridge.cs", project / "CombatBridge.cs")
    helper_out = W / "out/combat-host/serializer/Sts2Headless.dll"
    helper_out.parent.mkdir(parents=True, exist_ok=True)
    copy_file(HELPER, helper_out)
    replace(
        project / "Bootstrap.cs",
        "        ActionTypes.Initialize();",
        "        ActionTypes.Initialize();\n        CombatBridge.Install();",
    )
    replace(
        project / "Server.cs",
        '                else if (op == "state")',
        """                else if (op == "capture_poll") reply = CombatBridge.Poll();
                else if (op == "native_board") reply = CombatBridge.Board(run!, decision);
                else if (op == "native_status") reply = CombatBridge.Status();
                else if (op == "state")""",
    )
    replace(
        project / "Engine/CombatSpec.cs",
        "    public string? PrevEncounter { get; set; }",
        """    public string? PrevEncounter { get; set; }
    public System.Text.Json.JsonElement? History { get; set; }
    public int? Floor { get; set; }
    public int? RoomId { get; set; }
    public int? NextRoomId { get; set; }
    public string? ParentEvent { get; set; }
    public Dictionary<string, string>? EncounterState { get; set; }""",
    )
    replace(
        project / "Engine/CombatSpec.cs",
        "        var encounter = PickEncounter(state, spec);\\n        await RunManager.Instance.EnterRoomDebug(encounter.RoomType, model: encounter.ToMutable(), showTransition: false);".replace(
            "\\n", "\n"
        ),
        """        var encounter = (EncounterModel)PickEncounter(state, spec).ToMutable();
        if (spec.EncounterState != null) encounter.LoadCustomState(spec.EncounterState);
        CombatBridge.PreparePractice(spec);
        await RunManager.Instance.EnterRoomDebug(encounter.RoomType, model: encounter, showTransition: false);""",
    )
    (W / "out/combat-host/provenance.json").write_text(
        json.dumps(
            {
                "serializer_source": str(HELPER),
                "serializer_sha256": hashlib.sha256(HELPER.read_bytes()).hexdigest(),
                "source_engine": str(SRC),
                "game_dll_sha256": hashlib.sha256(
                    (W / "out/game/sts2.dll").read_bytes()
                ).hexdigest(),
                "instrumentation": str(W / "ours/CombatBridge.cs"),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
