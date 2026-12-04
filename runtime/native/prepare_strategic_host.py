"""在独立宿主副本添加只读局外字段；原战斗评测宿主保持原件。"""

import shutil
from pathlib import Path

W = Path(__file__).resolve().parents[1]
src = W / "out/combat-host/engine"
dst = W / "out/strategic-host/engine"
shutil.copytree(
    src, dst, ignore=shutil.ignore_patterns("obj", "bin"), dirs_exist_ok=True
)
shutil.copyfile(W / "ours/StrategicBridge.cs", dst / "Sts2Headless/StrategicBridge.cs")
p = dst / "Sts2Headless/Server.cs"
s = p.read_text()
old = 'else if (op == "native_board") reply = CombatBridge.Board(run!, decision);'
assert s.count(old) == 1
s = s.replace(
    old,
    old
    + '\n                else if (op == "strategic_public") reply = StrategicBridge.Public(run!, decision);\n                else if (op == "strategic_checkpoint") reply = StrategicBridge.Checkpoint();\n                else if (op == "strategic_tools_enable") { StrategicBridge.ToolsEnabled = true; RewardsFlow.AutoRelics = false; decision = run!.GetDecision(); reply = System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(new { ok = true }); }\n                else if (op == "strategic_tools_disable") { StrategicBridge.ToolsEnabled = false; RewardsFlow.AutoRelics = true; decision = run!.GetDecision(); reply = System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(new { ok = true }); }',
)
p.write_text(s)
p = dst / "Sts2Headless/Engine/RunSession.cs"
s = p.read_text()
needle = '        return d;\n    }\n\n    /// <summary>卡住时补充的现场'
replacement = '''        if (StrategicBridge.ToolsEnabled && d.Kind != DecisionKind.Combat && d.Kind != DecisionKind.GameOver)
        {
            int originalCount = d.Choices.Count;
            AddPotionActions(d);
            AddPotionDiscards(d);
            var original = d.Choices.Take(originalCount).ToList();
            var extra = d.Choices.Skip(originalCount).Where(ch => !original.Any(old => (old.Kind, old.A, old.B, old.Key) == (ch.Kind, ch.A, ch.B, ch.Key))).DistinctBy(ch => (ch.Kind, ch.A, ch.B, ch.Key)).ToList();
            d.Choices.Clear();
            d.Choices.AddRange(original);
            d.Choices.AddRange(extra);
        }
        return d;
    }

    /// <summary>卡住时补充的现场'''
assert s.count(needle) == 1
p.write_text(s.replace(needle,replacement))
p = dst / "Sts2Headless/Engine/RewardsFlow.cs"
s = p.read_text()
needle = "            attempted.Add(choice);"
assert s.count(needle) == 1
p.write_text(s.replace(needle,"            if (!StrategicBridge.ToolsEnabled || choice is not CardReward) attempted.Add(choice);"))
print(dst)
