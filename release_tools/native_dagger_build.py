"""复制本地已准备构建树，增加检查点RPC并编译；上游目录保持只读。"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

RNG_RPC = '''else if (op == "dagger_rng")
                {
                    reply = JsonSerializer.SerializeToUtf8Bytes(MegaCrit.Sts2.Core.Random.Rng.Chaotic.ToSerializable(), MegaCrit.Sts2.Core.Saves.JsonSerializationUtility.Options);
                }
                else if (op == "dagger_rng_restore")
                {
                    var saved = JsonSerializer.Deserialize<MegaCrit.Sts2.Core.Saves.SerializableRng>(req.GetProperty("value").GetRawText(), MegaCrit.Sts2.Core.Saves.JsonSerializationUtility.Options)!;
                    MegaCrit.Sts2.Core.Random.Rng.Chaotic.LoadFromSerializable(saved);
                    reply = JsonSerializer.SerializeToUtf8Bytes(new { ok = true });
                }
                else if (op == "state")'''


def patch_server(text: str) -> str:
    reset = 'run = null; decision = null;'
    branch = 'else if (op == "state")'
    markers = ['op == "dagger_rng"', 'op == "dagger_rng_restore"', 'SaveManager.Instance.Progress = new MegaCrit.Sts2.Core.Saves.ProgressState();', 'StrategicBridge.ToolsEnabled = false;']
    if text.count(reset) != 1 or text.count(branch) != 1:
        raise ValueError('检查点RPC补丁要求固定版本的Server.cs')
    if all(text.count(marker) == 1 for marker in markers[:3]) and markers[3] in text.split(reset, 1)[1]:
        return text
    if any(marker in text for marker in markers[:3]):
        raise ValueError('检查点RPC补丁不完整，拒绝叠加')
    text = text.replace(reset, reset + '\n MegaCrit.Sts2.Core.Saves.SaveManager.Instance.Progress = new MegaCrit.Sts2.Core.Saves.ProgressState();\n StrategicBridge.ToolsEnabled = false;')
    return text.replace(branch, RNG_RPC)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--sdk', type=Path, required=True)
    p.add_argument('--game-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    source, work = a.engine.resolve(), a.work.resolve()
    if work == source or work.is_relative_to(source) or source.is_relative_to(work):
        raise ValueError('源树与独立构建树必须互不包含')
    patched = patch_server((source/'Sts2Headless/Server.cs').read_text())
    shutil.copytree(source, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns('bin', 'obj'))
    server = work/'Sts2Headless/Server.cs'
    server.write_text(patched)
    subprocess.run([sys.executable, '-m', 'release_tools.native_build', '--engine', str(work), '--sdk', str(a.sdk), '--game-dir', str(a.game_dir), '--out', str(a.out)], check=True)


if __name__ == '__main__':
    main()
