"""在独立宿主副本增加不推进游戏的原始观察接口，供所选动作概率记账。"""

from release_config import path as release_path
import shutil
from pathlib import Path

W = Path(__file__).resolve().parents[1]
ROOT = release_path('STRATEGIC_REVISION8_HOSTS_LOCAL_LOCAL_STRATEGIC_R8_HOSTS', 'local/local-strategic-r8-hosts')
for profile, source in [('native', W / 'out/strategic-host/engine'), ('xver', W / 'out/strategic-host-xver7/engine')]:
    target = ROOT / profile / 'engine'
    shutil.copytree(source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns('obj', 'bin'))
    path = target / 'Sts2Headless/Server.cs'
    text = path.read_text()
    needle = 'else if (op == "strategic_public") reply = StrategicBridge.Public(run!, decision);'
    assert text.count(needle) == 1
    text = text.replace(needle, needle + '\n                else if (op == "strategic_observation") reply = Observation.Build(run!, decision!, labels).Serialize();')
    path.write_text(text)
    print(target, flush=True)
