"""独立 v11 局外宿主接入已核验的格式 28 观察器；不改原宿主。"""

from release_config import path as release_path
import shutil
from pathlib import Path

W = Path(__file__).resolve().parents[1]
src = release_path('PREPARE_STRATEGIC_XVER7_LOCAL_ENGINE', 'local/engine')
dst = W / 'out/strategic-host-xver7/engine'
shutil.copytree(W / 'out/strategic-host/engine', dst, ignore=shutil.ignore_patterns('bin', 'obj'), dirs_exist_ok=True)
for name in ('Observation.cs', 'ObservationOracle.cs', 'Vocab.cs'):
    shutil.copyfile(src / 'Sts2Headless/Engine' / name, dst / 'Sts2Headless/Engine' / name)
shutil.rmtree(dst / 'Sts2Headless/Engine/Obs')
shutil.copytree(src / 'Sts2Headless/Engine/Obs', dst / 'Sts2Headless/Engine/Obs')
shutil.copyfile(src / 'Sts2Headless/AbsentModels.cs', dst / 'Sts2Headless/AbsentModels.cs')
shutil.copytree(src / 'catalog', dst / 'catalog', dirs_exist_ok=True)
shutil.copyfile(release_path('PREPARE_STRATEGIC_XVER7_LOCAL_PROTOCOL_PY', 'local/protocol.py'), dst.parent / 'protocol28.py')
print(dst, flush=True)
