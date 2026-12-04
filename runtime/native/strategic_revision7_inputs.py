"""固定本轮推理、宿主、静态内容表与复核种子的输入证据。"""

from release_config import path as release_path
import hashlib
import json
from pathlib import Path

from strategic_json_host import W

OUT = W / 'out/strategic-pages/revision7/validation'
X = release_path('STRATEGIC_REVISION7_INPUTS_LOCAL_ALPHADEFECT_XVER2', 'local/alphadefect-xver2')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    files = [W / 'out/weights' / name for name in ('student_e_v165018.pt', 'regent_student_e8.pt', 'silent_ema_v26428.pt')]
    files += [X / 'out/weights' / name for name in ('ironclad_ema_v24782.pt', 'necrobinder_raw_v25875.pt')]
    files += [W / 'out/strategic-host/releases/v11/Sts2Headless.dll', W / 'out/strategic-host-xver7/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll', W / 'out/strategic-host-xver7/protocol28.py', release_path('STRATEGIC_REVISION7_INPUTS_LOCAL_CONTENT_PY', 'local/content.py'), release_path('STRATEGIC_REVISION7_INPUTS_LOCAL_CATALOG_JSON', 'local/catalog.json')]
    inputs = {str(path): digest(path) for path in files}
    jobs = json.loads(release_path('STRATEGIC_REVISION7_INPUTS_LOCAL_REVIEW40_PANEL_JSON', 'local/review40-panel.json').read_text())
    seeds = [{key: job[key] for key in ('key', 'character', 'ascension', 'seed')} for job in jobs]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'inputs.json').write_text(json.dumps({'host_game': 'v0.111.1', 'native_static_content': 'v0.111.0', 'new_role_weights': 'v0.113.1', 'new_role_environment': {'STS2_CONTENT_OLD': '1', 'CUDA_VISIBLE_DEVICES': '', 'obs_format': 28}, 'sha256': inputs}, ensure_ascii=False, indent=2) + '\n')
    (OUT / 'review40-seeds.json').write_text(json.dumps({'scope': 'xver2的R1/RV1前20个评测复核种子，不入训', 'selected': seeds}, ensure_ascii=False, indent=2) + '\n')
    print(f'{len(inputs)}个输入SHA256，{len(seeds)}个复核种子')


if __name__ == '__main__':
    main()
