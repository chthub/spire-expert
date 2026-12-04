"""两名新增角色各二十局 CPU 复核，不提供生产入口。"""

from release_config import path as release_path
import concurrent.futures
import json
import os
import sys
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='', STS2_CONTENT_OLD='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
X = release_path('STRATEGIC_REVISION7_CAPTURE_LOCAL_ALPHADEFECT_XVER2', 'local/alphadefect-xver2')
sys.path.insert(0, str(X / 'python'))
# 先载入格式 28 的协议与网络，避免旧宿主客户端覆盖模块搜索路径。
import strategic_collect as collect
import sts2env.protocol  # noqa: F401
import sts2rl.features
import sts2rl.model  # noqa: F401
import torch
from sts2rl.catalog import Catalog
from sts2rl.model import ModelConfig, PolicyValueNet, load_state, zero_new_vocab

W = Path(__file__).resolve().parents[1]
BASE = release_path('STRATEGIC_REVISION7_CAPTURE_LOCAL_LOCAL_STRATEGIC_REVISION7_CAPTURE40', 'local/local-strategic-revision7-capture40')
collect.BASE = BASE
collect.WORK = BASE / 'work'
collect.DLL = W / 'out/strategic-host-xver7/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
collect.ROLES = {'IRONCLAD': ('ironclad_ema_v24782.pt', 28), 'NECROBINDER': ('necrobinder_raw_v25875.pt', 28)}


def preload():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    for role, (filename, _) in collect.ROLES.items():
        blob = torch.load(X / 'out/weights' / filename, map_location='cpu', weights_only=False)
        net = PolicyValueNet(ModelConfig(**blob['config']['model'])).eval()
        load_state(net, blob['state'], blob.get('content_names'))
        old_n = blob.get('vocab_n') or 4096
        if old_n < Catalog().vocab_size:
            zero_new_vocab(net, old_n, Catalog().vocab_size)
        net.requires_grad_(False)
        collect.NETS[role] = net


def main():
    jobs = []
    for role, pool in [('IRONCLAD', 'R1'), ('NECROBINDER', 'RV1')]:
        seeds = json.loads((X / f'out/{pool}.json').read_text())['seeds'][:20]
        for seed in seeds:
            jobs.append({'key': f'review-{role}-{seed}', 'character': role, 'ascension': 10, 'seed': seed, 'loop_cut': True, 'stall_turns': 20})
    assert len(jobs) == 40
    collect.store(BASE / 'review40-panel.json', jobs)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=preload) as executor:
        for result in executor.map(collect.run_game, jobs):
            results.append(result)
            collect.store(BASE / 'capture-summary.json', results)
            print(json.dumps(result, ensure_ascii=False), flush=True)
    assert all(row['complete'] for row in results), results
    paired = [{**job, 'replay': str(BASE / 'raw' / job['key'] / 'replay.jsonl.gz'), 'expected_win': row['win'], 'expected_floor': row['floor']} for job, row in zip(jobs, results, strict=True)]
    collect.store(BASE / 'source150-panel.json', paired)


if __name__ == '__main__':
    main()
