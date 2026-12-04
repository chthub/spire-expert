"""统一训练控制：冻结数据、20步冒烟、正式训练后自动启动全套配对评测。"""

from release_config import path as release_path
import argparse
import hashlib
import json
import os
import pickle
import shutil
import signal
import subprocess
import time
from pathlib import Path

from train.sft.checkpoint_publish import checkpoint_dirs
from train.sft.combat_27b_data import digest
from train.sft.unified_data import LOCAL, load

REPO = Path(__file__).resolve().parents[2]
PYTHON = release_path('UNIFIED_CONTROL_LOCAL_PYTHON', 'local/python')
ENV = os.environ | {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5,6,7',
                    'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                    'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1',
                    'TMPDIR': str(LOCAL / 'tmp'), 'TORCHINDUCTOR_CACHE_DIR': str(LOCAL / 'kernel-cache'),
                    'TRITON_CACHE_DIR': str(LOCAL / 'triton-cache')}
for name in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
    ENV.pop(name, None)


def free_gpus():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                            check=True, capture_output=True, text=True)
    return not result.stdout.strip()


def gpu_preflight():
    while not free_gpus():
        print('GPU 有其它进程，等待空闲，不停止任何已有进程。', flush=True)
        time.sleep(60)
    subprocess.run(['nvidia-smi'], check=True)
    time.sleep(3)
    if not free_gpus():
        gpu_preflight()


def freeze():
    isolation = load(LOCAL / 'isolation.json')
    if any(isolation['overlap'].values()) or digest(LOCAL / 'features.pkl') != isolation['features_sha256']:
        raise ValueError('数据隔离或特征散列未通过')
    if not all(item['rows'] > 0 for item in isolation['sources'].values()):
        raise ValueError('有训练来源为空')
    total = sum(item['tokens'] for item in isolation['sources'].values())
    if not 74_500_000 <= total <= 75_500_000:
        raise ValueError(f'总 token 数不同于登记预算：{total}')
    for file in ('initial.json', 'eval-targets.jsonl', 'live-jobs.json', 'combat-300.json'):
        if not (LOCAL / file).is_file():
            raise FileNotFoundError(file)
    if len(load(LOCAL / 'live-jobs.json')) != 300 or len(load(LOCAL / 'combat-300.json')) != 300:
        raise ValueError('评测固定清单规模不同')
    planned = LOCAL / 'planned.json'
    if not planned.exists():
        from train.sft.combat_tools_stable_data import grouped_plan
        from train.sft.unified_train import complete_micro_batches

        with (LOCAL / 'features.pkl').open('rb') as stream:
            sources, _ = pickle.load(stream)
        lengths = [len(v['input_ids']) for group in sources.values() for v in group]
        plan = complete_micro_batches(part for step in grouped_plan(lengths, 1) for part in step)
        flattened = [index for step in plan for part in step for index in part]
        if sorted(flattened) != list(range(len(lengths))):
            raise ValueError('组批发生重复或丢行')
        planned.write_text(json.dumps({'updates': len(plan), 'rows': len(lengths),
                                      'plan_sha256': hashlib.sha256(json.dumps(plan, separators=(',', ':')).encode()).hexdigest(),
                                      'features_sha256': isolation['features_sha256']}, indent=2) + '\n')
    if load(planned)['features_sha256'] != isolation['features_sha256']:
        raise ValueError('组批登记与特征不同')
    marker = LOCAL / 'DATA-FROZEN'
    if marker.exists() and marker.read_text().strip() != isolation['features_sha256']:
        raise ValueError('已冻结数据发生变化')
    marker.write_text(isolation['features_sha256'] + '\n')


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'收到信号 {signum}')


def wait_managed(process):
    """中断时通知本次启动的进程组，让torchrun回收自己的rank。"""
    try:
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, process.args)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=240)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def distributed(mode):
    gpu_preflight()
    command = [str(PYTHON), '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=8',
               '-m', 'train.sft.unified_train', mode]
    with (LOCAL / f'{mode}.log').open('ab') as stream:
        process = subprocess.Popen(command, cwd=REPO, env=ENV, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        (LOCAL / f'{mode}-torchrun.pid').write_text(str(process.pid) + '\n')
        wait_managed(process)


def wait_publication(directory):
    for path in checkpoint_dirs(directory):
        receipt = directory / f'{path.name}.publish.json'
        while not receipt.exists():
            time.sleep(5)
        result = load(receipt)
        if result['status'] != 'verified':
            raise ValueError(result)


def smoke():
    freeze()
    distributed('smoke')
    done = load(LOCAL / 'smoke/done.json')
    if done['updates'] != 20:
        raise ValueError('冒烟未完成20次更新')
    wait_publication(LOCAL / 'smoke')
    rows = [json.loads(line) for line in (LOCAL / 'smoke/curve.jsonl').read_text().splitlines()]
    from statistics import median
    estimate = {'updates': done['planned'], 'smoke_median_seconds': median(r['seconds'] for r in rows),
                'estimated_train_hours': done['planned'] * median(r['seconds'] for r in rows) / 3600}
    (LOCAL / 'eta.json').write_text(json.dumps(estimate, indent=2) + '\n')


def formal():
    freeze()
    if load(LOCAL / 'smoke/done.json')['updates'] != 20:
        raise ValueError('正式训练要求完整冒烟')
    wait_publication(LOCAL / 'smoke')
    for path in checkpoint_dirs(LOCAL / 'smoke'):
        shutil.rmtree(path)
    distributed('formal')
    evaluate()


def evaluate():
    freeze()
    done = load(LOCAL / 'formal/done.json')
    if done['updates'] != load(LOCAL / 'planned.json')['updates']:
        raise ValueError('正式训练步数未完成')
    final = checkpoint_dirs(LOCAL / 'formal')[-1]
    (LOCAL / 'final-adapter.path').write_text(str(final) + '\n')
    # 训练进程全部退出后，评测使用八个独立副本；所有产物仍写本地。
    with (LOCAL / 'evaluation.log').open('ab') as stream:
        process = subprocess.Popen([str(PYTHON), '-m', 'train.sft.unified_eval', '--final', str(final)],
                                   cwd=REPO, env=ENV, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        (LOCAL / 'evaluation.pid').write_text(str(process.pid) + '\n')
        wait_managed(process)
    wait_publication(LOCAL / 'formal')
    (LOCAL / 'ALL-DONE').write_text(str(time.time()) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'formal', 'evaluate'))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / 'tmp').mkdir(exist_ok=True)
    (LOCAL / f'{args.mode}-controller.pid').write_text(str(os.getpid()) + '\n')
    try:
        {'smoke': smoke, 'formal': formal, 'evaluate': evaluate}[args.mode]()
    except Exception as error:
        (LOCAL / f'{args.mode}-failure.json').write_text(json.dumps({'error': repr(error), 'time': time.time()}) + '\n')
        raise


if __name__ == '__main__':
    main()
