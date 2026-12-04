"""第 2.5 版的独立入口；旧数据、模型与报告均只读保留。"""
from release_config import path as release_path
import argparse
import os
import subprocess
import sys

def reuse_comparisons():
    from pathlib import Path
    from train.sft.unified_v2_protocol import LOCAL, dump, load
    old = Path(str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2'))
    if load(old / 'live-jobs.json') != load(LOCAL / 'live-jobs.json'):
        raise ValueError('旧版600局对照清单不同，禁止复用')
    for job in load(LOCAL / 'live-jobs.json'):
        for relative in ('eval/v1/live', 'live/out/baseline'):
            source = old / relative / job['key']
            if not load(source / 'result.json')['complete']:
                raise ValueError(f'旧对照不完整：{source}')
            target = LOCAL / relative / job['key']
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(source, target_is_directory=True)
    dump(LOCAL / 'comparison-reuse.json', {'source': str(old), 'jobs': 600, 'read_only': True})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'runtime', 'freeze', 'control', 'finalize', 'curves'), required=True)
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    os.environ.update({'STS2_UNIFIED_ROOT': str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2-unfiltered'), 'STS2_UNIFIED_GPUS': '0,1,2,3', 'STS2_UNIFIED_PUBLISH': 'outputs/training-27b/unified-v2-unfiltered', 'STS2_UNIFIED_REPORT': 'log/27B统一训练_第2.5版.md', 'STS2_CURVE_ROOT': str(release_path('TRAIN_WORK', 'local/train') / 'unified-curves-unfiltered'), 'STS2_CURVE_PUBLISH': 'outputs/training-27b/unified-curves-unfiltered', 'STS2_CURVE_V2': str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2-unfiltered'), 'STS2_CURVE_REUSE_V1': str(release_path('TRAIN_WORK', 'local/train') / 'unified-curves-v1'), 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
    if args.stage == 'freeze':
        subprocess.run([str(release_path('TRAIN_PYTHON', 'train/sft27b/.venv/bin/python') / ''), '-c', 'from train.sft.unified_v2_control import freeze; freeze()'], check=True)
        return
    if args.stage == 'curves':
        for name in ('protocol', 'train_tokens', 'control', 'publish', 'finalize'):
            subprocess.run([sys.executable, '-u', '-m', f'train.sft.unified_curve_{name}'], check=True)
        return
    module = {'prepare': 'unified_v2_data', 'runtime': 'unified_v2_runtime', 'control': 'unified_v2_control', 'finalize': 'unified_v2_finalize'}[args.stage]
    command = [sys.executable, '-u', '-m', f'train.sft.{module}']
    if args.stage == 'prepare':
        command += ['--workers', str(args.workers)]
    elif args.stage == 'control':
        command[0] = str(release_path('TRAIN_PYTHON', 'train/sft27b/.venv/bin/python') / '')
        command += ['all']
    subprocess.run(command, check=True)
    if args.stage == 'runtime':
        reuse_comparisons()
if __name__ == '__main__':
    main()
