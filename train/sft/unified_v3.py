"""第三版入口：prepare只做阶段A，train须另传独立审查后的冻结SHA。"""
from release_config import path as release_path
import argparse
import os
import subprocess
import sys
from train.sft.unified_v3_protocol import DATA, OUT, ROOT, dump
TRAIN_PYTHON = str(release_path('TRAIN_PYTHON', 'train/sft27b/.venv/bin/python') / '')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'train'), default='prepare')
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--reviewed-data-sha')
    args = parser.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', TORCHINDUCTOR_COMPILE_THREADS='4')
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == 'prepare':
        for module, extra in [('unified_v3_dagger', ['--workers', str(args.workers)]), ('unified_v3_data', []), ('unified_v3_audit', [])]:
            subprocess.run([sys.executable, '-u', '-m', 'train.sft.' + module, *extra], env=env, check=True)
        subprocess.run([TRAIN_PYTHON, '-u', '-m', 'train.sft.unified_v3_train', 'smoke'], env=env, check=True)
        subprocess.run([sys.executable, '-u', '-m', 'train.sft.unified_v3_delivery'], env=env, check=True)
        return
    if not args.reviewed_data_sha:
        raise ValueError('本次阶段A不授权开训；阶段B必须另行批准并指定--reviewed-data-sha')
    if args.reviewed_data_sha != (DATA / 'DATA-FROZEN').read_text().strip():
        raise ValueError('批准SHA与冻结数据不一致')
    from train.sft import unified_gpu
    if not unified_gpu.idle(list(range(8)), unified_gpu.snapshot(), unified_gpu.applications()):
        raise RuntimeError('8卡未全部空闲；不得触碰其他任务或GPU5主服务')
    dump(OUT / 'stage-b-approval.json', {'reviewed_data_sha256': args.reviewed_data_sha, 'explicit_stage_b_command': True})
    env['CUDA_VISIBLE_DEVICES'] = '0,1,2,3,4,5,6,7'
    subprocess.run([TRAIN_PYTHON, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=8', '-m', 'train.sft.unified_v3_train', 'formal', '--reviewed-data-sha', args.reviewed_data_sha], env=env, check=True)
if __name__ == '__main__':
    main()
