"""一条命令构建到新目录，发布release子目录。其余参数转交build。"""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=Path('log/局外读页与读图题.md'))
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--exclusions', type=Path)
    parser.add_argument('--include-native-pilot', action='store_true')
    parser.add_argument('--split-manifest', type=Path)
    args, extra = parser.parse_known_args()
    shared = [item for key in ('weights', 'tokenizer', 'exclusions') if getattr(args, key) is not None for item in ('--' + key, str(getattr(args, key)))]
    if args.output.exists():
        raise FileExistsError('版本目录必须不存在')
    args.output.mkdir(parents=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false', 'PYTHONDONTWRITEBYTECODE': '1'}
    subprocess.run([sys.executable, '-m', 'datagen.strategic_reading.build', '--source', str(args.source), '--output', str(args.output / 'stage'), *shared, *(['--split-manifest', str(args.split_manifest)] if args.split_manifest else []), *extra], env=env, check=True)
    subprocess.run([sys.executable, '-m', 'datagen.strategic_reading.finalize', '--source', str(args.source), '--stage', str(args.output / 'stage'), '--output', str(args.output / 'release'), '--report', str(args.report), *shared], env=env, check=True)
    subprocess.run([sys.executable, '-m', 'datagen.strategic_reading.vocab_complete', '--source', str(args.source), '--release', str(args.output / 'release'), '--report', str(args.report), *shared, *(['--include-native-pilot'] if args.include_native_pilot else [])], env=env, check=True)
    subprocess.run([sys.executable, '-m', 'datagen.strategic_reading.maps_complete', '--source', str(args.source), '--release', str(args.output / 'release'), '--report', str(args.report), *shared], env=env, check=True)
    subprocess.run([sys.executable, '-m', 'datagen.strategic_reading.repair', '--source', str(args.source), '--release', str(args.output / 'release'), '--report', str(args.report), *(['--tokenizer', str(args.tokenizer)] if args.tokenizer else [])], env=env, check=True)
    subprocess.run([sys.executable, '-m', 'datagen.strategic_reading.fields_complete', '--source', str(args.source), '--release', str(args.output / 'release'), '--report', str(args.report), *shared], env=env, check=True)
    subprocess.run([sys.executable, '-m', 'datagen.strategic_reading.schema_census', '--source', str(args.source), '--release', str(args.output / 'release')], env=env, check=True)
    subprocess.run([sys.executable, '-m', 'datagen.strategic_reading.styles', '--release', str(args.output / 'release'), '--report', str(args.report), *(['--tokenizer', str(args.tokenizer)] if args.tokenizer else [])], env=env, check=True)
    (args.output / 'README.md').write_text('# 局外读页与读图\n\n发布题库、数据说明与统计见 [release/README.md](release/README.md)。stage/保存候选阶段与核对记录。\n')


if __name__ == '__main__':
    main()
