"""本地打包训练与评测原件，排除凭据和编译缓存，再复制到共享盘校验。"""
import gzip
import json
import tarfile
from pathlib import Path

from train.sft.checkpoint_publish import manifest, publish
from train.sft.unified_data import LOCAL, PUBLISH, load

PRIVATE_NAMES = {'key', 'api-key', 'api_key', 'secrets'}


def safe_member(info):
    return None if any(part in PRIVATE_NAMES for part in Path(info.name).parts) else info


def contains_secret(path, secret):
    stream = gzip.GzipFile(filename=path, mode='rb') if path.name.endswith('.gz') else path.open('rb')
    with stream:
        tail = b''
        while chunk := stream.read(1 << 20):
            if secret in tail + chunk:
                return True
            tail = chunk[-len(secret):]
    return False


def pack(destination, members, secret):
    for source, _ in members:
        paths = source.rglob('*') if source.is_dir() else [source]
        for path in paths:
            if not path.is_file() or any(part in PRIVATE_NAMES for part in path.parts):
                continue
            if secret and path.suffix in ('.json', '.jsonl', '.log', '.md', '.path', '.txt', '.gz') and contains_secret(path, secret):
                raise ValueError(f'归档源含凭据，停止发布：{path}')
    with tarfile.open(destination, 'w:gz', compresslevel=3, dereference=True) as archive:
        for source, name in members:
            archive.add(source, arcname=name, filter=safe_member)


def main():
    if not (LOCAL / 'ALL-DONE').exists():
        raise ValueError('训练与全部评测完成后才能发布')
    out = LOCAL / 'delivery'
    out.mkdir(exist_ok=True)
    key = LOCAL / 'live/service/key'
    secret = key.read_bytes().strip() if key.exists() else b''
    training = ['features.pkl', 'raw.pkl', 'data-stats.json', 'isolation.json', 'planned.json', 'DATA-FROZEN']
    inputs = ['eval-targets.jsonl', 'eval-target-counts.json', 'live-jobs.json', 'combat-300.json',
              'evaluation-protocol.json', 'combat-preflight.json']
    pack(out / 'training-data.tar.gz', [(LOCAL / name, 'data/' + name) for name in training], secret)
    pack(out / 'evaluations.tar.gz', [(LOCAL / 'eval', 'eval'), (LOCAL / 'split', 'evaluation-inputs/split-index')] + [
        (LOCAL / name, 'evaluation-inputs/' + name) for name in inputs], secret)
    jobs = load(LOCAL / 'live-jobs.json')
    pack(out / 'teacher-live.tar.gz', [(LOCAL / 'live/out/baseline' / j['key'], 'teacher-live/' + j['key']) for j in jobs], secret)
    attempts = [(LOCAL / 'live/out/attempts/llm' / j['key'], 'failed-attempts/' + j['key'])
                for j in jobs if (LOCAL / 'live/out/attempts/llm' / j['key']).exists()]
    if attempts:
        pack(out / 'failed-attempts.tar.gz', attempts, secret)
    logs = [(LOCAL / mode, mode) for mode in ('smoke', 'formal')]
    # 检查点已独立发布；归档只纳入曲线、回执、配置和日志。
    small = []
    for directory, name in logs:
        small.extend((p, 'logs/' + name + '/' + p.name) for p in directory.iterdir() if p.is_file())
    names = ['checks.json', 'ruff-final.log', 'tests-final.log', 'basedpyright-final.log', 'eta.json',
             'initial.json', 'final-adapter.path', 'smoke.log', 'smoke-controller.log', 'formal.log',
             'formal-controller.log', 'evaluation.log', 'verification.json', 'gpu-final.csv']
    small.extend((LOCAL / name, 'logs/' + name) for name in names)
    for name in ('evaluate-controller.log', 'post-training-cleanup.json', 'interface-verification.json', 'capture-preflight.json'):
        if (LOCAL / name).exists():
            small.append((LOCAL / name, 'logs/' + name))
    small.extend((path, 'logs/' + path.name) for path in LOCAL.glob('*-failure-attempt-*.json'))
    budget_proof = LOCAL / 'capture-preflight/budget-game/result.json'
    if budget_proof.exists():
        small.append((budget_proof, 'logs/budget-preflight.json'))
    small.extend((LOCAL / 'live/ours' / name, 'runtime-overrides/' + name)
                 for name in ('live_game.py', 'strategic_json_host.py'))
    pack(out / 'logs.tar.gz', small, secret)
    (out / 'README.md').write_text(
        '# 统一训练第一版产物\n\n'
        '包含最终训练样本与掩码、固定评测输入及金标、起点和末步完整评测、300局老师原件、选定开局的历史失败尝试和运行日志；'
        '不含服务密钥、编译缓存和旧数据草稿。\n\n'
        'evaluation-inputs仅供评测，禁止进入训练。formal/step-*检查点在归档目录的上一级。\n', encoding='utf-8')
    (out / 'report.md').write_text(Path('log/27B统一训练_第一版.md').read_text(), encoding='utf-8')
    summary = {'files': {name: value for name, value in manifest(out).items() if name != 'manifest.json'},
               'training_features_sha256': load(LOCAL / 'isolation.json')['features_sha256'],
               'data_archive': 'training-data.tar.gz', 'evaluation_archive': 'evaluations.tar.gz',
               'teacher_games': 300, 'model_games': 600, 'model_battles': 600, 'credentials_included': False}
    (out / 'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    files = publish(out, PUBLISH / 'artifacts')
    (LOCAL / 'publication.json').write_text(json.dumps({'verified': True, 'destination': str(PUBLISH / 'artifacts'),
                                                      'files': files}, ensure_ascii=False, indent=2) + '\n')
    print('产物归档已复制并完成SHA256读回校验。')


if __name__ == '__main__':
    main()
