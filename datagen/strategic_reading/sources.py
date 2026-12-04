"""冻结生产中的单局公开诊断，避免生产重跑移目录时读到半份输入。"""
import hashlib
import json
import shutil
from pathlib import Path

FILES = ('decisions.jsonl.gz', 'replay.jsonl.gz', 'native-result.json', 'battles.jsonl', 'terminal-public.json')


def diagnostic_folder(source, key):
    # 已归档attempt不会再由生产进程改写，优先读取完整的已完成快照。
    attempts = sorted((source / 'diagnostics-attempts' / key).glob('attempt-*'), reverse=True)
    candidates = [*attempts, source / 'diagnostics' / key]
    for folder in candidates:
        if all((folder / name).exists() for name in FILES[:4]):
            return folder
    raise FileNotFoundError('没有完整原生公开快照：' + key)


def freeze(source: Path, key: str, cache: Path):
    destination = cache / key
    if (destination / 'input-manifest.json').exists():
        return destination
    partial = cache / (key + '.partial')
    partial.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        folder = diagnostic_folder(source, key)
        try:
            manifest = {}
            for name in FILES:
                path = folder / name
                if path.exists():
                    shutil.copyfile(path, partial / name)
                    manifest[name] = hashlib.sha256((partial / name).read_bytes()).hexdigest()
                elif name in FILES[:4]:
                    raise FileNotFoundError(path)
                else:
                    (partial / name).unlink(missing_ok=True)
            if not all((partial / name).exists() for name in FILES[:4]):
                raise FileNotFoundError(key)
            (partial / 'input-manifest.json').write_text(json.dumps({'origin': str(folder), 'sha256': manifest}, ensure_ascii=False, indent=2))
            partial.rename(destination)
            return destination
        except FileNotFoundError:
            continue
    raise FileNotFoundError('生产重跑期间无法取得完整快照：' + key)
