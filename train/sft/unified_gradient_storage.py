"""保留真实完整梯度、收紧小样本存储；不触及训练参数或模型检查点。"""

from release_config import path as release_path

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from train.sft.checkpoint_publish import publish
from train.sft.unified_v2_protocol import LOCAL, PUBLISH, dump, load


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    if LOCAL.name != 'unified-v2-unfiltered':
        raise ValueError('仅处理本轮新梯度诊断，不触碰旧模型')
    sample = LOCAL / 'gradient-probe/gradient-sample.pt'
    home = release_path('UNIFIED_GRADIENT_STORAGE__LOCAL_SHARE_STS2_TRAIN_UNIFIED_V2_UNFILTERED_GRADIENT', 'local/sts2-train/unified-v2-unfiltered-gradient')
    home.mkdir(parents=True, exist_ok=True)
    full = home / 'full-gradients.pt'
    if not full.exists():
        if sample.stat().st_size < 1_000_000:
            raise ValueError('未找到带完整底层storage的原始诊断文件')
        temporary = home / 'full-gradients.pt.partial'
        expected = digest(sample)
        shutil.copyfile(sample, temporary)
        if digest(temporary) != expected:
            raise ValueError('完整梯度迁移校验失败，保留原件')
        temporary.rename(full)
    expected = digest(full)
    proof = load(LOCAL / 'gradient-probe/gradient-equivalence.json')
    with zipfile.ZipFile(full) as archive:
        storages = sorted((i for i in archive.infolist() if '/data/' in i.filename), key=lambda i: int(i.filename.rsplit('/', 1)[1]))
        hashes = []
        for item in storages:
            hasher = hashlib.sha256()
            with archive.open(item) as stream:
                while block := stream.read(8 << 20):
                    hasher.update(block)
            hashes.append(hasher.hexdigest())
        if hashes != proof['gradient_sha256']:
            raise ValueError('完整storage与实际梯度SHA不同')
    record: dict[str, object] = {'status': 'verified', 'full_file': str(full), 'full_file_sha256': expected, 'gradient_sha256': hashes, 'elements_per_gradient': [i.file_size // 4 for i in storages], 'reason': 'PyTorch保存256元素视图时保留了三份完整底层storage；完整原件迁移至另一块本地盘并保留，再以clone生成真正的小样本。', 'training_unchanged': True}
    dump(LOCAL / 'gradient-storage-reference.json', record)
    dump(home / 'gradient-storage-reference.json', record)
    shutil.copyfile(LOCAL / 'gradient-probe/gradient-equivalence.json', home / 'gradient-equivalence.json')
    # 已逐字节校验保留完整本地原件，才能释放server盘上的冗余诊断。
    if sample.exists() and sample.stat().st_size > 1_000_000:
        if digest(sample) != expected:
            raise ValueError('待释放诊断文件身份改变')
        sample.unlink()
    print(json.dumps({'phase': 'full_storage_preserved', 'local': str(full)}), flush=True)
    import torch

    values = torch.load(full, weights_only=True, mmap=True, map_location='cpu')
    compact = {name: value.clone() for name, value in values.items()}
    temporary = sample.with_suffix('.compact.partial')
    torch.save(compact, temporary)
    if temporary.stat().st_size > 1_000_000:
        raise ValueError('小样本仍超过1MB')
    temporary.replace(sample)
    record['compact_bytes'] = sample.stat().st_size
    dump(LOCAL / 'gradient-storage-reference.json', record)
    dump(home / 'gradient-storage-reference.json', record)
    (home / 'README.md').write_text('# 四卡真实完整梯度\n\n保留单卡参考、同卡重复、四卡累积三份完整FP32 storage，SHA与原梯度核验逐一一致。`torch.load(full, weights_only=True, mmap=True)`所得字典值为256元素视图；对每个value执行`value.as_strided((value.untyped_storage().nbytes() // value.element_size(),), (1,), storage_offset=0)`可读取完整梯度。此文件用于诊断复验，不是模型权重或训练输入。\n')
    shutil.copyfile(Path(__file__).with_name('unified_gradient_probe.py'), home / 'unified_gradient_probe.py')
    hashes = publish(home, PUBLISH / 'four-gpu-gradient-storage')
    dump(LOCAL / 'gradient-storage-publication.json', {'status': 'verified', 'sha256': hashes})


if __name__ == '__main__':
    main()
