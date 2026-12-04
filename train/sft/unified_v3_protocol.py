"""第三版：数据与准备产物独立，正式训练必须另行批准。"""
from release_config import path as release_path
import json
import os
from pathlib import Path
ROOT = Path(str(release_path('TRAIN_WORK', 'local/train') / 'unified-v3'))
DATA = Path(os.environ.get('STS2_V3_DATA', str(release_path('DATA_ROOT', 'data') / 'unified_v3')))
OUT = release_path('V3_OUTPUT', 'outputs/training-27b/unified-v3')
V2 = Path(str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2'))
V25 = Path(str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2-unfiltered'))
DAGGER = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_dagger_v2model-filtered-v1'))
INITIAL = V2 / 'formal/step-012017'
MAX_LENGTH = 16384
CONFIG = {'world_size': 8, 'microbatches_per_update': 8, 'micro_token_budget': 4096, 'lora_r': 64, 'lora_alpha': 128, 'target_modules': 'all-linear', 'peak_lr': 0.0001, 'floor_lr': 1e-05, 'warmup_fraction': 0.05, 'scheduler': 'cosine', 'clip_grad_norm': 1.0, 'save_every': 1000, 'optimizer_reset': True, 'scheduler_reset': True, 'minimum_server_free_gib': 10, 'keep_local_verified_checkpoints': 0, 'requires_independent_data_review': True}

def load(path):
    return json.loads(Path(path).read_text())

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)
