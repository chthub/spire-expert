"""仅将已验收服务的副本卡号映射到4、5，其他参数沿用第二版。"""
from release_config import path as release_path
import builtins
import os
from typing import Any
import importlib.util
from pathlib import Path
path = Path(str(release_path('VLLM_SERVICE', 'scripts/local_vllm_service.py') / ''))
spec = importlib.util.spec_from_file_location('local_vllm_service', path)
assert spec is not None and spec.loader is not None
module: Any = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = module
spec.loader.exec_module(module)
gpu_ids = [int(x) for x in os.environ.get('DAGGER_GPU_IDS', '0,1').split(',')]
module.range = lambda *args: gpu_ids if args == (2,) else builtins.range(*args)
if __name__ == '__main__':
    raise SystemExit(module.main())
