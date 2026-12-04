"""独立工作区入口：仅导入本任务快照与冻结只读依赖。"""

import os
import sys
from pathlib import Path

from release_config import path as release_path

W = release_path('NATIVE_ROOT', 'local/native')
PROFILE = os.environ.get("LIVE_PROFILE", "native")
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
    PYTHONDONTWRITEBYTECODE="1",
)
sys.dont_write_bytecode = True
sys.path.insert(0, str(W / "project"))
sys.path.insert(0, str(W / "deps"))
sys.path.append(str(W / "out/combat-runtime/python"))
sys.path.extend(p for p in os.environ.get('STS2_EXTRA_PYTHONPATH', '').split(os.pathsep) if p)
if PROFILE == "xver":
    os.environ["STS2_CONTENT_OLD"] = "1"
    sys.path.insert(0, str(W / "out/xver-runtime/python"))
else:
    backend_root = W / "out/combat-runtime"
    backend_python = backend_root / "python" if (backend_root / "python-source-manifest.json").is_file() else W / "upstream/python"
    sys.path.insert(0, str(release_path('ALPHA_PYTHON', str(backend_python))))
ROLES = {
    "DEFECT": ("student_e_v165018.pt", 19),
    "REGENT": ("regent_student_e8.pt", 20),
    "SILENT": ("silent_ema_v26428.pt", 23),
    # v0.111.0 宿主使用原生格式22；新版网络由固定Python后端兼容旧帧。
    "IRONCLAD": ("ironclad_ema_v24782.pt", 22),
    "NECROBINDER": ("necrobinder_raw_v25875.pt", 22),
}


def load_network(role):
    import torch
    if PROFILE != "xver":
        from sts2env import gamever
        gamever.GAME_VERSION = "v0.111.0"
    from sts2rl.model import ModelConfig, PolicyValueNet, load_state

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    path = W / "out/weights" / ROLES[role][0]
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).eval()
    if PROFILE == "xver":
        # 两套发布网络的load_state签名不同，按当前profile的已加载模块取函数。
        loader = sys.modules["sts2rl.model"].load_state
        loader(net, blob["state"], blob.get("content_names"))
    else:
        load_state(net, blob["state"], blob.get("content_names"))
    net.requires_grad_(False)
    return net


def infer(net, obs):
    import numpy as np
    import torch
    from sts2rl.features import Ragged, collate_ragged

    assert not obs.tok_priv.any()
    with torch.inference_mode():
        x = collate_ragged(
            Ragged.from_obs([obs], np.array([1])), attend=net.cfg.macro_attend
        ).to("cpu")
        logits, _ = net(x)
        return int(logits.argmax(-1).item())


def host_for(key):
    from strategic_json_host import JsonHost

    return JsonHost(
        key,
        dll=W / f"out/strategic-host-v8/{PROFILE}/Sts2Headless.dll",
        root=W / "out/hosts",
    )
