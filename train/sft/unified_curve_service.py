"""八个单卡副本同时挂载两份存档；保持既有vLLM参数。"""

from release_config import path as release_path

import importlib.util
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from train.sft.combat_27b_data import digest
from train.sft.unified_curve_protocol import LOCAL, V2, dump
from train.sft.unified_v2_control import descendant

BASE = release_path('UNIFIED_CURVE_SERVICE__LOCAL_SHARE_STS2_FORMAL_6PLUS6_R2', 'local/sts2-formal-6plus6-r2')
_validation = {"done": False}


def frozen_service():
    name = "curve_frozen_service"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, V2 / "live/service/scripts/local_vllm_service.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def wait_free(module, minimum):
    while True:
        snapshot = module.gpu_snapshot()
        free = sorted(g for g, (_, used) in snapshot.items() if used <= 128)
        if len(free) >= minimum:
            return free
        time.sleep(20)


def own_process_count(root):
    pairs = [
        list(map(int, line.split()))
        for line in subprocess.check_output(
            ["ps", "-eo", "pid=,ppid="], text=True
        ).splitlines()
    ]
    owned = {root}
    while True:
        extra = {pid for pid, parent in pairs if parent in owned} - owned
        if not extra:
            return len(owned)
        owned |= extra


class Services:
    def __init__(self, models):
        self.models = models
        self.gpus = []
        self.uuids = set()
        self.started = 0.0
        self.ready = 0.0
        self.children = []
        self.logs = []
        self.mapping = {}
        self.module = frozen_service()
        self.local = LOCAL / "service"
        self.local.mkdir(exist_ok=True)
        self.key = LOCAL / "key"
        if not self.key.exists():
            self.key.write_text(secrets.token_hex(24))
            self.key.chmod(0o600)
        self.secret = self.key.read_text().strip()
        for name in ("model", "rootfs"):
            target = self.local / name
            if not target.exists():
                target.symlink_to(BASE / name, target_is_directory=True)
        (self.local / "image-id").write_text((BASE / "image-id").read_text())

    def prepare(self, model):
        source = Path(model["source"])
        target = LOCAL / "adapter-cache" / model["id"]
        target.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            old = source / name
            new = target / name
            if not new.exists():
                tmp = new.with_suffix(".copying")
                shutil.copyfile(old, tmp)
                tmp.rename(new)
            expected = digest(old)
            if digest(new) != expected:
                raise ValueError(f"本地LoRA缓存不同：{model['id']}/{name}")
            hashes[name] = expected
        dump(target / "source.json", {"source": str(source), "sha256": hashes})
        return target

    def start(self):
        wait_free(self.module, len(self.models))
        if not _validation["done"]:
            self.module.validate(
                self.local, (BASE / "image-id").read_text().strip(), 1 << 30
            )
            _validation["done"] = True
        minors = self.module.device_minors()
        adapters = {m["id"]: self.prepare(m) for m in self.models}
        self.gpus = wait_free(self.module, len(self.models))
        snapshot = self.module.gpu_snapshot()
        self.uuids = {snapshot[g][0] for g in self.gpus}
        self.started = time.time()
        for slot, gpu in enumerate(self.gpus):
            model = self.models[
                min(slot * len(self.models) // len(self.gpus), len(self.models) - 1)
            ]
            port = 19980 + gpu
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
            scratch = self.local / f"scratch-{os.getpid()}-{gpu}-{time.time_ns()}"
            scratch.mkdir(mode=0o700)
            argv, env = self.module.sandbox(
                self.local,
                adapters[model["id"]],
                self.key,
                scratch,
                gpu,
                minors[snapshot[gpu][0]],
                port,
            )
            env["TORCHINDUCTOR_COMPILE_THREADS"] = "2"
            cpus = sorted(os.sched_getaffinity(0))
            cpus = (cpus + cpus)[gpu * 12 % len(cpus) :][:12]
            logfile = LOCAL / model["id"] / f"service-gpu{gpu}-{time.time_ns()}.log"
            logfile.parent.mkdir(exist_ok=True)
            with logfile.open("xb") as stream:
                p = subprocess.Popen(
                    ["taskset", "-c", ",".join(map(str, cpus)), *argv],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            self.children.append((p, scratch, gpu))
            self.logs.append(logfile)
            self.mapping.setdefault(model["id"], []).append(
                f"http://127.0.0.1:{port}/v1"
            )
        ready = set()
        deadline = time.monotonic() + 7200
        while len(ready) < len(self.gpus):
            self.check()
            for gpu in self.gpus:
                if self.module.healthy(19980 + gpu, self.secret):
                    ready.add(gpu)
            if time.monotonic() > deadline:
                raise TimeoutError("曲线服务未全部就绪")
            time.sleep(3)
        self.ready = time.time()
        dump(
            LOCAL / f"services-{time.time_ns()}.json",
            {
                "started": self.started,
                "ready": self.ready,
                "mapping": self.mapping,
                "tensor_parallel": 1,
                "replicas": len(self.gpus),
                "physical_gpus": self.gpus,
                "flags": self.module.FLAGS,
            },
        )
        return self

    def check(self):
        for p, _, gpu in self.children:
            if p.poll() is not None:
                raise RuntimeError(f"曲线GPU{gpu}服务退出：{p.returncode}")
        apps = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader",
            ],
            text=True,
        )
        foreign = []
        for line in apps.splitlines():
            uuid, value = (v.strip() for v in line.split(","))
            pid = int(value)
            if (
                uuid in self.uuids
                and Path(f"/proc/{pid}").exists()
                and not descendant(pid, os.getpid())
            ):
                foreign.append(pid)
        if foreign:
            raise RuntimeError(f"其它GPU任务出现，停止自己的服务后等待重试：{foreign}")
        if own_process_count(os.getpid()) > 92:
            raise RuntimeError("曲线任务进程数超过96")

    def stop(self):
        for p, _, _ in self.children:
            if p.poll() is None:
                p.terminate()
        for p, scratch, _ in self.children:
            try:
                p.wait(timeout=90)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=30)
            if scratch.is_dir():
                shutil.rmtree(scratch)
        self.children = []
        for model in self.models:
            cached = LOCAL / "adapter-cache" / model["id"]
            if cached.is_dir():
                shutil.rmtree(cached)

    def __enter__(self):
        try:
            return self.start()
        except BaseException:
            self.stop()
            raise

    def __exit__(self, *_):
        self.stop()
