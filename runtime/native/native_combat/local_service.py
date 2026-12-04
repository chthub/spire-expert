"""从已核验的 vLLM 镜像根目录和本地权重缓存分批启动副本。"""

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from scripts.local_weight_cache import GIB, atomic_json, check_space

OPENER = build_opener(ProxyHandler({}))
SHARDS = re.compile(r"Loading safetensors checkpoint shards[^\r\n]*?\|\s*(\d+)/(\d+)")
GRAPHS = re.compile(r"Capturing CUDA graphs[^\r\n]*?\|\s*(\d+)/(\d+)")
MILESTONES = (
    "Starting to load model",
    "Loading weights took",
    "Model loading took",
    "Loading LoRA",
    "Using cache directory",
    "Dynamo bytecode transform time",
    "Compiling a graph",
    "torch.compile took",
    "Available KV cache memory",
    "GPU KV cache size",
    "Graph capturing finished",
    "init engine (profile",
    "Application startup complete",
)
FLAGS = (
    "--dtype",
    "bfloat16",
    "--language-model-only",
    "--tensor-parallel-size",
    "1",
    "--max-model-len",
    "32768",
    "--max-num-seqs",
    "32",
    "--max-num-batched-tokens",
    "16384",
    "--gpu-memory-utilization",
    "0.90",
    "--attention-backend",
    "FLASHINFER",
    "--attention-config",
    '{"use_trtllm_attention":false}',
    "--enable-prefix-caching",
    "--mamba-cache-mode",
    "align",
    "--enable-chunked-prefill",
    "--reasoning-parser",
    "qwen3",
    "--safetensors-load-strategy",
    "eager",
    "--enable-lora",
    "--max-loras",
    "1",
    "--max-lora-rank",
    "64",
    "--lora-modules",
    "mixed27b=/adapter",
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "qwen3_xml",
)


def docker_preflight(path=Path("/var/lib/docker")):
    """共享 Docker 后端必须保留原有安全线；本地后端完全不写 Docker 盘。"""
    check_space(path, 0, GIB)


@dataclass
class Startup:
    start: float
    last: float
    counts: dict[str, int] = field(default_factory=dict)

    def observe(self, text, now):
        for key, value in self.evidence(text).items():
            if value > self.counts.get(key, 0):
                self.counts[key] = value
                self.last = now

    @staticmethod
    def evidence(text):
        counts = {}
        for label, pattern in (("shards", SHARDS), ("graphs", GRAPHS)):
            counts[label] = max((int(n) for n, _ in pattern.findall(text)), default=0)
        counts.update({name: 1 for name in MILESTONES if name in text})
        return counts

    def timeout(self, now, idle, total):
        if now - self.start >= total:
            return "启动总时限"
        if now - self.last >= idle:
            return "启动有效进度停滞"
        return None


def healthy(port, secret):
    try:
        req = Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer " + secret},
        )
        with OPENER.open(req, timeout=2) as rsp:
            return any(
                r["id"] == "mixed27b" and r["root"] == "/adapter"
                for r in json.load(rsp)["data"]
            )
    except (URLError, TimeoutError, ConnectionError, ValueError, KeyError):
        return False


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(local, image, reserve):
    check_space(local, 0, reserve)
    if (local / "image-id").read_text().strip() != image or not (
        local / "rootfs/usr/local/bin/vllm"
    ).is_file():
        raise ValueError("本地镜像根目录与冻结镜像不同")
    model = local / "model"
    m = json.loads((model / "cache-manifest.json").read_bytes())
    expected = m["sha256"]
    index = json.loads((model / "model.safetensors.index.json").read_bytes())
    required = set(index["weight_map"].values()) | {
        "model.safetensors.index.json",
        "config.json",
        "tokenizer.json",
    }
    if not required <= expected.keys() or model.stat().st_mode & 0o222:
        raise ValueError("权重缓存不完整或发布目录可写")
    for name, checksum in expected.items():
        path = model / name
        if path.is_symlink() or path.stat().st_mode & 0o222 or digest(path) != checksum:
            raise ValueError(f"权重缓存损坏或可写：{name}")
    return digest(model / "cache-manifest.json")


def sandbox(local, adapter, key, scratch, gpu, minor, port):
    argv = [
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--ro-bind",
        str(local / "rootfs"),
        "/",
        "--bind",
        str(scratch),
        "/tmp",
        "--proc",
        "/proc",
        "--ro-bind",
        "/sys",
        "/sys",
        "--tmpfs",
        "/run",
        "--dev",
        "/dev",
        "--tmpfs",
        "/dev/shm",
        "--ro-bind",
        str(local / "model"),
        "/model",
        "--ro-bind",
        str(adapter),
        "/adapter",
        "--ro-bind",
        str(key),
        "/run/task-key",
        "--chdir",
        "/tmp",
    ]
    for name in (f"nvidia{minor}", "nvidiactl", "nvidia-uvm", "nvidia-uvm-tools"):
        node = "/dev/" + name
        argv.extend(["--dev-bind", node, node])
    driver_release = (
        Path("/lib64/libcuda.so.1").resolve().name.removeprefix("libcuda.so.")
    )
    for lib in (
        "libcuda.so.1",
        "libnvidia-ml.so.1",
        "libnvidia-ptxjitcompiler.so.1",
        "libnvidia-nvvm.so.4",
        f"libnvidia-gpucomp.so.{driver_release}",
    ):
        src = Path("/lib64") / lib
        if src.is_file():
            argv.extend(["--ro-bind", str(src), f"/run/driver/{lib}"])
    argv.extend(
        (
            "--",
            "/bin/bash",
            "-ec",
            (
                'mkdir -p "$HOME"; read -r VLLM_API_KEY </run/task-key || true; '
                '[[ -n $VLLM_API_KEY ]]; export VLLM_API_KEY; exec "$@"'
            ),
            "serve",
            "vllm",
            "serve",
            "/model",
            "--served-model-name",
            "qwen3.8-27b",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            *FLAGS,
        )
    )
    env = {
        "PATH": "/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/run/driver:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib",
        "HOME": "local/home",
        "USER": os.environ.get("USER", "local"),
        # 设备节点已经将副本隔离到一张卡；CUDA/NVML 在沙箱内使用逻辑编号 0。
        "CUDA_VISIBLE_DEVICES": "0",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VLLM_LOGGING_LEVEL": "INFO",
        "VLLM_PORT": str(19000 + 16 * gpu),
        "XDG_CACHE_HOME": "/tmplocal/.cache",
        "CUDA_CACHE_PATH": "/tmplocal/.nv",
        "VLLM_ENABLE_CUDA_COMPATIBILITY": "0",
        "TORCH_CUDA_ARCH_LIST": "7.5 8.0 8.6 8.9 9.0 10.0 12.0",
        "VLLM_USAGE_SOURCE": "production-docker-image",
    }
    if "STS2_FORMAL_R2_ATTEMPT" in os.environ:
        env["STS2_FORMAL_R2_ATTEMPT"] = os.environ["STS2_FORMAL_R2_ATTEMPT"]
    return argv, env


def gpu_snapshot():
    lines = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    ).splitlines()
    return {
        int(index): (uuid.strip(), int(mem))
        for index, uuid, mem in (row.split(",") for row in lines)
    }


def device_minors(directory=Path("/proc/driver/nvidia/gpus")):
    result = {}
    for path in directory.glob("*/information"):
        fields = dict(
            line.split(":", 1) for line in path.read_text().splitlines() if ":" in line
        )
        result[fields["GPU UUID"].strip()] = int(fields["Device Minor"])
    return result


def serve(a):
    manifest = validate(a.local, a.image, a.reserve_gib * GIB)
    if a.manifest_sha and manifest != a.manifest_sha:
        raise ValueError("本地权重清单 SHA-256 与调度冻结值不同")
    secret = a.key.read_text().strip()
    if not secret:
        raise ValueError("API key 文件为空")
    initial = gpu_snapshot()
    gpus = [int(x) for x in a.gpus.split(",")]
    if len(gpus) != a.replicas or len(set(gpus)) != len(gpus) or len(gpus) > 2:
        raise ValueError("必须显式指定至多两张不同GPU，且与replicas相同")
    if any(initial[g][1] for g in gpus):
        raise ValueError("请求的 GPU 已占用")
    minor_by_uuid = device_minors()
    devices = {
        g: {"uuid": initial[g][0], "minor": minor_by_uuid[initial[g][0]]} for g in gpus
    }
    for g in gpus:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", a.port + g))
    adapter_sha = {
        n: digest(a.adapter / n)
        for n in ("adapter_model.safetensors", "adapter_config.json")
    }
    if adapter_sha["adapter_model.safetensors"] != a.adapter_sha:
        raise ValueError("adapter SHA-256 不符")
    a.logs.mkdir(exist_ok=True)
    state = a.status
    children = {}
    ready = set()
    started = time.monotonic()

    def update():
        atomic_json(
            state,
            {
                "backend": "bubblewrap",
                "image_id": a.image,
                "manifest_sha256": manifest,
                "adapter_sha256": adapter_sha,
                "ready": sorted(ready),
                "replicas": a.replicas,
                "devices": devices,
                "vllm_flags": list(FLAGS),
                "progress": {str(g): s.counts for g, (_, s, _) in children.items()},
                "epoch": time.time(),
            },
        )

    try:
        for i in range(0, len(gpus), a.batch):
            group = gpus[i : i + a.batch]
            snapshot = gpu_snapshot()
            for g in group:
                if snapshot[g][1] or snapshot[g][0] != devices[g]["uuid"]:
                    raise ValueError(f"GPU{g} 在分批期间被占用或设备映射变化")
                scratch = a.local / f"scratch-{os.getpid()}-{g}-{time.time_ns()}"
                scratch.mkdir(mode=0o700)
                argv, env = sandbox(
                    a.local,
                    a.adapter,
                    a.key,
                    scratch,
                    g,
                    devices[g]["minor"],
                    a.port + g,
                )
                # 每副本仍限 12 个 CPU；可用核不足时保持现有亲和范围。
                cpus = sorted(os.sched_getaffinity(0))
                cpus = (
                    (cpus + cpus)[g * 12 % len(cpus) :][:12]
                    if len(cpus) >= 12
                    else cpus
                )
                log = a.logs / f"{a.phase}-gpu{g}.log"
                now = time.monotonic()
                with log.open("xb") as fd:
                    p = subprocess.Popen(
                        ["taskset", "-c", ",".join(map(str, cpus)), *argv],
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=fd,
                        stderr=subprocess.STDOUT,
                    )
                children[g] = (p, Startup(now, now), log)
            pending = set(group)
            while pending:
                for g, (p, stage, log) in children.items():
                    if p.poll() is not None:
                        raise RuntimeError(f"GPU{g} 服务退出 {p.returncode}；{log}")
                    if g not in pending:
                        continue
                    with log.open("rb") as f:
                        f.seek(max(0, log.stat().st_size - (1 << 20)))
                        stage.observe(
                            f.read().decode("utf-8", "replace"), time.monotonic()
                        )
                    if healthy(a.port + g, secret):
                        pending.remove(g)
                        ready.add(g)
                    elif reason := stage.timeout(
                        time.monotonic(), a.idle_seconds, a.total_seconds
                    ):
                        raise TimeoutError(f"GPU{g} {reason}；{log}；{stage.counts}")
                update()
                if (
                    time.monotonic() - started > a.total_seconds
                    or time.time() >= a.deadline
                ):
                    raise TimeoutError("整批就绪超过总时限")
                if pending:
                    time.sleep(5)
        while time.time() < a.deadline:
            if any(p.poll() is not None for p, _, _ in children.values()):
                raise RuntimeError("已就绪的推理副本异常退出")
            time.sleep(5)
    finally:
        for p, _, _ in children.values():
            if p.poll() is None:
                p.terminate()
        for p, _, _ in children.values():
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "adapter", "key", "logs", "status"):
        p.add_argument(f"--{name}", required=True, type=Path)
    for name in ("phase", "image", "adapter-sha"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--manifest-sha", help="可选：调度钉住的只读模型清单 SHA-256")
    p.add_argument("--deadline", type=int, required=True)
    p.add_argument("--gpus", required=True, help="本任务独占的物理GPU编号，最多两张")
    p.add_argument("--replicas", type=int, choices=range(1, 3), default=1)
    p.add_argument("--batch", type=int, choices=range(1, 9), default=1)
    p.add_argument("--port", type=int, default=18860)
    p.add_argument("--idle-seconds", type=int, default=1800)
    p.add_argument("--total-seconds", type=int, default=7200)
    p.add_argument("--reserve-gib", type=int, default=32)
    a = p.parse_args()
    if (
        not 0 < a.idle_seconds < a.total_seconds
        or a.reserve_gib < 1
        or a.batch > a.replicas
    ):
        p.error("启动限额、批次或磁盘预留不合法")

    def interrupt(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        serve(a)
    except KeyboardInterrupt:
        return 143
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
