"""知识第一轮的独立临时服务胶水；只新增自有profile，不操作原服务。"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import csv
import getpass
import hashlib
import json
import os
import re
import shlex
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SERVICE: Path = ROOT / "outputs/sft/knowledge-full-r1-20261116/service"
BASE = ROOT / "models/Qwen3-4B-Instruct-2507"
KEY_FILE = ROOT / "runtime/qwen4b/secrets/api-key"
LLMCTL = release_path('FULL_ROUND1_SERVE_LOCAL_LLMCTL', 'local/llmctl')
PROFILE_DIR = release_path('FULL_ROUND1_SERVE_LOCAL_PROFILES', 'local/profiles')
IMAGE = "vllm/vllm-openai:v0.25.1"
SERVED_MODEL = "qwen3-4b-instruct-2507"
GAME_SAMPLING = {"temperature": 0.7, "top_k": 20, "top_p": 0.8}
VLLM_ARGS = [
    "--model",
    "/model",
    "--served-model-name",
    SERVED_MODEL,
    "--host",
    "127.0.0.1",
    "--port",
    "8000",
    "--dtype",
    "bfloat16",
    "--max-model-len",
    "16384",
    "--max-num-seqs",
    "128",
    "--max-num-batched-tokens",
    "16384",
    "--gpu-memory-utilization",
    "0.95",
    "--safetensors-load-strategy",
    "eager",
    "--enable-chunked-prefill",
    "--enable-prefix-caching",
    "--disable-uvicorn-access-log",
    "--attention-backend",
    "FLASHINFER",
    "--attention-config",
    '{"use_trtllm_attention":false}',
]
ENV_TEXT = """HOME=local/home
XDG_CACHE_HOME=local/cache
HF_HOME=local/hf
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
HF_HUB_DISABLE_TELEMETRY=1
VLLM_NO_USAGE_STATS=1
DO_NOT_TRACK=1
VLLM_CACHE_ROOT=local/vllm
VLLM_RPC_BASE_PATH=local/rpc
TRITON_CACHE_DIR=local/triton
TORCHINDUCTOR_CACHE_DIR=local/inductor
CUDA_CACHE_PATH=local/cuda
VLLM_HOST_IP=127.0.0.1
NO_PROXY=127.0.0.1,localhost
VLLM_LOGGING_LEVEL=INFO
PYTHONUNBUFFERED=1
OMP_NUM_THREADS=8
USER=local
LOGNAME=local
FLASHINFER_NO_DOWNLOAD=1
VLLM_SERVER_DEV_MODE=0
"""
ENTRY_TEXT = '''"""独立知识权重入口：只读取本服务manifest与指定密钥，不导入runtime。"""
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    manifest_path = Path("/app/model-manifest.json")
    manifest = json.loads(manifest_path.read_text())
    version = importlib.metadata.version("vllm")
    if version != "0.25.1":
        raise RuntimeError("vLLM版本与固定协议不符")
    if json.loads(Path("/model/config.json").read_text()).get("architectures") != ["Qwen3ForCausalLM"]:
        raise RuntimeError("权重架构不符")
    for item in manifest["files"]:
        path = (Path("/model") / item["file"]).resolve()
        if not path.is_relative_to(Path("/model")) or not path.is_file():
            raise RuntimeError("权重文件路径不符")
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise RuntimeError("挂载文件SHA256与服务manifest不符")
    key = Path("/run/glm53-api-key").read_text().strip()
    if len(key) != 64:
        raise RuntimeError("API key文件无效；不记录内容")
    os.environ["VLLM_API_KEY"] = key
    for directory in ("home", "cache", "rpc"):
        Path("/tmp", directory).mkdir(parents=True, exist_ok=True)
    argv = json.loads(Path("/app/vllm-args.json").read_text())
    Path("/checks/launch.json").write_text(json.dumps({
        "started_unix": time.time(), "vllm_version": version,
        "source_checkpoint": manifest["source_checkpoint"],
        "model_dir_host": manifest["model_dir"],
        "manifest_sha256": sha256(manifest_path),
        "files": manifest["files"], "argv": argv,
        "requested_dtype": "bfloat16",
        "game_sampling": manifest["game_sampling"],
        "generation_config_mode": "auto",
    }, ensure_ascii=False, indent=2) + "\\n")
    os.execvp("vllm", ["vllm", "serve", *argv])


if __name__ == "__main__":
    main()
'''


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_hashes(directory: Path) -> list[dict[str, Any]]:
    return [
        {
            "file": str(path.relative_to(directory)),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    ]


def profile_name(gpu: int) -> str:
    if type(gpu) is not int or gpu not in (0, 1, 2):
        raise ValueError("本临时服务仅允许主指派的GPU0—2")
    return f"sts2-knowledge-r1-local-g{gpu}"


def validate_port(port: int, profiles: Path = PROFILE_DIR) -> None:
    if type(port) is not int or not 18121 <= port <= 18129:
        raise ValueError("端口仅允许18121—18129；18120已登记给原r2 profile")
    for path in profiles.glob("*.env"):
        if re.search(
            rf"""^\s*(?:export\s+)?HOST_PORT=[\"\']?{port}[\"\']?\s*(?:#.*)?$""",
            path.read_text(),
            re.MULTILINE,
        ):
            raise ValueError(f"端口已登记于profile: {path.name}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))


def profile_text(gpu: int, port: int, model_dir: Path, directory: Path) -> str:
    profile = profile_name(gpu)
    fields = {
        "NAME": profile,
        "OWNER": "local",
        "SERVED_MODEL": SERVED_MODEL,
        "HOST_PORT": port,
        "GPUS": gpu,
        "RUN_AS": f"{os.getuid()}:{os.getgid()}",
        "IMAGE": IMAGE,
        "MODEL_DIR": str(model_dir),
        "APP_DIR": str(directory / "app"),
        "ENTRY": "/app/entry.py",
        "CHECKS_DIR": str(directory / "checks"),
        "KEY_FILE": str(KEY_FILE),
        "ENV_FILE": str(directory / "runtime.env"),
        "SHM": "8g",
        "MEMORY": "64g",
        "CPUS": 16,
    }
    return "# local：知识第一轮独立临时服务，不修改原profile。\n" + "".join(
        f"{key}={shlex.quote(str(value))}\n" for key, value in fields.items()
    )


def game_sampling(model_dir: Path) -> dict[str, Any]:
    path = model_dir / "generation_config.json"
    config = json.loads(path.read_text())
    if {key: config.get(key) for key in GAME_SAMPLING} != GAME_SAMPLING:
        raise ValueError(
            "权重generation_config的游戏默认采样与基线0.7/20/0.8不符；不静默改配置"
        )
    return {"values": dict(GAME_SAMPLING), "path": str(path), "sha256": sha256(path)}


def templates(mid_exam: Path | None = None) -> None:
    directory = SERVICE / "templates"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "entry.py.template").write_text(ENTRY_TEXT)
    (directory / "runtime.env.template").write_text(ENV_TEXT)
    (directory / "profile.env.template").write_text(
        profile_text(0, 18121, Path("CHECKPOINT_OR_MERGED_BF16_DIR"), SERVICE / "g0")
        .replace("g0", "gN")
        .replace("GPUS=0", "GPUS=N")
        .replace("HOST_PORT=18121", "HOST_PORT=PORT")
    )
    write_json(directory / "vllm-args.json", VLLM_ARGS)
    write_json(
        directory / "health-requests.json",
        [
            [
                {"role": "system", "content": "使用简体中文，只输出所要求的结果。"},
                {"role": "user", "content": '只输出JSON对象：{"答案":5}。'},
            ],
            [{"role": "user", "content": "只输出文字：铁甲战士。"}],
            [
                {"role": "system", "content": '只输出完整JSON：{"答案":...}。'},
                {
                    "role": "user",
                    "content": "未升级愤怒基础伤害6，力量3，敌方易伤，无其它修正。最终伤害是多少？",
                },
            ],
            [
                {"role": "system", "content": '只输出完整JSON：{"答案":...}。'},
                {
                    "role": "user",
                    "content": "当前6点能量，打出3费回响形态，剩余多少能量？",
                },
            ],
        ],
    )
    mid_exam = mid_exam or SERVICE.parent / "input/mid_exam.jsonl"
    if mid_exam.is_file():
        from eval.knowledge_exam import build_messages, strict_json

        selected = []
        with mid_exam.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    selected.append(strict_json(line))
                if len(selected) == 16:
                    break
        if len(selected) != 16:
            raise ValueError("冻结mid_exam不足16题，拒绝替换成无关健康题")
        messages = [build_messages(item) for item in selected]
        write_json(directory / "verification-requests.json", messages)
        write_json(
            directory / "verification-protocol.json",
            {
                "source": str(mid_exam.resolve()),
                "source_sha256": sha256(mid_exam),
                "ids": [item["id"] for item in selected],
                "selection": "first16_original_order",
                "batch_size": 4,
                "max_new_tokens": 1024,
                "do_sample": False,
                "use_model_defaults": False,
                "bitwise_equivalence_claimed": False,
            },
        )


def merge_cpu(checkpoint: Path, base: Path, destination: Path | None = None) -> Path:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from train.sft.prepare import configure_cache

    configure_cache()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    destination = (destination or SERVICE / "weights/merged-bf16").resolve()
    checkpoint, base = checkpoint.resolve(), base.resolve()
    record = destination.with_name(destination.name + ".merge.json")
    if destination.exists() or record.exists():
        raise ValueError("合并目录或独立记录已存在，禁止覆盖；先检查现有merge记录")
    source_hashes = file_hashes(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.bfloat16, device_map="cpu"
    )
    model.requires_grad_(False)
    wrapped: Any = PeftModel.from_pretrained(
        model,
        str(checkpoint),
        local_files_only=True,
        is_trainable=False,
        torch_device="cpu",
    )
    with torch.inference_mode():
        merged = wrapped.merge_and_unload(safe_merge=True)
        if any("lora_" in name for name, _ in merged.named_parameters()):
            raise ValueError("merge_and_unload后仍有LoRA参数")
        merged.save_pretrained(str(destination), safe_serialization=True)
    source = checkpoint if (checkpoint / "tokenizer_config.json").exists() else base
    AutoTokenizer.from_pretrained(source, local_files_only=True).save_pretrained(
        str(destination)
    )
    write_json(
        record,
        {
            "source_checkpoint": str(checkpoint),
            "base_model": str(base),
            "base_files": file_hashes(base),
            "adapter_files": source_hashes,
            "merged_files": file_hashes(destination),
            "output": str(destination),
            "device": "cpu",
            "base_dtype": "bfloat16",
            "safe_merge": True,
            "bitwise_equivalence_claimed": False,
        },
    )
    return destination


def prepare(
    checkpoint: Path,
    gpu: int,
    port: int,
    base: Path = BASE,
    source_checkpoint: Path | None = None,
) -> dict[str, Any]:
    name = profile_name(gpu)
    validate_port(port)
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_relative_to(ROOT) or not checkpoint.is_dir():
        raise ValueError("checkpoint必须是本仓库内的现存目录")
    source_checkpoint = (source_checkpoint or checkpoint).resolve()
    if not source_checkpoint.is_relative_to(ROOT) or not source_checkpoint.is_dir():
        raise ValueError("source-checkpoint必须是本仓库内的显式原始权重目录")
    directory = SERVICE / f"g{gpu}"
    if directory.exists():
        raise ValueError("服务目录已存在；禁止隐式修改已有profile或entry")
    SERVICE.mkdir(parents=True, exist_ok=True)
    adapter = (checkpoint / "adapter_config.json").exists()
    model_dir = merge_cpu(checkpoint, base) if adapter else checkpoint
    if json.loads((model_dir / "config.json").read_text()).get("architectures") != [
        "Qwen3ForCausalLM"
    ]:
        raise ValueError("仅允许Qwen3ForCausalLM权重")
    if not list(model_dir.glob("*.safetensors")):
        raise ValueError("权重目录缺少safetensors")
    sampling = game_sampling(model_dir)
    (directory / "app").mkdir(parents=True)
    (directory / "checks").mkdir()
    manifest = {
        "source_checkpoint": str(source_checkpoint),
        "source_files": file_hashes(source_checkpoint),
        "adapter_config": json.loads(
            (source_checkpoint / "adapter_config.json").read_text()
        )
        if (source_checkpoint / "adapter_config.json").is_file()
        else None,
        "model_dir": str(model_dir),
        "source_kind": "lora_cpu_merged_bf16"
        if adapter
        else "direct_checkpoint_bf16_loading",
        "files": file_hashes(model_dir),
        "game_sampling": sampling,
    }
    write_json(directory / "app/model-manifest.json", manifest)
    (directory / "app/entry.py").write_text(ENTRY_TEXT)
    write_json(directory / "app/vllm-args.json", VLLM_ARGS)
    (directory / "runtime.env").write_text(ENV_TEXT)
    (directory / "profile.env").write_text(
        profile_text(gpu, port, model_dir, directory)
    )
    plan = {
        "service_files_sha256": {
            name: sha256(directory / name)
            for name in ("app/entry.py", "app/vllm-args.json", "runtime.env")
        },
        "profile": name,
        "gpu": gpu,
        "port": port,
        "directory": str(directory),
        "model_dir": str(model_dir),
        "source_checkpoint": str(source_checkpoint),
        "profile_sha256": sha256(directory / "profile.env"),
        "manifest_sha256": sha256(directory / "app/model-manifest.json"),
        "image": IMAGE,
        "served_model": SERVED_MODEL,
        "base_url": f"http://127.0.0.1:{port}/v1",
    }
    write_json(directory / "plan.json", plan)
    return plan


def load_plan(gpu: int) -> dict[str, Any]:
    name = profile_name(gpu)
    directory = SERVICE / f"g{gpu}"
    plan = json.loads((directory / "plan.json").read_text())
    if (
        plan["profile"] != name
        or plan["gpu"] != gpu
        or plan["directory"] != str(directory)
    ):
        raise ValueError("服务plan与自有临时profile不一致")
    if (
        sha256(directory / "profile.env") != plan["profile_sha256"]
        or sha256(directory / "app/model-manifest.json") != plan["manifest_sha256"]
    ):
        raise ValueError("服务profile／权重manifest在prepare后发生改变")
    for relative, digest in plan["service_files_sha256"].items():
        if sha256(directory / relative) != digest:
            raise ValueError("服务入口／参数／env在prepare后发生改变")
    return plan


def register(gpu: int) -> None:
    if getpass.getuser() != "local":
        raise ValueError("只允许chenghao注册自有临时profile")
    plan = load_plan(gpu)
    source = Path(plan["directory"]) / "profile.env"
    target = PROFILE_DIR / f"{plan['profile']}.env"
    # x模式：只新增，任何已存在的全局profile均不覆写。
    with target.open("x") as stream:
        stream.write(source.read_text())


def action(gpu: int, operation: str) -> None:
    if operation not in {"create", "start", "stop", "logs"}:
        raise ValueError("仅允许create/start/stop/logs；禁止recreate/force/rm")
    plan = load_plan(gpu)
    target = PROFILE_DIR / f"{plan['profile']}.env"
    if target.read_bytes() != (Path(plan["directory"]) / "profile.env").read_bytes():
        raise ValueError("全局profile与本次新增profile不一致，拒绝操作")
    command = [str(LLMCTL), operation, plan["profile"]]
    if operation == "logs":
        result = subprocess.run(command, check=False, text=True, capture_output=True)
        key = KEY_FILE.read_text().strip()
        if len(key) != 64:
            raise ValueError("API key文件无效；不输出原始日志")
        print((result.stdout + result.stderr).replace(key, "<redacted>"), end="")
        if result.returncode:
            raise RuntimeError("llmctl logs失败，已仅输出去密钥后的日志")
    else:
        subprocess.run(command, check=True)


def api_request(
    plan: dict[str, Any], path: str, payload: Any = None
) -> tuple[int, Any]:
    key = KEY_FILE.read_text().strip()
    if len(key) != 64:
        raise ValueError("API key文件无效；不输出内容")
    data = (
        json.dumps(payload, ensure_ascii=False).encode()
        if payload is not None
        else None
    )
    request = urllib.request.Request(
        f"http://127.0.0.1:{plan['port']}" + path,
        data=data,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = response.read()
        return response.status, json.loads(body) if body else None


def inspect_binding(plan: dict[str, Any]) -> dict[str, Any]:
    # 只读取本次新容器的非secret字段；不inspect原服务的env。
    fmt = '{"mounts":{{json .Mounts}},"devices":{{json .HostConfig.DeviceRequests}},"state":{{json .State.Status}},"labels":{{json .Config.Labels}},"image":{{json .Config.Image}},"image_id":{{json .Image}}}'
    result = subprocess.run(
        ["docker", "inspect", "--format", fmt, plan["profile"]],
        text=True,
        capture_output=True,
        check=True,
    )
    actual = json.loads(result.stdout)
    mount = [item for item in actual["mounts"] if item["Destination"] == "/model"]
    devices = [
        value for item in actual["devices"] for value in item.get("DeviceIDs", [])
    ]
    if (
        len(mount) != 1
        or Path(mount[0]["Source"]).resolve() != Path(plan["model_dir"]).resolve()
        or mount[0]["RW"]
    ):
        raise ValueError("新容器实际权重挂载与plan不符")
    if (
        actual["labels"].get("llm.profile") != plan["profile"]
        or actual["labels"].get("llm.owner") != "local"
        or devices != [str(plan["gpu"])]
        or actual["image"] != IMAGE
        or actual["state"] != "running"
    ):
        raise ValueError("新容器的GPU／owner／image／运行状态不符")
    return actual


def deployment_evidence(gpu: int, binding: dict[str, Any]) -> Path:
    plan = load_plan(gpu)
    directory = Path(plan["directory"])
    launch = json.loads((directory / "checks/launch.json").read_text())
    if (
        launch["manifest_sha256"] != plan["manifest_sha256"]
        or launch["argv"] != VLLM_ARGS
    ):
        raise ValueError("实际launch与plan／固定启动参数不符")
    sampling = game_sampling(Path(plan["model_dir"]))
    if (
        launch["game_sampling"] != sampling
        or launch.get("generation_config_mode") != "auto"
    ):
        raise ValueError("实际服务游戏默认采样来源不符")
    manifest = json.loads((directory / "app/model-manifest.json").read_text())
    evidence = {
        "verified_effective_sampling": dict(GAME_SAMPLING),
        "sampling_source": sampling,
        "generation_config_mode": "auto",
        "served_model": SERVED_MODEL,
        "base_url": plan["base_url"],
        "source_checkpoint": plan["source_checkpoint"],
        "model_dir": plan["model_dir"],
        "weight_files": manifest["files"],
        "source_files": manifest.get("source_files"),
        "adapter_config": manifest.get("adapter_config"),
        "manifest_sha256": plan["manifest_sha256"],
        "profile": plan["profile"],
        "gpu": plan["gpu"],
        "port": plan["port"],
        "launch": launch,
        "container_binding": binding,
        "closed_verification_overrides_game_defaults": True,
        "bitwise_equivalence_claimed": False,
    }
    path = directory / "deployment-evidence.json"
    write_json(path, evidence)
    return path


def health(gpu: int, timeout: float) -> dict[str, Any]:
    plan = load_plan(gpu)
    binding = inspect_binding(plan)
    deadline = time.monotonic() + timeout
    while True:
        try:
            status, _ = api_request(plan, "/health")
            break
        # 转发器已监听、后端仍在warmup时可能直接关闭连接。
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(5)
    models_status, models = api_request(plan, "/v1/models")
    if (
        status != 200
        or models_status != 200
        or SERVED_MODEL not in [item["id"] for item in models["data"]]
    ):
        raise ValueError("新服务health或served model不符")
    result = {
        "profile": plan["profile"],
        "health": status,
        "models": models,
        "model_dir": plan["model_dir"],
        "manifest_sha256": plan["manifest_sha256"],
    }
    result["deployment_evidence"] = str(deployment_evidence(gpu, binding))
    write_json(Path(plan["directory"]) / "checks/health.json", result)
    return result


def gpu_snapshot(gpu: int) -> dict[str, Any]:
    profile_name(gpu)
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            "--query-gpu=index,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    row = next(csv.reader([result.stdout.strip()], skipinitialspace=True))
    return dict(
        zip(
            ("index", "uuid", "memory_used_mib", "utilization_percent"),
            row,
            strict=True,
        )
    )


def offline(gpu: int, reference: str) -> dict[str, Any]:
    """仅显式分配GPU后、服务启动前调用；保存实际输入/生成IDs。"""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
        raise ValueError("offline须显式CUDA_VISIBLE_DEVICES=主指派GPU，且仅一张")
    plan = load_plan(gpu)
    from train.sft.knowledge.predict import TransformersGenerator

    messages = json.loads(
        (SERVICE / "templates/verification-requests.json").read_text()
    )
    checkpoint = Path(
        plan["source_checkpoint"] if reference == "source" else plan["model_dir"]
    )
    manifest = json.loads(
        (Path(plan["directory"]) / "app/model-manifest.json").read_text()
    )
    expected_files = (
        manifest.get("source_files") if reference == "source" else manifest["files"]
    )
    if expected_files is not None and file_hashes(checkpoint) != expected_files:
        raise ValueError("离线验收权重与prepare记录的SHA256不符")
    generator = TransformersGenerator(BASE, checkpoint, "cuda")
    traces = {}
    original = generator.model.generate

    def traced_generate(**kwargs: Any) -> Any:
        traces["input_ids"] = kwargs["input_ids"].detach().cpu().tolist()
        traces["attention_mask"] = kwargs["attention_mask"].detach().cpu().tolist()
        sequences = original(**kwargs)
        traces["sequences"] = sequences.detach().cpu().tolist()
        return sequences

    generator.model.generate = traced_generate
    protocol = json.loads(
        (SERVICE / "templates/verification-protocol.json").read_text()
    )
    if len(messages) != 16 or len(protocol["ids"]) != 16:
        raise ValueError("权重验收必须使用固定16题")
    rows = []
    for start in range(0, len(messages), 4):
        chunk = messages[start : start + 4]
        responses = generator.generate(chunk, 1024)
        for i, (request, response) in enumerate(zip(chunk, responses, strict=True)):
            width = len(traces["input_ids"][i])
            completion_tokens = (response.usage or {}).get("completion_tokens")
            if type(completion_tokens) is not int:
                raise ValueError("离线生成缺少实际completion token数量")
            rows.append(
                {
                    "id": protocol["ids"][start + i],
                    "messages": request,
                    "content": response.content,
                    "usage": response.usage,
                    "finish_reason": response.finish_reason,
                    "padded_input_ids": traces["input_ids"][i],
                    "attention_mask": traces["attention_mask"][i],
                    "generated_token_ids": traces["sequences"][i][
                        width : width + completion_tokens
                    ],
                }
            )
    result = {
        "reference": reference,
        "checkpoint": str(checkpoint),
        "manifest_sha256": plan["manifest_sha256"],
        "served_dtype": "bfloat16",
        "rows": rows,
        "resources": generator.resources(),
        "bitwise_equivalence_claimed": False,
    }
    write_json(Path(plan["directory"]) / f"checks/offline-{reference}.json", result)
    return result


def compare(gpu: int) -> dict[str, Any]:
    plan = load_plan(gpu)
    directory = Path(plan["directory"])
    references = {
        name: json.loads((directory / f"checks/offline-{name}.json").read_text())
        for name in ("source", "served")
    }
    messages = json.loads(
        (SERVICE / "templates/verification-requests.json").read_text()
    )
    rows = []
    for name, reference in references.items():
        if [row["messages"] for row in reference["rows"]] != messages:
            raise ValueError(f"离线{name}验收输入与当前固定16题不符")
    for i, request in enumerate(messages):
        payload = {
            "model": SERVED_MODEL,
            "messages": request,
            "temperature": 0,
            "top_p": 1,
            "max_tokens": 1024,
            "seed": 20261116,
            "top_k": -1,
            "min_p": 0,
            "repetition_penalty": 1,
            "presence_penalty": 0,
            "frequency_penalty": 0,
        }
        status, response = api_request(plan, "/v1/chat/completions", payload)
        if status != 200:
            raise ValueError("新服务生成请求失败")
        content = response["choices"][0]["message"]["content"]
        rows.append(
            {
                "request": payload,
                "response": response,
                "source_content": references["source"]["rows"][i]["content"],
                "served_offline_content": references["served"]["rows"][i]["content"],
                "source_text_equal": content
                == references["source"]["rows"][i]["content"],
                "served_offline_text_equal": content
                == references["served"]["rows"][i]["content"],
            }
        )
    result = {
        "rows": rows,
        "requests": len(rows),
        "source_text_matches": sum(row["source_text_equal"] for row in rows),
        "served_offline_text_matches": sum(
            row["served_offline_text_equal"] for row in rows
        ),
        "bitwise_equivalence_claimed": False,
        "model_dir": plan["model_dir"],
        "manifest_sha256": plan["manifest_sha256"],
    }
    write_json(directory / "checks/verification.json", result)
    return result


def main(argv: list[str] | None = None) -> None:
    global SERVICE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=[
            "templates",
            "merge",
            "prepare",
            "register",
            "create",
            "start",
            "stop",
            "logs",
            "health",
            "offline",
            "compare",
        ],
    )
    parser.add_argument("--gpu", type=int, choices=[0, 1, 2])
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--checkpoint", type=Path, help="显式部署权重：原始adapter或已合并/full目录"
    )
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        help="prepare：原始adapter/full路径，供source验收与来源SHA；默认checkpoint",
    )
    parser.add_argument(
        "--service-dir",
        type=Path,
        help="本仓库内独立服务产物目录；所有后续命令须使用同一路径",
    )
    parser.add_argument(
        "--mid-exam", type=Path, help="templates：冻结mid_exam，取原顺序前16题"
    )
    parser.add_argument("--base-model", type=Path, default=BASE)
    parser.add_argument(
        "--merged-output",
        type=Path,
        help="仅merge：CPU合并输出目录；默认service/weights/merged-bf16",
    )
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--reference", choices=["source", "served"], default="source")
    args = parser.parse_args(argv)
    if args.service_dir is not None:
        directory = Path(args.service_dir).resolve()
        if not directory.is_relative_to(ROOT):
            parser.error("--service-dir必须位于本仓库内")
        # 保留旧Python调用的SERVICE默认；CLI进程显式选择独立目录。
        SERVICE = directory  # pyright: ignore[reportConstantRedefinition]
    if args.source_checkpoint is not None and args.operation != "prepare":
        parser.error("--source-checkpoint仅供prepare使用")
    if args.mid_exam is not None and args.operation != "templates":
        parser.error("--mid-exam仅供templates使用")
    if args.mid_exam is not None and not args.mid_exam.is_file():
        parser.error("--mid-exam必须是已冻结的现存JSONL文件")
    if args.operation == "templates":
        templates(args.mid_exam)
        print(str(SERVICE / "templates"))
        return
    if args.operation == "merge":
        if args.checkpoint is None:
            parser.error("merge须给出--checkpoint；CPU操作不需要--gpu")
        destination = merge_cpu(args.checkpoint, args.base_model, args.merged_output)
        print(
            json.dumps(
                {
                    "merged_output": str(destination),
                    "merge_record": str(
                        destination.with_name(destination.name + ".merge.json")
                    ),
                },
                ensure_ascii=False,
            )
        )
        return
    if args.merged_output is not None:
        parser.error(
            "--merged-output仅供CPU merge使用；已有合并权重直接给prepare --checkpoint"
        )
    if args.gpu is None:
        parser.error("除templates/merge外须显式给出主指派的--gpu")
    if args.operation == "prepare":
        if args.port is None or args.checkpoint is None:
            parser.error("prepare须给出--port及--checkpoint")
        print(
            json.dumps(
                prepare(
                    args.checkpoint,
                    args.gpu,
                    args.port,
                    args.base_model,
                    args.source_checkpoint,
                ),
                ensure_ascii=False,
            )
        )
    elif args.operation == "register":
        register(args.gpu)
    elif args.operation == "health":
        print(json.dumps(health(args.gpu, args.timeout), ensure_ascii=False))
    elif args.operation == "offline":
        result = offline(args.gpu, args.reference)
        print(
            json.dumps(
                {"reference": args.reference, "requests": len(result["rows"])},
                ensure_ascii=False,
            )
        )
    elif args.operation == "compare":
        result = compare(args.gpu)
        print(
            json.dumps(
                {key: value for key, value in result.items() if key != "rows"},
                ensure_ascii=False,
            )
        )
    else:
        action(args.gpu, args.operation)
        if args.operation == "stop":
            result = gpu_snapshot(args.gpu)
            write_json(
                Path(load_plan(args.gpu)["directory"]) / "checks/stopped-gpu.json",
                result,
            )
            print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
