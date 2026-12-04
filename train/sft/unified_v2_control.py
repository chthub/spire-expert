"""第二版控制器：相同稳定训练配置、千步存档、GPU 让出及全套评测。"""

import argparse
import hashlib
import importlib
import json
import os
import pickle
import signal
import subprocess
import time
from pathlib import Path

from train.sft.combat_27b_data import digest
from train.sft.unified_v2_protocol import LOCAL, PUBLISH, SOURCE, dump, load

REPO = Path(__file__).resolve().parents[2]


def freeze():
    isolation = load(LOCAL / "isolation.json")
    if (
        isolation.get("probability_filter") != "none"
        or load(LOCAL / "filter.json")["ALL/rejected"] != 0
    ):
        raise ValueError("本次修订禁止概率过滤，不能使用旧过滤版缓存")
    if (
        any(isolation["overlap"].values())
        or digest(LOCAL / "features.pkl") != isolation["features_sha256"]
    ):
        raise ValueError("隔离或特征 SHA256 未通过")
    total = sum(r["tokens"] for r in isolation["sources"].values())
    if not 319_000_000 <= total <= 321_000_000:
        raise ValueError(f"第二版总 token 超出配额：{total}")
    if isolation["first_maps_available"] != isolation["first_maps_selected"]:
        raise ValueError("首次地图未全纳入")
    if (
        len(load(LOCAL / "live-jobs.json")) != 600
        or len(load(LOCAL / "combat-300.json")) != 300
    ):
        raise ValueError("固定评测规模不符")
    from train.sft.combat_tools_stable_data import grouped_plan
    from train.sft.unified_train import complete_micro_batches

    checks = LOCAL / "protocol-checks.json"
    if not checks.exists():
        with (SOURCE / "raw.pkl").open("rb") as f:
            previous = pickle.load(f)["局外"][0]
        with (LOCAL / "raw.pkl").open("rb") as f:
            current = pickle.load(f)["局外"]
        reference_tools = json.dumps(previous["tools"], ensure_ascii=False)
        if any(
            row["messages"][0] != previous["messages"][0]
            or json.dumps(row["tools"], ensure_ascii=False) != reference_tools
            for row in current
        ):
            raise ValueError("第二版 system 或工具与第一版不同")
        dump(
            checks,
            {
                "system_and_tools_identical": True,
                "strategic_rows": len(current),
                "features_sha256": isolation["features_sha256"],
            },
        )
    if load(checks)["features_sha256"] != isolation["features_sha256"]:
        raise ValueError("协议核对与特征版本不同")
    planned = LOCAL / "planned.json"
    if not planned.exists():
        with (LOCAL / "features.pkl").open("rb") as f:
            sources, _ = pickle.load(f)
        lengths = [len(v["input_ids"]) for group in sources.values() for v in group]
        plan = complete_micro_batches(
            part for step in grouped_plan(lengths, 1) for part in step
        )
        indices = [i for step in plan for part in step for i in part]
        if sorted(indices) != list(range(len(lengths))):
            raise ValueError("组批有重复或丢行")
        dump(
            planned,
            {
                "updates": len(plan),
                "rows": len(lengths),
                "plan_sha256": hashlib.sha256(
                    json.dumps(plan, separators=(",", ":")).encode()
                ).hexdigest(),
                "features_sha256": isolation["features_sha256"],
            },
        )
    if load(planned)["features_sha256"] != isolation["features_sha256"]:
        raise ValueError("组批签名不同")
    marker = LOCAL / "DATA-FROZEN"
    if marker.exists() and marker.read_text().strip() != isolation["features_sha256"]:
        raise ValueError("已冻结输入发生变化")
    marker.write_text(isolation["features_sha256"] + "\n")


def descendant(pid, root):
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == root:
            return True
        seen.add(pid)
        try:
            pid = int(
                Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1]
            )
        except (FileNotFoundError, ProcessLookupError):
            return False
    return False


def external_gpu_processes(root):
    from train.sft.unified_gpu import foreign_processes

    return foreign_processes(root, descendant)


def managed(command, log, core):
    while True:
        core.gpu_preflight()
        with log.open("ab") as stream:
            process = subprocess.Popen(
                command,
                cwd=REPO,
                env=core.ENV,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        dump(
            log.with_suffix(".process.json"),
            {"pid": process.pid, "command": command, "started": time.time()},
        )
        yielded = False
        try:
            while process.poll() is None:
                external = external_gpu_processes(process.pid)
                if external:
                    with (LOCAL / "gpu-yield.jsonl").open("a") as f:
                        f.write(
                            json.dumps(
                                {
                                    "time": time.time(),
                                    "own_pid": process.pid,
                                    "external_pids": external,
                                }
                            )
                            + "\n"
                        )
                    yielded = True
                    os.killpg(process.pid, signal.SIGTERM)
                    break
                time.sleep(30)
            try:
                core.wait_managed(process)
            except subprocess.CalledProcessError:
                if not yielded:
                    raise
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                core.wait_managed(process)
        if not yielded:
            return
        print("已释放自己的 GPU 进程，等待空闲后从本次检查点恢复。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("all", "smoke", "formal", "evaluate"))
    args = parser.parse_args()
    os.environ.update(STS2_UNIFIED_ROOT=str(LOCAL), STS2_UNIFIED_PUBLISH=str(PUBLISH))
    os.environ.setdefault(
        "AD_JSON_LOCAL_MIRROR", "local/mapping.json"
    )
    core = importlib.import_module("train.sft.unified_control")
    if core.LOCAL.resolve() != LOCAL.resolve():
        raise ValueError("训练模块目录绑定不符")
    from train.sft.unified_gpu import training_gpus, wait_training

    cards = training_gpus()
    core.ENV['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, cards))
    core.__dict__.update(freeze=freeze, gpu_preflight=wait_training)
    dump(LOCAL / 'gpu-policy.json', {'training_gpus': cards, 'global_microbatches': 8, 'microbudget': 4096, 'assignment': 'two-per-rank' if len(cards) == 4 else ('balanced' if len(cards) == 7 else 'original'), 'evaluation_gpu7_if_idle': True, 'evaluation': 'required-plus-individually-idle-devices', 'compile_workers_per_rank': 4 if len(cards) == 4 else None, 'local_checkpoint_cache_keep': 0 if len(cards) == 4 else 2})

    def probe_ok():
        path = LOCAL / 'gradient-probe/gradient-equivalence.json'
        if not path.exists() or not load(path)['accepted']:
            return False
        signature = load(LOCAL / 'gradient-probe/signature.json')
        return signature['world'] == 4 and signature['features'] == load(LOCAL / 'isolation.json')['features_sha256'] and signature['plan_sha256'] == load(LOCAL / 'planned.json')['plan_sha256']

    def distributed(mode):
        if mode == 'formal' and len(cards) == 4 and not probe_ok():
            raise ValueError('四卡正式训练必须先通过本批数据梯度等效冒烟')
        command = [
            str(core.PYTHON),
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={len(cards)}",
            "-m",
            "train.sft.unified_train",
            'smoke' if mode == 'gradient-probe' else mode,
            "--save-every",
            "1000",
        ]
        if mode == 'gradient-probe':
            command.append('--gradient-probe')
        managed(command, LOCAL / f"{mode}.log", core)

    def evaluate():
        freeze()
        done = load(LOCAL / "formal/done.json")
        if done["updates"] != load(LOCAL / "planned.json")["updates"]:
            raise ValueError("正式训练未完成")
        final = core.checkpoint_dirs(LOCAL / "formal")[-1]
        (LOCAL / "final-adapter.path").write_text(str(final) + "\n")
        managed(
            [
                str(core.PYTHON),
                "-m",
                "train.sft.unified_v2_eval",
                "--final",
                str(final),
            ],
            LOCAL / "evaluation.log",
            core,
        )
        core.wait_publication(LOCAL / "formal")
        (LOCAL / "ALL-DONE").write_text(str(time.time()) + "\n")

    core.__dict__.update(distributed=distributed, evaluate=evaluate)
    signal.signal(signal.SIGTERM, core.interrupted)
    for name in ("tmp", "kernel-cache", "triton-cache"):
        (LOCAL / name).mkdir(parents=True, exist_ok=True)
    dump(
        LOCAL / "controller.json",
        {"pid": os.getpid(), "mode": args.mode, "started": time.time()},
    )
    try:
        if args.mode == "all":
            freeze()
            if len(cards) == 4 and not probe_ok():
                distributed('gradient-probe')
                if not probe_ok():
                    raise ValueError('梯度等效冒烟不通过，停止')
            if not (LOCAL / "smoke/done.json").exists():
                core.smoke()
            if not (LOCAL / "formal/done.json").exists():
                core.formal()
            elif not (LOCAL / "ALL-DONE").exists():
                evaluate()
        else:
            {"smoke": core.smoke, "formal": core.formal, "evaluate": evaluate}[
                args.mode
            ]()
    except BaseException as error:
        dump(
            LOCAL / "controller-failure.json",
            {"error": repr(error), "time": time.time()},
        )
        raise


if __name__ == "__main__":
    main()
