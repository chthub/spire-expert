"""第二版最终原件核验和GPU进程身份记录，只管理本任务。"""

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

from train.sft.checkpoint_publish import manifest
from train.sft.combat_27b_data import digest
from train.sft.unified_v2_control import descendant
from train.sft.unified_v2_protocol import LOCAL, PUBLISH, REPORT, SOURCE, dump, load


def starttime(pid):
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    except (FileNotFoundError, ProcessLookupError):
        return None


def gpu_pids():
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    return sorted({int(p) for p in text.split()})


def record_owned(root):
    path = LOCAL / "owned-gpu-pids.json"
    records = load(path) if path.exists() else {}
    for pid in gpu_pids():
        if descendant(pid, root):
            tick = starttime(pid)
            if tick is not None:
                entries = records.setdefault(str(pid), [])
                if tick not in entries:
                    entries.append(tick)
    dump(path, records)
    return records


def release():
    records = load(LOCAL / "owned-gpu-pids.json")
    active = gpu_pids()
    owned = [p for p in active if starttime(p) in records.get(str(p), [])]
    if owned:
        raise ValueError(f"本任务GPU进程尚未退出：{owned}")
    memory = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    )
    dump(
        LOCAL / "resource-release.json",
        {
            "time": time.time(),
            "owned_active": owned,
            "other_active_pids": active,
            "gpu_snapshot": memory,
            "owned_history": records,
        },
    )
    return {"owned_active": owned, "other_active_pids": active}


def audit():
    from train.sft.unified_data import lines
    from train.sft.unified_v2_eval import validate

    if not (LOCAL / "ALL-DONE").exists():
        raise ValueError("全套未完成")
    validation = validate()
    isolation = load(LOCAL / "isolation.json")
    planned = load(LOCAL / "planned.json")
    if digest(LOCAL / "features.pkl") != isolation["features_sha256"] or any(
        isolation["overlap"].values()
    ):
        raise ValueError("特征或隔离核对失败")
    signature = load(LOCAL / "formal/signature.json")
    expected = {
        "initial": "6916613ef8f0297e44a32653f533d25b948d187188e5803772d31b8b1a41a2a4",
        "features": isolation["features_sha256"],
        "peak": 1e-4,
        "floor": 1e-5,
        "clip": 1,
        "world": len(load(LOCAL / 'gpu-policy.json')['training_gpus']) if (LOCAL / 'gpu-policy.json').exists() else 8,
        "microbudget": 4096,
        "save_every": 1000,
        "updates": planned["updates"],
        "plan_sha256": planned["plan_sha256"],
    }
    if any(signature.get(k) != v for k, v in expected.items()):
        raise ValueError("训练参数与冻结协议不同")
    if expected['world'] == 4:
        if signature.get('assignment') != 'two-contiguous-micro-per-rank':
            raise ValueError('四卡微批分配与协议不同')
        proof = load(LOCAL / 'gradient-probe/gradient-equivalence.json')
        if not proof['accepted'] or proof['global_microbatches'] != 8:
            raise ValueError('缺四卡真实同批梯度等效认可')
    curve = list(lines(LOCAL / "formal/curve.jsonl"))
    unique = {r["step"]: r for r in curve}
    if sorted(unique) != list(range(1, planned["updates"] + 1)):
        raise ValueError("训练更新记录不全")
    if not all(
        math.isfinite(r[k]) for r in curve for k in ("loss", "grad", "lr", "seconds")
    ):
        raise ValueError("曲线有非有限值")
    if not math.isclose(unique[planned["updates"]]["lr"], 1e-5, rel_tol=1e-12):
        raise ValueError("末步学习率不同")
    intervals = set(range(1000, planned["updates"] + 1, 1000)) | {planned["updates"]}
    receipts = {
        int(p.name[5:11]): load(p)
        for p in (LOCAL / "formal").glob("step-*.publish.json")
    }
    if set(receipts) != intervals or any(
        r["status"] != "verified" for r in receipts.values()
    ):
        raise ValueError("千步或末步检查点未全部读回验证")
    final = Path((LOCAL / "final-adapter.path").read_text().strip())
    last = receipts[planned["updates"]]
    old_cfg, new_cfg = (
        load(SOURCE / "formal/step-002744/adapter_config.json"),
        load(final / "adapter_config.json"),
    )
    defaults = {
        "r": None,
        "lora_alpha": None,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": None,
        "modules_to_save": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "use_dora": False,
        "use_rslora": False,
        "fan_in_fan_out": False,
    }
    for key, default in defaults.items():
        before, after = old_cfg.get(key, default), new_cfg.get(key, default)
        if isinstance(before, list):
            before = sorted(before)
        if isinstance(after, list):
            after = sorted(after)
        if before != after:
            raise ValueError(f"LoRA参数变化：{key}")
    with (final / "adapter_model.safetensors").open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    if any(
        item["dtype"] != "F32" for key, item in header.items() if key != "__metadata__"
    ):
        raise ValueError("LoRA存档未保持FP32")
    if (
        manifest(final) != last["files"]
        or manifest(Path(last["destination"])) != last["files"]
    ):
        raise ValueError("末步权重读回不一致")
    prefix = load(
        "outputs/training-27b/unified-v1-balanced/decision-diff/report-append.json"
    )
    first = Path(prefix["path"]).read_bytes()
    if (
        hashlib.sha256(first[: prefix["previous_bytes"]]).hexdigest()
        != prefix["previous_sha256"]
        or hashlib.sha256(first).hexdigest() != prefix["current_sha256"]
    ):
        raise ValueError("第一版报告字节发生变化")
    publication = load(LOCAL / "publication.json")
    if (
        publication["status"] != "verified"
        or manifest(PUBLISH / "artifacts") != publication["sha256"]
    ):
        raise ValueError("数据与评测归档读回失败")
    release_result = release()
    report = REPORT
    width = None
    tables = 0
    for line in report.read_text().splitlines():
        if line.startswith("|"):
            columns = len(line.split("|")) - 2
            if width is None:
                width = columns
                tables += 1
            elif columns != width:
                raise ValueError(f"报告表格列数不一致：{line}")
        else:
            width = None
    result = {
        "status": "verified",
        "validation": validation,
        "features_sha256": isolation["features_sha256"],
        "updates": planned["updates"],
        "checkpoints": len(receipts),
        "final_sha256": digest(final / "adapter_model.safetensors"),
        "first_report_unchanged": True,
        "report_tables": tables,
        "report_sha256": digest(report),
        "resource_release": release_result,
    }
    dump(LOCAL / "verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("release", "audit"))
    args = parser.parse_args()
    print(
        json.dumps(
            {"release": release, "audit": audit}[args.mode](), ensure_ascii=False
        ),
        flush=True,
    )
