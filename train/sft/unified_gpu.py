"""统一训练的设备范围：训练只管指定卡，评测按空闲情况追加GPU7。"""

import os
import subprocess
import time


def training_gpus():
    cards = [
        int(v)
        for v in os.environ.get("STS2_UNIFIED_GPUS", "0,1,2,3,4,5,6,7").split(",")
    ]
    if cards not in (list(range(4)), list(range(7)), list(range(8))):
        raise ValueError("统一训练支持0–3四卡、0–6七卡或0–7八卡，更新均为八微批")
    return cards


def snapshot():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return {
        int(i): (uuid.strip(), int(memory))
        for i, uuid, memory in (row.split(",") for row in rows.splitlines())
    }


def applications():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return [
        (uuid.strip(), int(pid))
        for uuid, pid in (row.split(",") for row in rows.splitlines())
    ]


def idle(cards, state, apps):
    uuids = {state[g][0] for g in cards}
    return all(state[g][1] <= 128 for g in cards) and not any(
        uuid in uuids for uuid, _ in apps
    )


def wait_training():
    cards = training_gpus()
    while not idle(cards, snapshot(), applications()):
        print(f"等待训练设备{cards}空闲；不检查或停止范围外进程", flush=True)
        time.sleep(30)


def evaluation_gpus():
    required = training_gpus()
    while True:
        state, apps = snapshot(), applications()
        if idle(required, state, apps):
            selected = list(required)
            for g in range(len(required), 8):
                if idle([g], state, apps):
                    selected.append(g)
            return selected
        time.sleep(30)


def foreign_processes(root, descendant):
    state, apps = snapshot(), applications()
    ours = {uuid for uuid, pid in apps if descendant(pid, root)}
    protected = {state[g][0] for g in training_gpus()} | ours
    return sorted(
        {pid for uuid, pid in apps if uuid in protected and not descendant(pid, root)}
    )
