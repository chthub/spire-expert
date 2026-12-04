"""仅验证落盘文本；本模块及训练入口不得导入模拟器或评测 harness。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from public_menu import displayed_actions
from strategic_prompt import SYSTEM_PROMPT

CHARACTERS = {"Ironclad", "Silent", "Defect", "Regent", "Necrobinder"}


def validate_row(row: dict[str, Any], split: str | None = None) -> None:
    metadata = row["metadata"]
    if metadata["character"] not in CHARACTERS:
        raise ValueError("未知训练角色")
    actual_split = metadata["split"]
    if actual_split not in ("train", "validation") or (
        split is not None and actual_split != split
    ):
        raise ValueError("数据集划分不符")
    start, end = (10000, 20000) if actual_split == "train" else (20000, 30000)
    if not start <= metadata["seed"] < end:
        raise ValueError("种子不在划分区间；0—19保留给基线")
    if (
        metadata["game_version"] != "v0.111.0"
        or metadata["neow_start"] is not True
        or metadata["hidden_info"] != "beliefdraw"
        or metadata["source"] != "Teacher/PPO+MCTS"
        or metadata["teacher_audited"] is not False
        or metadata["sims"] <= 0
        or metadata["boss_sims"] <= 0
    ):
        raise ValueError("来源、版本、开局或搜索配置不符")
    if metadata.get("phase") == "combat":
        raise ValueError("当前工程数据集只接收战略决策")
    prompt = row["prompt"]
    completion = row["completion"]
    if (
        len(prompt) != 2
        or prompt[0] != {"role": "system", "content": SYSTEM_PROMPT}
        or prompt[1]["role"] != "user"
        or len(completion) != 1
        or completion[0]["role"] != "assistant"
    ):
        raise ValueError("对话格式不符")
    answer = json.loads(completion[0]["content"])
    actions = metadata["legal_actions"]
    if len(actions) <= 1:
        raise ValueError("战略训练样本必须有至少两个合法动作；单选由执行器自动推进")
    if (
        not isinstance(answer, dict)
        or set(answer) != {"动作"}
        or type(answer["动作"]) is not int
        or not 1 <= answer["动作"] <= len(actions)
    ):
        raise ValueError("答案必须只含合法整数动作编号")
    if actions[answer["动作"] - 1] != metadata["teacher_action"]:
        raise ValueError("答案与真实老师动作不一致")
    if sum(action == metadata["teacher_action"] for action in actions) != 1:
        raise ValueError("老师动作必须唯一匹配")
    public = yaml.safe_load(prompt[1]["content"].split("\n", 1)[1])
    if [item["动作"] for item in displayed_actions(public)] != list(
        range(1, len(actions) + 1)
    ):
        raise ValueError("公开菜单与审计菜单不一致")


def load_rows(path: Path, split: str) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"{path}没有样本")
    for row in rows:
        validate_row(row, split)
    keys = [
        (r["metadata"]["seed"], r["metadata"]["character"], r["metadata"]["step"])
        for r in rows
    ]
    if len(keys) != len(set(keys)):
        raise ValueError("同一角色同一种子的决策步重复")
    return rows


def validate_dataset(
    directory: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    datasets = {
        split: load_rows(directory / f"{split}.jsonl", split)
        for split in ("train", "validation")
    }
    train_seeds = {r["metadata"]["seed"] for r in datasets["train"]}
    validation_seeds = {r["metadata"]["seed"] for r in datasets["validation"]}
    if train_seeds & validation_seeds:
        raise ValueError("训练与验证种子重叠")
    train_prompts = {r["prompt"][1]["content"] for r in datasets["train"]}
    if any(r["prompt"][1]["content"] in train_prompts for r in datasets["validation"]):
        raise ValueError("训练与验证公开提示完全重复")
    for split, rows in datasets.items():
        labels: dict[str, set[str]] = {}
        for row in rows:
            labels.setdefault(row["prompt"][1]["content"], set()).add(
                row["completion"][0]["content"]
            )
        if any(len(answers) > 1 for answers in labels.values()):
            raise ValueError(f"{split}存在同一公开提示的冲突标签")
    report = {
        split: {
            "rows": len(rows),
            "legal_labels": len(rows),
            "strategic_only": True,
            "allowed_characters": sorted(CHARACTERS),
            "multi_action_only": True,
            "duplicate_prompts": len(rows)
            - len({r["prompt"][1]["content"] for r in rows}),
            "phase": dict(Counter(r["metadata"]["phase"] for r in rows)),
            "character": dict(Counter(r["metadata"]["character"] for r in rows)),
            "seeds": sorted({r["metadata"]["seed"] for r in rows}),
        }
        for split, rows in datasets.items()
    }
    return datasets, report
