"""将真实老师的战略决策保存为离线 SFT 小样；不保存搜索树或隐藏状态。"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from sim.actions import ActionMenu, execute_auto_step, parse_decision, prepare_actions
from sim.env import CHARACTERS, GAME_VERSION, HONEST, SpireEnv, Teacher
from train.sft.data import SYSTEM_PROMPT, validate_row


def label_record(
    menu: ActionMenu,
    prompt: str,
    record: dict[str, Any] | None,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """将实际动作映射到同次菜单的等价目标组，保留原动作供审计。"""
    if record is None or record.get("phase") != menu.phase:
        raise ValueError("老师未行动或阶段与决策前菜单不同")
    if str(record.get("result", "")).startswith(("Invalid", "Error")):
        raise ValueError("老师动作执行失败")
    raw_action = record.get("action")
    canonical_action = menu.equivalent_action(raw_action) if isinstance(raw_action, dict) else None
    matches = [
        i for i, action in enumerate(menu.actions, 1) if action == canonical_action
    ]
    if len(matches) != 1:
        raise ValueError("老师动作未唯一匹配同次菜单")
    answer = json.dumps({"动作": matches[0]}, ensure_ascii=False, separators=(",", ":"))
    parse_decision(answer, menu)
    row = {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "completion": [{"role": "assistant", "content": answer}],
        "metadata": {
            **metadata,
            "phase": menu.phase,
            "legal_actions": list(menu.actions),
            "teacher_action": canonical_action,
            "teacher_raw_action": raw_action,
        },
    }
    validate_row(row)
    return row


def generate(
    output: Path,
    train_per_character: int = 32,
    validation_per_character: int = 8,
    sims: int = 128,
    boss_sims: int = 256,
    *,
    decision_mode: str = "agent",
) -> dict[str, Any]:
    if decision_mode not in {"agent", "parity"}:
        raise ValueError("decision_mode必须为agent或parity")
    if min(train_per_character, validation_per_character, sims, boss_sims) <= 0:
        raise ValueError("样本数和搜索预算必须为正")
    if os.environ.get("STS2_RUNAI_HONEST", "belief") != "belief":
        raise ValueError("禁止使用非诚实搜索环境配置")
    output.mkdir(parents=True, exist_ok=True)
    if any(
        (output / name).exists()
        for name in ("train.jsonl", "validation.jsonl", "manifest.json")
    ):
        raise ValueError("输出目录已有数据；请使用新的目录，避免覆盖")
    report: dict[str, Any] = {
        "game_version": GAME_VERSION,
        "hidden_info": HONEST,
        "neow_start": True,
        "strategic_only": True,
        "source": "PPO老师工程验收集",
        "characters": list(CHARACTERS),
        "multi_action_only": True,
        "input_mode": "independent",
        "decision_mode": decision_mode,
        "stable_order": True,
        "stable_map": True,
        "splits": {},
    }
    for split, count, first_seed in (
        ("train", train_per_character, 10000),
        ("validation", validation_per_character, 20000),
    ):
        counts: Counter[str] = Counter()
        rejections: Counter[str] = Counter()
        seeds: set[int] = set()
        with (output / f"{split}.jsonl").open("x", encoding="utf-8") as stream:
            for character_index, character in enumerate(CHARACTERS):
                accepted = 0
                for attempt in range(16):
                    if accepted >= count:
                        break
                    seed = first_seed + character_index + len(CHARACTERS) * attempt
                    seeds.add(seed)
                    # 冠军 PPO 使用冻结的固定奖励流，不能接收模型自选奖励动作。
                    env = SpireEnv().reset(seed, character=character, mode=decision_mode, player_choices=False)
                    teacher = Teacher(seed=seed, sims=sims, boss_sims=boss_sims)
                    pending: list[dict[str, Any]] = []
                    for step in range(1, 10001):
                        if env.is_over or accepted >= count:
                            break
                        if env.in_combat:
                            if teacher.step(env) is None:
                                raise RuntimeError("战斗老师未推进")
                            counts["combat_steps_not_exported"] += 1
                            continue
                        menu = prepare_actions(env, auto_steps=pending, stable_order=True, stable_map=True)
                        if len(menu.actions) == 1:
                            pending.append(execute_auto_step(env, menu, step=step))
                            counts["auto_steps_not_exported"] += 1
                            continue
                        prompt = menu.prompt()  # 必须在真实老师推进游戏前冻结公开文本
                        metadata = {
                            "split": split,
                            "seed": seed,
                            "character": character,
                            "step": step,
                            "source": "Teacher/PPO+MCTS",
                            "game_version": GAME_VERSION,
                            "neow_start": True,
                            "ascension": 0,
                            "hidden_info": HONEST,
                            "sims": sims,
                            "boss_sims": boss_sims,
                            "teacher_audited": False,
                            "decision_mode": decision_mode,
                        }
                        record = teacher.step(env)
                        try:
                            row = label_record(menu, prompt, record, metadata)
                        except ValueError as exc:
                            rejections[str(exc)] += 1
                            if record is None:
                                break
                            continue
                        finally:
                            pending.clear()
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stream.flush()
                        counts[f"phase/{menu.phase}"] += 1
                        counts[f"character/{character}"] += 1
                        accepted += 1
                if accepted != count:
                    raise RuntimeError(f"{split}/{character}仅生成{accepted}/{count}条")
        report["splits"][split] = {
            "rows": count * len(CHARACTERS),
            "seeds": sorted(seeds),
            "counts": dict(counts),
            "rejections": dict(rejections),
        }
    (output / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-per-character", type=int, default=32)
    parser.add_argument("--validation-per-character", type=int, default=8)
    parser.add_argument("--sims", type=int, default=128)
    parser.add_argument("--boss-sims", type=int, default=256)
    parser.add_argument("--decision-mode", choices=("agent", "parity"), default="agent")
    args = parser.parse_args()
    print(
        json.dumps(
            generate(
                args.output,
                args.train_per_character,
                args.validation_per_character,
                args.sims,
                args.boss_sims,
                decision_mode=args.decision_mode,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
