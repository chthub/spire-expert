"""离线验证器的结构/掩码单测；合成fixture只用于协议测试，不进入数据集。"""

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from train.sft.data import CHARACTERS, SYSTEM_PROMPT, validate_dataset, validate_row
from train.sft.prepare import ROOT, repository_path, tokenize_row


@pytest.fixture
def row():
    # 最小合成协议fixture，绝不落盘到训练数据目录。
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "测试协议\n合法动作:\n"
                    "- 动作: 1\n  说明: 测试动作一\n"
                    "- 动作: 2\n  说明: 测试动作二\n"
                ),
            },
        ],
        "completion": [{"role": "assistant", "content": '{"动作":1}'}],
        "metadata": {
            "character": "Ironclad",
            "seed": 10000,
            "split": "train",
            "step": 1,
            "phase": "event",
            "game_version": "v0.111.0",
            "neow_start": True,
            "hidden_info": "beliefdraw",
            "source": "Teacher/PPO+MCTS",
            "teacher_audited": False,
            "sims": 8,
            "boss_sims": 8,
            "legal_actions": [
                {"action": "event_choice", "idx": 0},
                {"action": "event_choice", "idx": 1},
            ],
            "teacher_action": {"action": "event_choice", "idx": 0},
        },
    }


@pytest.mark.parametrize("character", sorted(CHARACTERS))
def test_validate_all_five_characters(row, character):
    assert CHARACTERS == {"Ironclad", "Silent", "Defect", "Regent", "Necrobinder"}
    row["metadata"]["character"] = character
    validate_row(row, "train")


@pytest.mark.parametrize("name", ["负能量脉冲", "Negative Pulse", "负能量脉冲+"])
@pytest.mark.parametrize("location", ["牌组", "奖励选项"])
@pytest.mark.parametrize("character", ["Ironclad", "Necrobinder"])
def test_accept_necrobinder_cards_including_cross_class(row, name, location, character):
    row["metadata"]["character"] = character
    row["prompt"][1]["content"] += f"公开局面:\n  {location}:\n  - 名称: {name}\n"
    validate_row(row)


def test_shared_strike_defend_names_are_not_exclusive_content(row):
    row["prompt"][1]["content"] += (
        "公开局面:\n  牌组:\n  - 名称: 打击\n  - 名称: Defend\n"
    )
    validate_row(row)


def test_neow_sacrifice_is_not_sacrifice_card(row):
    row["prompt"][1]["content"] += "公开局面:\n  当前决策:\n    名称: 涅奥的牺牲\n"
    validate_row(row)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("character", "Unknown"),
        ("seed", 0),
        ("seed", 19),
        ("seed", 9999),
        ("seed", 20000),
        ("hidden_info", "clairvoyant"),
        ("neow_start", False),
        ("source", "mock"),
        ("game_version", "v0.107.1"),
    ],
)
def test_reject_provenance_and_split_violations(row, field, value):
    row["metadata"][field] = value
    with pytest.raises(ValueError):
        validate_row(row, "train")


@pytest.mark.parametrize(
    "answer",
    [
        '{"动作":true}',
        '{"动作":0}',
        '{"动作":3}',
        '{"动作":1,"理由":"编造理由"}',
        '{"路线组":"候选1"}',
    ],
)
def test_reject_illegal_or_fabricated_labels(row, answer):
    row["completion"][0]["content"] = answer
    with pytest.raises(ValueError):
        validate_row(row)


def test_reject_mismatched_teacher_action(row):
    row["metadata"]["teacher_action"]["idx"] = 1
    with pytest.raises(ValueError, match="老师动作"):
        validate_row(row)


@pytest.mark.parametrize(
    "split,seed",
    [("train", 10000), ("train", 19999), ("validation", 20000), ("validation", 29999)],
)
def test_accept_seed_split_boundaries(row, split, seed):
    row["metadata"].update(split=split, seed=seed)
    validate_row(row, split)


@pytest.mark.parametrize("seed", [0, 19, 10000, 19999, 30000])
def test_reject_validation_seed_leakage(row, seed):
    row["metadata"].update(split="validation", seed=seed)
    with pytest.raises(ValueError, match="种子"):
        validate_row(row, "validation")


@pytest.mark.parametrize("split,seed", [("train", 10000), ("validation", 20000)])
@pytest.mark.parametrize("action_count", [0, 1])
def test_reject_automatic_steps_as_training_rows(row, split, seed, action_count):
    row["metadata"].update(split=split, seed=seed)
    row["metadata"]["legal_actions"] = row["metadata"]["legal_actions"][:action_count]
    with pytest.raises(ValueError, match="至少两个合法动作"):
        validate_row(row, split)


def test_dataset_report_covers_all_characters_and_disjoint_seeds(row, tmp_path):
    for split, start in (("train", 10000), ("validation", 20000)):
        rows = []
        for index, character in enumerate(sorted(CHARACTERS)):
            sample = copy.deepcopy(row)
            sample["metadata"].update(
                character=character, seed=start + index, split=split
            )
            sample["prompt"][1]["content"] += (
                f"公开局面:\n  角色: {character}\n  测试种子: {start + index}\n"
            )
            rows.append(sample)
        (tmp_path / f"{split}.jsonl").write_text(
            "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in rows)
        )
    datasets, report = validate_dataset(tmp_path)
    for split in ("train", "validation"):
        assert len(datasets[split]) == report[split]["rows"] == 5
        assert report[split]["allowed_characters"] == sorted(CHARACTERS)
        assert report[split]["multi_action_only"] is True
        assert report[split]["character"] == dict.fromkeys(CHARACTERS, 1)
        assert "excluded_character" not in report[split]
        assert "held_out_content" not in report[split]
    assert not set(report["train"]["seeds"]) & set(report["validation"]["seeds"])


def test_validator_runtime_is_offline(row):
    script = """
import json
import sys
from train.sft.data import validate_row
validate_row(json.load(sys.stdin))
assert not {"sim", "eval", "sts2_rs", "datagen"} & {
    name.split(".")[0] for name in sys.modules
}
"""
    subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(row),
        text=True,
        capture_output=True,
        check=True,
        cwd=ROOT,
    )


class CharacterTokenizer:
    """仅测长度/边界拒绝逻辑；真实TRL掩码由prepare命令逐样本检查。"""

    eos_token_id = ord("!")

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "|".join(message["content"] for message in messages)
        return text + ("|" if add_generation_prompt else "!")

    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def test_no_prompt_loss_and_complete_answer(row):
    result = tokenize_row(row, CharacterTokenizer(), 10000)
    mask = result["completion_mask"]
    assert mask[-1] == 1
    assert mask.count(1) == len(row["completion"][0]["content"]) + 1
    assert mask[: mask.index(1)] == [0] * mask.index(1)


def test_refuse_truncation_instead_of_losing_answer(row):
    with pytest.raises(ValueError, match="禁止截断"):
        tokenize_row(row, CharacterTokenizer(), 8)


def test_repository_artifacts_cannot_escape():
    with pytest.raises(ValueError):
        repository_path("local/sft-checkpoint")
    assert repository_path("models/cache").is_relative_to(ROOT)


def test_training_modules_never_import_simulator_or_harness():
    for path in (ROOT / "train/sft").glob("*.py"):
        tree = ast.parse(path.read_text())
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                imports.append(node.module or "")
        assert not any(
            name.split(".")[0] in {"sim", "sts2_rs", "eval", "datagen"}
            for name in imports
        ), path


def test_config_is_engineering_smoke_only():
    config = json.loads((Path("train/sft/smoke.json")).read_text())
    assert 1 <= config["max_steps"] <= 5
    assert config["model"] == "models/Qwen3-4B-Instruct-2507"
    assert config["data"] == "data/sft/teacher-engineering-v4"
    assert config["output"] == "outputs/sft/qwen3-4b-smoke-v2"
    assert "excluded_character" not in config
