"""27B 适配：固定形状组批、关闭思考的模板包装、评测容器命令与GPU限制。"""

import argparse
from pathlib import Path

import pytest

from train.sft.knowledge_27b import (
    TARGET_PATTERNS,
    WIDTH_BUCKETS,
    NoThinkTokenizer,
    bucket_width,
    plan_bucketed,
)
from train.sft.knowledge_27b_eval import ROOT, docker_command, render_prompt_ids


def test_bucket_width_rounds_up_and_isolates_over_budget():
    assert bucket_width(91, 4096) == 96
    assert bucket_width(96, 4096) == 96
    assert bucket_width(97, 4096) == 112
    assert bucket_width(3360, 4096) == 4096
    assert bucket_width(5000, 4096) == 6144
    assert plan_bucketed(
        [5000, 100, 100], token_budget=4096, seed=1, epoch=0, shuffle=False
    )[-1] == [0]
    with pytest.raises(ValueError):
        bucket_width(9000, 4096)


def test_plan_bucketed_covers_rows_once_with_fixed_shapes():
    lengths = [((i * 37) % 900) + 20 for i in range(3000)]
    batches = plan_bucketed(lengths, token_budget=4096, seed=1, epoch=0)
    assert sorted(i for b in batches for i in b) == list(range(3000))
    shapes = set()
    for batch in batches:
        width = bucket_width(max(lengths[i] for i in batch), 4096)
        assert len({bucket_width(lengths[i], 4096) for i in batch}) == 1
        assert len(batch) <= 4096 // width
        shapes.add((4096 // width, width))
    assert len(shapes) <= len(WIDTH_BUCKETS)
    assert plan_bucketed(lengths, token_budget=4096, seed=1, epoch=0) == batches
    assert plan_bucketed(lengths, token_budget=4096, seed=1, epoch=1) != batches


def test_collate_fixed_keeps_supervised_tokens():
    torch = pytest.importorskip("torch")
    from train.sft.knowledge_27b import collate_fixed
    from train.sft.knowledge_fast import collate

    features = [
        {"input_ids": [1, 2, 3, 4, 5], "completion_mask": [0, 0, 1, 1, 1]},
        {"input_ids": [6, 7, 8], "completion_mask": [0, 1, 1]},
    ]
    plain = collate(features, [0, 1], 0)
    fixed = collate_fixed(features, [0, 1], 0, 4096)
    assert fixed["input_ids"].shape == (4096 // 96, 96)
    flat = fixed["input_ids"].reshape(-1)
    assert torch.equal(flat[fixed["positions"] + 1], plain["targets"])
    assert torch.equal(fixed["targets"], plain["targets"])
    assert fixed["loss_tokens"] == plain["loss_tokens"]


class _FakeTokenizer:
    eos_token_id = 9

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, conversation, **kwargs):
        self.calls.append(kwargs)
        return [1, 2]


def test_no_think_wrapper_forces_flag_and_passes_through():
    inner = _FakeTokenizer()
    wrapped = NoThinkTokenizer(inner)
    wrapped.apply_chat_template([], tokenize=False, enable_thinking=True)
    assert inner.calls[-1]["enable_thinking"] is False
    assert wrapped.eos_token_id == 9
    render_prompt_ids(inner, [{"role": "user", "content": "x"}])
    assert inner.calls[-1]["enable_thinking"] is False
    assert inner.calls[-1]["add_generation_prompt"] is True


def test_target_patterns_stay_inside_language_model():
    import re

    for pattern in TARGET_PATTERNS.values():
        assert re.fullmatch(pattern, "model.language_model.layers.3.self_attn.q_proj")
        assert re.fullmatch(pattern, "model.language_model.layers.0.mlp.down_proj")
        assert not re.fullmatch(pattern, "model.visual.blocks.0.attn.qkv")
        assert not re.fullmatch(pattern, "lm_head")
    assert not re.fullmatch(
        TARGET_PATTERNS["no-ab"], "model.language_model.layers.0.linear_attn.in_proj_a"
    )


def _eval_args(gpu: int) -> argparse.Namespace:
    return argparse.Namespace(
        gpu=gpu,
        output=ROOT / "outputs/sft/x",
        data_dir=Path("outputs/sft/knowledge-full-r1-20261116/input"),
        input="mid",
        base_model=ROOT / "models/Qwen3.8-27B",
        jobs_file=Path("jobs.json"),
        max_num_seqs=256,
        max_loras=8,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        shard=(0, 1),
        enforce_eager=False,
        limit=None,
        grader="public",
    )


def test_eval_docker_command_excludes_serving_gpu():
    command = docker_command(_eval_args(3))
    assert "train.sft.knowledge_27b_eval" in command
    assert command[command.index("--gpus") + 1] == "device=3"
    assert command[command.index("--grader") + 1] == "public"
    for gpu in (5, -1):
        with pytest.raises(ValueError):
            docker_command(_eval_args(gpu))
