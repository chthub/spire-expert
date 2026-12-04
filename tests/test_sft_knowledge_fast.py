"""提速训练的组批、掩码位置、学习率与损失等价性；评测入口的分片与GPU限制。"""

import argparse
import itertools
import json
from pathlib import Path

import pytest

from train.sft.knowledge_fast import (
    batch_composition,
    build_plan,
    group_steps,
    learning_rate_at,
    parse_args,
    plan_microbatches,
    split_validation,
)
from train.sft.knowledge_fast_eval import (
    docker_command,
    load_jobs,
    max_lora_rank,
    parse_shard,
    select_shard,
)


def test_plan_respects_budget_and_covers_every_row_once():
    lengths = [((i * 37) % 300) + 5 for i in range(2000)]
    batches = plan_microbatches(
        lengths, token_budget=1024, seed=1, epoch=0, sort_window=256
    )
    flat = sorted(i for batch in batches for i in batch)
    assert flat == list(range(2000))
    for batch in batches:
        assert len(batch) * max(lengths[i] for i in batch) <= 1024
    again = plan_microbatches(
        lengths, token_budget=1024, seed=1, epoch=0, sort_window=256
    )
    assert again == batches
    other = plan_microbatches(
        lengths, token_budget=1024, seed=1, epoch=1, sort_window=256
    )
    assert other != batches


def test_plan_isolates_oversized_rows_and_fixed_rows_mode():
    lengths = [10, 5000, 10, 10]
    batches = plan_microbatches(lengths, token_budget=100, seed=0, epoch=0)
    assert [1] in batches
    fixed = plan_microbatches(
        lengths, token_budget=1, seed=0, epoch=0, rows_per_batch=3
    )
    assert [len(batch) for batch in fixed] == [3, 1]


def test_group_steps_assigns_ranks_and_counts_dropped_tail():
    micro = [[i] for i in range(11)]
    steps, dropped = group_steps(micro, world_size=2, accumulation=2)
    assert dropped == 3 and len(steps) == 2
    assert steps[0] == [[[0], [2]], [[1], [3]]]


def test_batch_composition_marks_mixed_batches():
    types = ["qa", "qa", "entity_document"]
    assert batch_composition([[0, 1], [2], [1, 2]], types) == {
        "qa": 1,
        "entity_document": 1,
        "mixed": 1,
    }


def test_learning_rate_schedule():
    lrs = [learning_rate_at(s, 100, 1e-3, 0.1, "cosine", 0.0) for s in range(100)]
    assert lrs[0] == pytest.approx(1e-4) and lrs[9] == pytest.approx(1e-3)
    assert lrs[10] == pytest.approx(1e-3)
    assert lrs[-1] < 1e-5 and all(a >= b for a, b in itertools.pairwise(lrs[10:]))
    floor = learning_rate_at(99, 100, 1e-3, 0.0, "cosine", 0.1)
    assert floor >= 1e-4
    assert learning_rate_at(50, 100, 1e-3, 0.0, "constant", 0.0) == 1e-3


def test_cli_defaults_alpha_to_twice_rank():
    args = parse_args(
        [
            "--data-dir",
            "d",
            "--dataset-config",
            "qa_only",
            "--output",
            "o",
            "--learning-rate",
            "1e-4",
            "--lora-r",
            "16",
        ]
    )
    assert args.lora_alpha == 32
    with pytest.raises(ValueError):
        parse_args(
            ["--data-dir", "d", "--dataset-config", "qa_only", "--output", "o"]
            + ["--learning-rate", "0"]
        )


def test_collate_positions_match_trl_labels_and_loss_equals_hf():
    """右侧 padding 不传 mask 的监督位置损失，与 HF 带 mask＋TRL labels 的损失一致。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from train.sft.knowledge_fast import build_loss_module, collate

    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=11,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
            eos_token_id=2,
            use_cache=False,
            attn_implementation="sdpa",
        )
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=2, lora_alpha=4, target_modules="all-linear", init_lora_weights=False
        ),
    )
    features = [
        {"input_ids": [3, 4, 5, 2], "completion_mask": [0, 0, 1, 1]},
        {"input_ids": [3, 6, 7, 8, 9, 2], "completion_mask": [1, 1, 1, 1, 1, 1]},
        {"input_ids": [4, 3, 2], "completion_mask": [0, 1, 1]},
    ]
    batch = collate(features, [0, 1, 2], pad_token_id=0)
    assert batch["loss_tokens"] == sum(sum(f["completion_mask"][1:]) for f in features)
    assert batch["padded_tokens"] == 18 and batch["real_tokens"] == 13
    module = build_loss_module(model, chunk_tokens=3, full_logits=False)
    ours = module(batch["input_ids"], batch["positions"], batch["targets"])
    full = build_loss_module(model, chunk_tokens=3, full_logits=True)(
        batch["input_ids"], batch["positions"], batch["targets"]
    )
    width = batch["input_ids"].shape[1]
    attention = torch.zeros_like(batch["input_ids"])
    labels = torch.full_like(batch["input_ids"], -100)
    for row, feature in enumerate(features):
        n = len(feature["input_ids"])
        attention[row, :n] = 1
        for t, keep in enumerate(feature["completion_mask"]):
            if keep:
                labels[row, t] = feature["input_ids"][t]
    assert width == 6
    reference = model(
        input_ids=batch["input_ids"], attention_mask=attention, labels=labels
    ).loss
    torch.testing.assert_close(
        ours / batch["loss_tokens"], reference, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(full, ours, atol=1e-5, rtol=1e-5)
    ours.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in model.named_parameters()
        if "lora_" in n
    )


def test_full_finetune_loss_and_bf16_snapshot(tmp_path):
    """全参数微调：无 PEFT 包装也能算损失并回传到全部权重；快照为 BF16 且可重载。"""
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from train.sft.knowledge_fast import build_loss_module, collate, save_full_bf16

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=11,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        pad_token_id=0,
        eos_token_id=2,
        use_cache=False,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
    model = Qwen3ForCausalLM(config)
    features = [{"input_ids": [3, 4, 5, 2], "completion_mask": [0, 0, 1, 1]}]
    batch = collate(features, [0], pad_token_id=0)
    loss = build_loss_module(model, chunk_tokens=3, full_logits=False)(
        batch["input_ids"], batch["positions"], batch["targets"]
    )
    loss.backward()
    grad = dict(model.named_parameters())["model.layers.0.mlp.down_proj.weight"].grad
    assert grad is not None and grad.abs().sum() > 0

    class Tokenizer:
        def save_pretrained(self, path: str) -> None:
            (Path(path) / "tokenizer.json").write_text("{}")

    save_full_bf16(model, Tokenizer(), tmp_path / "snap")
    assert (tmp_path / "snap" / "tokenizer.json").is_file()
    reloaded = Qwen3ForCausalLM.from_pretrained(tmp_path / "snap", dtype=torch.bfloat16)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(
            reloaded.state_dict()[name], value.to(torch.bfloat16)
        )
    assert model.dtype == torch.float32


def test_eval_shards_and_gpu_guard(tmp_path):
    assert parse_shard("1/3") == (1, 3)
    with pytest.raises(ValueError):
        parse_shard("3/3")
    items = list(range(10))
    shards = [select_shard(items, (i, 3)) for i in range(3)]
    assert sorted(i for shard in shards for i in shard) == items
    adapter = tmp_path / "ckpt"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 64}))
    jobs_file = tmp_path / "jobs.json"
    jobs_file.write_text(
        json.dumps(
            [
                {"name": "base", "checkpoint": None},
                {"name": "a-1", "checkpoint": str(adapter)},
            ]
        )
    )
    jobs = load_jobs(jobs_file, tmp_path / "out")
    assert [job["name"] for job in jobs] == ["base", "a-1"]
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 128}))
    assert max_lora_rank(load_jobs(jobs_file, tmp_path / "out")) == 128
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 512}))
    with pytest.raises(ValueError, match="rank"):
        load_jobs(jobs_file, tmp_path / "out")

    args = argparse.Namespace(
        gpu=5, output=Path(__file__).resolve().parents[1] / "outputs/x"
    )
    with pytest.raises(ValueError, match="GPU5"):
        docker_command(args)


def test_build_plan_handles_uneven_epochs_and_fractions():
    plans = [[f"a{i}" for i in range(10)], [f"b{i}" for i in range(8)]]
    full = build_plan(plans, 2.0)
    assert len(full) == 18 and full[-1] == (2.0, "b7")
    half = build_plan(plans, 1.5)
    assert len(half) == 14 and half[-1] == (1.5, "b3")


def test_split_validation_matches_stability_holdout_rule():
    import math
    import random

    features = [
        {"input_ids": [i, i + 1], "completion_mask": [0, 1]} for i in range(103)
    ]
    types = ["qa"] * 100 + ["entity_document"] * 3
    train, train_types, held, report = split_validation(features, types, 0.02, 7)
    expected = set(random.Random(7).sample(range(100), math.ceil(100 * 0.02)))
    assert report["held_out_indices"] == sorted(expected) and len(held) == 2
    assert len(train) == 101 and train_types.count("entity_document") == 3
    assert all(features[i] not in train for i in expected)


def test_runner_groups_commands_and_nonzero_scoring(tmp_path):
    from train.sft.knowledge_fast_run import (
        gpu_groups,
        graded_scores,
        is_nonzero_calculation,
        markdown,
        train_command,
    )
    from train.sft.knowledge_fast_run import (
        parse_args as run_args,
    )

    assert gpu_groups([0, 1, 2, 3, 4], 2) == [[0, 1], [2, 3]]
    with pytest.raises(ValueError, match="GPU5"):
        run_args(["--data-dir", "d", "--output", "o", "--gpus", "4,5"])
    args = run_args(
        ["--data-dir", "d", "--output", "o", "--gpus", "6,7", "--gpus-per-run", "2"]
    )
    command = train_command(args, "qa_only", [6, 7], tmp_path / "run")
    assert "--nproc-per-node=2" in command and "--compile" in command
    assert command[command.index("--learning-rate") + 1] == "0.0002"
    assert is_nonzero_calculation({"question_type": "upgrade", "answer": 3})
    assert not is_nonzero_calculation({"question_type": "upgrade", "answer": 0})
    assert not is_nonzero_calculation({"question_type": "number", "answer": 3})
    assert not is_nonzero_calculation({"question_type": "hp_change", "answer": True})
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps({"strict": {"correct": 1}, "loose": {"correct": 2}, "truncated": 0})
    )
    rows = [
        {
            "item": {"question_type": "upgrade", "answer": 2},
            "strict": {"correct": True},
            "loose": {"correct": True},
        },
        {
            "item": {"question_type": "hp_change", "answer": 0},
            "strict": {"correct": False},
            "loose": {"correct": True},
        },
    ]
    summary.with_suffix(".graded.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    scores = graded_scores(summary)
    assert scores["nonzero_total"] == 1 and scores["nonzero_strict"] == 1
    point = {"strict": 1, "loose": 2, "epoch": 3.0}
    text = markdown(
        [
            {
                "config": "qa_only",
                "train_minutes": 1.0,
                "eval_minutes": 2.0,
                "input_tokens_per_second": 9000.0,
                "mid_best": point,
                "mid_final": point,
                "full_final": scores,
            }
        ],
        3.0,
    )
    assert "| qa_only |" in text and "1/1" in text


def test_public_grader_scoring_and_breakdowns(tmp_path):
    from eval import knowledge_exam
    from train.sft.knowledge_fast_eval import score_public

    items = [
        {
            "id": f"q{i}",
            "question": "打击造成多少伤害？",
            "answer": 6,
            "category": "cards",
            "question_type": "number",
            "character": None,
            "entity_id": "STRIKE",
            "metadata": {
                "source_class": cls,
                "exam_skill": "单点记忆",
                "template_seen": "unseen",
            },
        }
        for i, cls in enumerate(["base", "batch2", "base"])
    ]
    replies = ['{"答案": 6}', "答案是6", '{"答案": 6']
    finish = ["stop", "stop", "length"]
    raw = tmp_path / "predictions.jsonl"
    raw.write_text(
        "".join(
            json.dumps(
                {
                    "id": item["id"],
                    "messages": knowledge_exam.build_messages(item),
                    "content": reply,
                    "finish_reason": reason,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                },
                ensure_ascii=False,
            )
            + "\n"
            for item, reply, reason in zip(items, replies, finish, strict=True)
        )
    )
    summary = score_public(knowledge_exam, items, raw, tmp_path / "summary.json")
    assert summary["strict"]["correct"] == 1 and summary["truncated"] == 1
    assert summary["loose"]["correct"] == 2
    by_class = {
        g["source_class"]: g["correct"] for g in summary["strict"]["by_source_class"]
    }
    assert by_class == {"base": 1, "batch2": 0}
    assert (
        "by_exam_skill" in summary["loose"] and "by_template_seen" in summary["loose"]
    )
    graded = (tmp_path / "summary.graded.jsonl").read_text().splitlines()
    assert len(graded) == 3 and json.loads(graded[2])["truncated"] is True


def test_mixture_selection_and_epoch_sampling():
    from train.sft.knowledge_fast import apply_mixture, mixture_epoch_indices

    ids = ["a0", "a1", "a2", "a3", "b0", "b1", "doc0", "x"]
    mixture = {
        "files": ["qa.jsonl", "entity_documents.jsonl"],
        "ids": {
            "qa.jsonl": {"base": ["a0", "a1", "a2", "a3"], "combo": ["b0", "b1"]},
            "entity_documents.jsonl": {"base": ["doc0"]},
        },
        "class_weights": {"base": 1.0, "combo": 1.5},
    }
    keep, classes, weights, report = apply_mixture(mixture, ids)
    assert keep == [0, 1, 2, 3, 4, 5, 6] and report["rows_by_class"] == {
        "base": 5,
        "combo": 2,
    }
    first = mixture_epoch_indices(classes, weights, seed=1, epoch=0)
    assert sorted(i for i in first if classes[i] == "base") == [0, 1, 2, 3, 6]
    assert len([i for i in first if classes[i] == "combo"]) == 3
    assert mixture_epoch_indices(classes, weights, 1, 0) == first
    half = mixture_epoch_indices(classes, {"base": 0.5, "combo": 0.0}, 1, 0)
    assert len(half) == round(0.5 * 5) and not any(classes[i] == "combo" for i in half)
    batches = plan_microbatches(
        [5] * 7, token_budget=10, seed=0, epoch=0, indices=first
    )
    assert sorted(i for b in batches for i in b) == sorted(first)
    with pytest.raises(ValueError, match="不在数据文件"):
        apply_mixture(mixture, ids[:-3])
