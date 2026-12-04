"""异步评测快照只在权重完整后可见，原生Trainer不保存优化器。"""

import json
from pathlib import Path

import pytest

from train.sft.knowledge_snapshots import make_snapshot_callback, publish_snapshot
from train.sft.knowledge_train import load_config, parse_args


def test_checkpoint_interval_is_positive():
    args = parse_args(
        [
            "--data-dir",
            "unused",
            "--dataset-config",
            "qa_only",
            "--output",
            "unused",
            "--checkpoint-every-steps",
            "0",
        ]
    )
    with pytest.raises(ValueError, match="checkpoint-every-steps"):
        load_config(args)


def test_no_marker_for_incomplete_snapshot(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="完整"):
        publish_snapshot(
            tmp_path, tmp_path, global_step=500, epoch=0.1, phase="periodic"
        )
    assert not (tmp_path / "snapshot-ready.json").exists()


def test_sharded_snapshot_validates_all_shards(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {"a": "part1.safetensors", "b": "part2.safetensors"},
            }
        )
    )
    (tmp_path / "part1.safetensors").write_bytes(b"one")
    with pytest.raises(ValueError, match="完整"):
        publish_snapshot(
            tmp_path, tmp_path, global_step=500, epoch=0.1, phase="periodic"
        )
    (tmp_path / "part2.safetensors").write_bytes(b"two")
    record = publish_snapshot(
        tmp_path, tmp_path, global_step=500, epoch=0.1, phase="periodic"
    )
    assert record["kind"] == "full"
    assert len(record["weights"]) == 2
    assert (tmp_path / "snapshot-ready.json").is_file()
    assert not (tmp_path / "snapshot-ready.json.tmp").exists()


def test_real_cpu_trainer_snapshot_publication(tmp_path):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=16,
            n_embd=8,
            n_layer=1,
            n_head=1,
            n_positions=16,
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=2,
        per_device_train_batch_size=1,
        use_cpu=True,
        report_to=[],
        disable_tqdm=True,
        save_strategy="steps",
        save_steps=1,
        save_only_model=True,
    )
    trainer = transformers.Trainer(
        model=model,
        args=args,
        train_dataset=[{"input_ids": [1, 3, 2], "labels": [1, 3, 2]}],
        callbacks=[make_snapshot_callback()],
    )
    trainer.train()
    for step in (1, 2):
        folder = Path(tmp_path) / f"checkpoint-{step}"
        record = json.loads((folder / "snapshot-ready.json").read_text())
        assert record["global_step"] == step
        assert record["kind"] == "full"
        assert not record["optimizer_saved"]
        assert not (folder / "optimizer.pt").exists()
        assert (folder / "model.safetensors").stat().st_size > 0
