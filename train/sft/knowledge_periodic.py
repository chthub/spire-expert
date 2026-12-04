"""纯离线的在内存模型生成回调；评分仅交给禁用 GPU 的独立子进程。"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any


def load_eval_spec(path: Path) -> dict[str, Any]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("schema_version") != 1:
        raise ValueError("eval-spec 必须为 schema_version=1 的 JSON 对象")
    sets = spec.get("sets")
    if not isinstance(sets, dict) or not sets:
        raise ValueError("eval-spec 必须包含非空 sets")
    for name, rows in sets.items():
        if not isinstance(name, str) or not name or not isinstance(rows, list):
            raise ValueError("评测集合名称或条目列表无效")
        seen = set()
        for row in rows:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("id"), str)
                or not row["id"]
            ):
                raise ValueError("评测条目必须包含非空字符串 id")
            if row["id"] in seen:
                raise ValueError(f"评测集合 {name} 包含重复 id: {row['id']}")
            seen.add(row["id"])
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("评测条目必须包含非空 messages")
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in {"system", "user", "assistant"}
                    or not isinstance(message.get("content"), str)
                ):
                    raise ValueError("评测消息必须使用普通文本 role/content")
            if messages[-1]["role"] != "user":
                raise ValueError("评测 messages 必须以 user 消息结束")
            cap = 512 if name == "training_qa" else 1024
            limit = row.get("max_new_tokens", cap)
            if type(limit) is not int or not 1 <= limit <= cap:
                raise ValueError(f"{name} max_new_tokens 必须在 1—{cap} 内")
    command = spec.get("score_command")
    if command is not None:
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(arg, str) and arg for arg in command)
        ):
            raise ValueError("score_command 必须为非空字符串数组")
        joined = " ".join(command)
        if "{input}" not in joined or "{output}" not in joined:
            raise ValueError("score_command 必须包含 {input} 和 {output}")
    timeout = spec.get("score_timeout_seconds", 300)
    if (
        not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("score_timeout_seconds 必须为有限正数")
    return spec


def score_predictions(spec: dict[str, Any], raw: Path, summary: Path) -> dict[str, Any]:
    command = spec.get("score_command")
    if command is None:
        return {"enabled": False}
    command = [
        arg.replace("{input}", str(raw)).replace("{output}", str(summary))
        for arg in command
    ]
    started = time.perf_counter()
    with (
        summary.with_suffix(".stdout.log").open("w", encoding="utf-8") as stdout,
        summary.with_suffix(".stderr.log").open("w", encoding="utf-8") as stderr,
    ):
        result = subprocess.run(
            command,
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "NVIDIA_VISIBLE_DEVICES": "none",
            },
            stdout=stdout,
            stderr=stderr,
            timeout=spec.get("score_timeout_seconds", 300),
            check=False,
        )
    if result.returncode:
        raise RuntimeError(
            f"独立评分子进程失败，exit={result.returncode}；见 {summary.with_suffix('.stderr.log')}"
        )
    scores = json.loads(summary.read_text(encoding="utf-8"))
    return {
        "enabled": True,
        "elapsed_seconds": time.perf_counter() - started,
        "summary_path": str(summary),
        "scores": scores,
    }


def entity_strict_metric(
    scores: dict[str, Any], event: dict[str, Any]
) -> dict[str, Any]:
    """只读取 CPU 评分 JSON 的 exam.entity.strict，不在训练进程判题。"""
    snapshot = scores
    if "snapshots" in scores:
        matches = [
            item
            for item in scores["snapshots"]
            if item.get("global_step") == event["global_step"]
            and item.get("epoch") == event["epoch"]
            and item.get("phase", event["phase"]) == event["phase"]
        ]
        if len(matches) != 1:
            raise ValueError(
                "best checkpoint 需要唯一匹配当前 epoch/step 的评分 snapshot"
            )
        snapshot = matches[0]
    scope = snapshot.get("sets", snapshot)["exam"]["entity"]
    if scope.get("complete", True) is not True:
        raise ValueError("exam.entity 评分不完整，禁止据此选择 best checkpoint")
    strict = scope["strict"]
    accuracy = strict["accuracy"]
    if (
        isinstance(accuracy, bool)
        or not isinstance(accuracy, (int, float))
        or not math.isfinite(accuracy)
        or not 0 <= accuracy <= 1
    ):
        raise ValueError("exam.entity.strict.accuracy 必须为 0—1 的有限数值")
    denominator = strict.get("accuracy_denominator", strict.get("total"))
    correct = strict.get("correct")
    if denominator is not None:
        if type(denominator) is not int or denominator <= 0:
            raise ValueError("best checkpoint 评分分母必须为正整数")
        if correct is not None and (
            type(correct) is not int
            or not 0 <= correct <= denominator
            or not math.isclose(accuracy, correct / denominator, abs_tol=1e-12)
        ):
            raise ValueError("best checkpoint 评分与正确题数／分母不一致")
    return {"score": float(accuracy), "correct": correct, "denominator": denominator}


class PeriodicEvaluator:
    """持有纯文本 spec 和曲线索引，不复制权重、不保存周期 checkpoint。"""

    def __init__(
        self,
        spec_path: Path,
        output: Path,
        *,
        every_epochs: float | None = None,
        every_steps: int | None = None,
        batch_size: int = 1,
        max_new_tokens: int = 1024,
        baseline: bool = True,
        save_best_checkpoint: bool = False,
        base_model_path: Path | None = None,
    ) -> None:
        if type(batch_size) is not int or not 1 <= batch_size <= 4:
            raise ValueError("eval batch_size 必须在 1—4 内")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 1024:
            raise ValueError(
                "默认 eval max_new_tokens 必须在 1—1024 内；training_qa 上限为 512"
            )
        if every_epochs is None and every_steps is None:
            every_epochs = 5.0
        if every_epochs is not None and (
            not math.isfinite(every_epochs) or every_epochs <= 0
        ):
            raise ValueError("eval every_epochs 必须为有限正数")
        if every_steps is not None and (
            type(every_steps) is not int or every_steps <= 0
        ):
            raise ValueError("eval every_steps 必须为正整数")
        self.spec_path = spec_path.resolve()
        self.spec = load_eval_spec(self.spec_path)
        if save_best_checkpoint and (
            not baseline
            or base_model_path is None
            or not self.spec.get("score_command")
            or not self.spec["sets"].get("exam")
        ):
            raise ValueError(
                "--save-best-checkpoint 需要 baseline、base 模型路径、非空 exam 和 score_command"
            )
        self.save_best_checkpoint = save_best_checkpoint
        self.base_model_path = (
            base_model_path.resolve() if base_model_path is not None else None
        )
        self.best_checkpoint: dict[str, Any] | None = None
        self.spec_sha256 = hashlib.sha256(self.spec_path.read_bytes()).hexdigest()
        self.output = output.resolve()
        self.every_epochs = every_epochs
        self.every_steps = every_steps
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.baseline = baseline
        self.next_epoch = every_epochs
        self.last_step: int | None = None
        self.last_predictions: Path | None = None
        self.events: list[dict[str, Any]] = []
        self.total_seconds = 0.0

    def report(self) -> dict[str, Any]:
        return {
            "spec_path": str(self.spec_path),
            "spec_sha256": self.spec_sha256,
            "output": str(self.output),
            "every_epochs": self.every_epochs,
            "every_steps": self.every_steps,
            "batch_size": self.batch_size,
            "default_max_new_tokens": self.max_new_tokens,
            "total_seconds": self.total_seconds,
            "best": self.best_checkpoint,
            "events": self.events,
        }

    def consider_best(self, model: Any, tokenizer: Any, event: dict[str, Any]) -> None:
        """严格改善才覆盖同一个 best 目录；baseline 仅记录原始模型路径。"""
        if not self.save_best_checkpoint:
            return
        measured = entity_strict_metric(event["scoring"]["scores"], event)
        baseline = event["phase"] == "baseline"
        if self.best_checkpoint is None and not baseline:
            raise ValueError("保存 best checkpoint 前必须先完成 baseline 评分")
        if (
            self.best_checkpoint is not None
            and measured["score"] <= self.best_checkpoint["score"]
        ):
            return
        started = time.perf_counter()
        if baseline:
            assert self.base_model_path is not None
            path = self.base_model_path
            baseline_score = measured["score"]
        else:
            assert self.best_checkpoint is not None
            baseline_score = self.best_checkpoint["baseline_score"]
            path = self.output.parent / "best"
            # 使用公开 save_pretrained API；全参数存模型、PEFT 仅存 adapter。
            # 同一路径覆盖，HF 负责清理旧权重分片；不保存 optimizer/state。
            model.save_pretrained(str(path), safe_serialization=True)
            tokenizer.save_pretrained(str(path))
        best = {
            "checkpoint": str(path),
            **measured,
            "epoch": event["epoch"],
            "global_step": event["global_step"],
            "kind": "baseline" if baseline else "trained",
            "metric": "exam.entity.strict.accuracy",
            "baseline_score": baseline_score,
            "score_summary_path": event["scoring"]["summary_path"],
            "save_seconds": time.perf_counter() - started,
        }
        (self.output.parent / "best-checkpoint.json").write_text(
            json.dumps(best, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        self.best_checkpoint = best

    def _generate_rows(
        self,
        model: Any,
        tokenizer: Any,
        sets: dict[str, list[dict[str, Any]]],
        stream: Any,
        *,
        epoch: float,
        global_step: int,
        phase: str,
    ) -> dict[str, int]:
        import torch
        from transformers import GenerationConfig

        counts: dict[str, int] = {}
        device = next(model.parameters()).device
        for set_name, rows in sets.items():
            # 仅将连续且 max_new_tokens 相同的条目放入同批，保持原题顺序。
            start = 0
            while start < len(rows):
                default_limit = min(
                    self.max_new_tokens, 512 if set_name == "training_qa" else 1024
                )
                limit = rows[start].get("max_new_tokens", default_limit)
                stop = start + 1
                while (
                    stop < min(start + self.batch_size, len(rows))
                    and rows[stop].get("max_new_tokens", default_limit) == limit
                ):
                    stop += 1
                chunk = rows[start:stop]
                prompts = [
                    tokenizer.apply_chat_template(
                        row["messages"], tokenize=False, add_generation_prompt=True
                    )
                    for row in chunk
                ]
                encoded = tokenizer(
                    prompts,
                    add_special_tokens=False,
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                    return_token_type_ids=False,
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                width = encoded["input_ids"].shape[1]
                context_limit = getattr(model.config, "max_position_embeddings", None)
                if isinstance(context_limit, int) and width + limit > context_limit:
                    raise ValueError(
                        f"评测输入 {width} + 输出预算 {limit} 超出模型上下文 {context_limit}；禁止截断"
                    )
                generation_config = GenerationConfig(
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=limit,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
                started = time.perf_counter()
                with (
                    torch.inference_mode(),
                    torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=device.type == "cuda",
                    ),
                ):
                    sequences = model.generate(
                        **encoded,
                        generation_config=generation_config,
                        use_model_defaults=False,
                        do_sample=False,
                        max_new_tokens=limit,
                        use_cache=True,
                        synced_gpus=False,
                        return_dict_in_generate=False,
                        output_scores=False,
                        output_logits=False,
                    )
                # .cpu() 同步生成；只保留小型 token IDs，不保留 logits 或 KV cache。
                generated = sequences[:, width:].detach().cpu().tolist()
                input_ids = encoded["input_ids"].detach().cpu().tolist()
                attention = encoded["attention_mask"].detach().cpu().tolist()
                elapsed = time.perf_counter() - started
                for row, prompt, ids, mask, tokens in zip(
                    chunk, prompts, input_ids, attention, generated, strict=True
                ):
                    raw_tokens = tokens
                    eos = tokenizer.eos_token_id
                    ended = eos is not None and eos in tokens
                    if ended:
                        tokens = tokens[: tokens.index(eos) + 1]
                    prompt_ids = [
                        token for token, keep in zip(ids, mask, strict=True) if keep
                    ]
                    record = {
                        "set_name": set_name,
                        "id": row["id"],
                        "content": tokenizer.decode(tokens, skip_special_tokens=True),
                        "raw_content": tokenizer.decode(
                            tokens, skip_special_tokens=False
                        ),
                        "finish_reason": "stop" if ended else "length",
                        "epoch": epoch,
                        "global_step": global_step,
                        "phase": phase,
                        "messages": row["messages"],
                        "prompt": prompt,
                        "input_token_ids": prompt_ids,
                        "generated_token_ids": tokens,
                        "raw_generated_token_ids": raw_tokens,
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(tokens),
                            "total_tokens": len(prompt_ids) + len(tokens),
                        },
                        "max_new_tokens": limit,
                        "generation_batch_size": len(chunk),
                        "padded_input_tokens": width,
                        "batch_generation_seconds": elapsed,
                    }
                    stream.write(
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    counts[set_name] = counts.get(set_name, 0) + 1
                stream.flush()
                del sequences, encoded, generated, input_ids, attention
                start = stop
        return counts

    def evaluate(
        self, model: Any, tokenizer: Any, *, global_step: int, epoch: float, phase: str
    ) -> dict[str, Any]:
        import torch

        started = time.perf_counter()
        directory = self.output / f"step-{global_step:08d}-epoch-{epoch:09.4f}-{phase}"
        directory.mkdir(parents=True, exist_ok=False)
        raw = directory / "predictions.jsonl"
        model_was_training = model.training
        old_cache = model.config.use_cache
        old_padding = tokenizer.padding_side
        counts: dict[str, int] = {}
        reuse = (
            phase == "final"
            and self.last_step == global_step
            and self.last_predictions is not None
        )
        selected = {
            name: rows
            for name, rows in self.spec["sets"].items()
            if phase == "final" or name != "training_qa"
        }
        if reuse:
            selected = {
                name: rows for name, rows in selected.items() if name == "training_qa"
            }
        try:
            model.eval()
            model.config.use_cache = True
            tokenizer.padding_side = "left"
            if next(model.parameters()).device.type == "cuda":
                torch.cuda.empty_cache()
            with raw.open("w", encoding="utf-8") as stream:
                if reuse:
                    assert self.last_predictions is not None
                    with self.last_predictions.open(encoding="utf-8") as previous:
                        for line in previous:
                            record = json.loads(line)
                            if record["set_name"] != "training_qa":
                                record.update(
                                    phase="final",
                                    epoch=epoch,
                                    reused_from=str(self.last_predictions),
                                )
                                stream.write(
                                    json.dumps(
                                        record, ensure_ascii=False, allow_nan=False
                                    )
                                    + "\n"
                                )
                                counts[record["set_name"]] = (
                                    counts.get(record["set_name"], 0) + 1
                                )
                counts.update(
                    self._generate_rows(
                        model,
                        tokenizer,
                        selected,
                        stream,
                        epoch=epoch,
                        global_step=global_step,
                        phase=phase,
                    )
                )
        finally:
            model.config.use_cache = old_cache
            tokenizer.padding_side = old_padding
            model.train(model_was_training)
            gc.collect()
            if next(model.parameters()).device.type == "cuda":
                torch.cuda.empty_cache()
        generated_seconds = time.perf_counter() - started
        scoring = score_predictions(self.spec, raw, directory / "summary.json")
        event: dict[str, Any] = {
            "phase": phase,
            "global_step": global_step,
            "epoch": epoch,
            "set_rows": counts,
            "predictions_path": str(raw),
            "generation_and_write_seconds": generated_seconds,
            "generation": {
                "do_sample": False,
                "use_model_defaults": False,
                "batch_size_limit": self.batch_size,
                "inference_mode": True,
                "cuda_autocast_dtype": "bfloat16",
                "output_logits": False,
                "output_scores": False,
            },
            "duration_seconds": time.perf_counter() - started,
            "scoring": scoring,
        }
        if self.save_best_checkpoint:
            self.consider_best(model, tokenizer, event)
            event["best_checkpoint"] = self.best_checkpoint
            event["duration_seconds"] = time.perf_counter() - started
        (directory / "event.json").write_text(
            json.dumps(event, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        with (self.output / "curve.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        self.events.append(event)
        self.last_step, self.last_predictions = global_step, raw
        return event


def make_periodic_callback(
    evaluator: PeriodicEvaluator, trainer: Any, tokenizer: Any
) -> Any:
    """Trainer 标准回调；DDP 仅 rank0 使用解包模型生成，其余 rank 等待。"""
    import torch.distributed as dist
    from transformers import TrainerCallback

    class PeriodicCallback(TrainerCallback):
        def run(self, state: Any, phase: str) -> None:
            accelerator = trainer.accelerator
            accelerator.wait_for_everyone()
            started = time.perf_counter()
            error = None
            caught = None
            if trainer.is_world_process_zero():
                try:
                    model = accelerator.unwrap_model(trainer.model)
                    evaluator.evaluate(
                        model,
                        tokenizer,
                        global_step=int(state.global_step),
                        epoch=float(state.epoch or 0.0),
                        phase=phase,
                    )
                except Exception as exc:  # noqa: BLE001 — 必须先广播错误，避免其他 rank 挂在 barrier。
                    caught = exc
                    error = f"{type(exc).__name__}: {exc}"
            if dist.is_initialized():
                errors = [error]
                dist.broadcast_object_list(errors, src=0)
                error = errors[0]
            accelerator.wait_for_everyone()
            evaluator.total_seconds += time.perf_counter() - started
            if error is not None:
                raise RuntimeError(f"周期生成／评分失败: {error}") from caught
            evaluator.last_step = int(state.global_step)

        def on_train_begin(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            if evaluator.baseline:
                self.run(state, "baseline")

        def on_step_end(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            if state.global_step >= state.max_steps or control.should_training_stop:
                return
            if (
                evaluator.every_steps
                and state.global_step % evaluator.every_steps == 0
                and evaluator.last_step != state.global_step
            ):
                self.run(state, "periodic")

        def on_epoch_end(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            if state.global_step >= state.max_steps or control.should_training_stop:
                return
            if (
                evaluator.next_epoch is not None
                and float(state.epoch or 0.0) + 1e-8 >= evaluator.next_epoch
            ):
                if evaluator.last_step != state.global_step:
                    self.run(state, "periodic")
                assert evaluator.every_epochs is not None
                while evaluator.next_epoch <= float(state.epoch or 0.0) + 1e-8:
                    evaluator.next_epoch += evaluator.every_epochs

        def on_train_end(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            self.run(state, "final")

    return PeriodicCallback()
