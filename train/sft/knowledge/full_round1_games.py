"""全量知识首轮：铁甲A0/A5各20局，只运行模型战略，复用历史PPO对局。

prepare只读历史与源码，不建局、不创建客户端、不访问任何模型服务。
run须显式提供endpoint/model；复用eval.run_game和OpenAIClient，不重跑Teacher。
"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import ast
import hashlib
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

OUTPUT = release_path('FULL_ROUND1_GAMES_OUTPUTS_SFT_KNOWLEDGE_FULL_R1_20261116_STABILITY_GAMES', 'outputs/sft/knowledge-full-r1-20261116/stability/games')
BASELINE = Path("log/baseline_v7_full_20261116")
PROTOCOLS = Path("eval/protocols/qwen3_4b_v7_full_grid")
ASCENSIONS = (0, 5)
SEEDS = tuple(range(20))
GAME = {
    "max_steps": 10000,
    "max_requests": 1000,
    "sims": 1000,
    "boss_sims": 4000,
    "auto_single_action": True,
    "input_mode": "independent",
    "stable_order": True,
    "stable_map": True,
    "context_budget_tokens": 16384,
    "server_max_model_len": 16384,
    "max_output_tokens": 512,
    "tokenizer_path": "models/Qwen3-4B-Instruct-2507",
    "map_layout": "full",
}
METRIC_FIELDS = (
    "requests",
    "input_tokens",
    "output_tokens",
    "request_latency_seconds",
    "elapsed_seconds",
    "invalid_outputs",
    "repair_attempts",
    "repaired_decisions",
    "fallbacks",
    "transport_errors",
    "usage_missing_calls",
    "usage_reported_calls",
    "server_cached_tokens",
    "server_output_tokens",
    "server_reasoning_tokens",
    "cached_tokens_reported_calls",
    "cached_tokens_missing_calls",
    "output_tokens_reported_calls",
    "output_tokens_missing_calls",
    "reasoning_tokens_reported_calls",
    "reasoning_tokens_missing_calls",
)


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_weight_files(directory: Path, files: list[dict[str, Any]]) -> None:
    """只读核对部署/merge已有清单；不加载权重、不扫描评测来选模型。"""
    if not files or not any(item["file"].endswith(".safetensors") for item in files):
        raise ValueError("精确权重证据缺少safetensors清单")
    seen = set()
    for item in files:
        relative = Path(item["file"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) in seen:
            raise ValueError("权重清单含重复或越界路径")
        seen.add(str(relative))
        path = directory / relative
        if (
            not path.is_file()
            or path.stat().st_size != item["bytes"]
            or sha(path) != item["sha256"]
        ):
            raise ValueError(f"精确权重文件与部署证据不符: {path}")
    actual = {
        str(path.relative_to(directory)) for path in directory.rglob("*.safetensors")
    }
    if actual != {name for name in seen if name.endswith(".safetensors")}:
        raise ValueError("权重目录含清单未登记的safetensors")


def deployment_binding(
    evidence_paths: list[Path], base_urls: list[str], model: str
) -> dict[str, Any]:
    """消费full_round1_serve deployment-evidence.json；纯CPU/文件核验，无HTTP。"""
    if not evidence_paths or not base_urls or not model:
        raise ValueError("执行前必须显式提供endpoint/model及精确deployment evidence")
    expected = {"temperature": 0.7, "top_k": 20, "top_p": 0.8}
    deployments = []
    for path in evidence_paths:
        evidence = load(path)
        if evidence.get("verified_effective_sampling") != expected:
            raise ValueError("部署证据采样值与基线不符；不自动修改服务")
        if evidence.get("served_model") != model or evidence.get("base_url", "").rstrip(
            "/"
        ) not in {url.rstrip("/") for url in base_urls}:
            raise ValueError("部署证据与显式endpoint/model不匹配")
        if evidence.get("generation_config_mode") != "auto":
            raise ValueError("部署证据缺游戏generation_config=auto记录")
        required = (
            "model_dir",
            "source_checkpoint",
            "weight_files",
            "manifest_sha256",
            "launch",
        )
        if any(key not in evidence for key in required):
            raise ValueError("需要包含模型路径、权重SHA和实际launch的精确部署证据")
        launch = evidence["launch"]
        if (
            launch.get("manifest_sha256") != evidence["manifest_sha256"]
            or launch.get("files") != evidence["weight_files"]
        ):
            raise ValueError("实际launch与精确权重manifest不一致")
        model_dir = Path(evidence["model_dir"]).resolve()
        check_weight_files(model_dir, evidence["weight_files"])
        source = Path(evidence["source_checkpoint"]).resolve()
        merge_path = model_dir.with_name(model_dir.name + ".merge.json")
        merge_info = None
        if merge_path.is_file():
            merge = load(merge_path)
            adapter = Path(merge["source_checkpoint"]).resolve()
            if (
                Path(merge["output"]).resolve() != model_dir
                or source not in (model_dir, adapter)
                or merge["merged_files"] != evidence["weight_files"]
            ):
                raise ValueError("CPU merge来源/输出与部署权重不一致")
            check_weight_files(adapter, merge["adapter_files"])
            merge_info = {
                "path": str(merge_path),
                "sha256": sha(merge_path),
                "source_adapter": str(adapter),
                "adapter_files": merge["adapter_files"],
            }
        elif source != model_dir or model_dir.parent.name == "merged":
            raise ValueError("合并部署缺独立CPU merge来源记录")
        deployments.append(
            {
                "evidence_path": str(path.resolve()),
                "evidence_sha256": sha(path),
                "base_url": evidence["base_url"].rstrip("/"),
                "served_model": model,
                "model_dir": str(model_dir),
                "source_checkpoint": str(source),
                "source_adapter": merge_info["source_adapter"] if merge_info else None,
                "weight_files": evidence["weight_files"],
                "manifest_sha256": evidence["manifest_sha256"],
                "merge": merge_info,
                "local_weight_sha_checked": True,
            }
        )
    if len({item["base_url"] for item in deployments}) != len(deployments) or {
        item["base_url"] for item in deployments
    } != {url.rstrip("/") for url in base_urls}:
        raise ValueError("每个显式endpoint必须恰有一份部署证据")
    if any(
        (item["model_dir"], item["weight_files"], item["source_adapter"])
        != (
            deployments[0]["model_dir"],
            deployments[0]["weight_files"],
            deployments[0]["source_adapter"],
        )
        for item in deployments
    ):
        raise ValueError("多endpoint必须绑定同一最终模型与来源")
    return {
        "verified": True,
        "verification": "local_files_only_no_requests",
        "sampling": expected,
        "deployments": deployments,
    }


def terminal_valid(result: dict[str, Any]) -> bool:
    """与run_baseline.valid一致；含传输回退的终局也单列工程失败。"""
    return (
        result.get("status") in {"victory", "death"}
        and result.get("over") is True
        and result.get("transport_errors", 0) == 0
    )


def projection(protocol: dict[str, Any]) -> dict[str, Any]:
    return {
        **{
            key: protocol[key]
            for key in (
                "character",
                "ascension",
                "game_version",
                "neow_start",
                "seeds",
                "decision_mode",
                "teacher_decision_mode",
                "client",
                "game",
                "search",
                "combat_teacher_seed",
            )
        },
        "excluded_events": protocol["metadata"]["event_exclusions"]["ids"],
    }


def verify_protocol(protocol: dict[str, Any], ascension: int) -> None:
    if (
        protocol["character"] != "Ironclad"
        or protocol["ascension"] != ascension
        or ascension not in ASCENSIONS
    ):
        raise ValueError("仅允许铁甲A0/A5")
    if (
        protocol["seeds"] != list(SEEDS)
        or protocol["game_version"] != "v0.111.0"
        or protocol["neow_start"] is not True
    ):
        raise ValueError("必须复用0—19种子、v0.111.0及真实涅奥开局")
    if (
        protocol["decision_mode"] != "agent"
        or protocol["teacher_decision_mode"] != "agent"
    ):
        raise ValueError("双方必须agent")
    if protocol["search"] != "beliefdraw" or protocol["combat_teacher_seed"] != 0:
        raise ValueError("必须诚实MCTS且CombatTeacher seed=0")
    if protocol["game"] != GAME or protocol["client"] != {
        "timeout": 300,
        "max_tokens": 512,
    }:
        raise ValueError("游戏/请求预算或输入布局偏离冻结v7_full_grid协议")
    tree = ast.parse(Path("sim/env.py").read_text())
    exclusions = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "EXCLUDED_EVENT_IDS"
            for target in node.targets
        )
    )
    if list(exclusions) != protocol["metadata"]["event_exclusions"]["ids"]:
        raise ValueError("当前事件排除名单与历史协议不一致")


def audit_log(path: Path, protocol: dict[str, Any]) -> dict[str, Any]:
    """验证实际请求messages与完整公开snapshot均保留；不补造缺失usage。"""
    requests = 0
    start = None
    end = None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            kind = row.get("类型")
            if kind == "开始":
                start = row
            if kind == "结束":
                end = row
            if kind in {"模型输出", "请求失败"}:
                requests += 1
                if not isinstance(row.get("messages"), list) or not row["messages"]:
                    raise ValueError("实际messages未完整记录")
                if not isinstance(row.get("公开局面"), dict) or not row["公开局面"]:
                    raise ValueError("实际公开snapshot未完整记录")
                if (
                    row.get("decision_mode") != "agent"
                    or row.get("input_mode") != "independent"
                    or row.get("map_layout") != "full"
                ):
                    raise ValueError("实际请求模式与协议不同")
                if row["公开局面"].get("进阶") != protocol["ascension"]:
                    raise ValueError("公开局面进阶与实验单元不同")
    if start is None or end is None:
        raise ValueError("缺完整开始/结束记录")
    expected = {
        "decision_mode": "agent",
        "版本": "v0.111.0",
        "角色": "Ironclad",
        "真实先古开局": True,
        "最大步数": 10000,
        "最大请求数": 1000,
        "战斗搜索": "beliefdraw",
        "搜索次数": 1000,
        "首领搜索次数": 4000,
        **{
            key: protocol["game"][key]
            for key in (
                "auto_single_action",
                "input_mode",
                "map_layout",
                "stable_order",
                "stable_map",
                "context_budget_tokens",
                "server_max_model_len",
                "max_output_tokens",
                "tokenizer_path",
            )
        },
    }
    if any(start.get(key) != value for key, value in expected.items()):
        raise ValueError("实际日志开始参数偏离协议")
    if end.get("requests") != requests:
        raise ValueError("日志请求数量与结束汇总不符")
    return {
        "path": str(path),
        "sha256": sha(path),
        "requests_with_messages_and_state": requests,
        "start_matches_protocol": True,
        "end": {
            key: end.get(key)
            for key in ("status", "floor", "won", "over", "steps", "requests")
        },
    }


def describe(runs: list[dict[str, Any]], expected: int = 20) -> dict[str, Any]:
    valid = [run for run in runs if terminal_valid(run)]
    floors = [run["floor"] for run in valid if type(run.get("floor")) is int]
    observed = [run["floor"] for run in runs if type(run.get("floor")) is int]
    result: dict[str, Any] = {
        "planned": expected,
        "observed": len(runs),
        "pending": expected - len(runs),
        "victory": sum(run["status"] == "victory" for run in valid),
        "death": sum(run["status"] == "death" for run in valid),
        "engineering_failure": len(runs) - len(valid),
        "normal_terminal_denominator": len(valid),
        "mean_floor_valid_terminal": sum(floors) / len(floors) if floors else None,
        "mean_floor_denominator": len(floors),
        "mean_floor_all_observed": sum(observed) / len(observed) if observed else None,
        "mean_floor_all_observed_denominator": len(observed),
    }
    result["mean_floor_display_1dp"] = (
        str(
            (Decimal(sum(floors)) / Decimal(len(floors))).quantize(
                Decimal("0.1"), rounding=ROUND_HALF_UP
            )
        )
        if floors
        else None
    )
    for key in METRIC_FIELDS:
        values = [run[key] for run in runs if type(run.get(key)) in (int, float)]
        result[key] = sum(values) if values else None
    n = result["requests"]
    result["mean_request_latency_seconds"] = (
        result["request_latency_seconds"] / n
        if n and result["request_latency_seconds"] is not None
        else None
    )
    result["token_totals_complete"] = bool(n and result["usage_reported_calls"] == n)
    return result


def mcnemar_exact(new_only: int, reference_only: int) -> float:
    n = new_only + reference_only
    if n == 0:
        return 1.0
    return min(
        1.0,
        2
        * sum(math.comb(n, k) for k in range(min(new_only, reference_only) + 1))
        / (2**n),
    )


def paired_stats(pairs: list[dict[str, Any]], reference_role: str) -> dict[str, Any]:
    matched = [
        pair
        for pair in pairs
        if terminal_valid(pair["model"]) and terminal_valid(pair[reference_role])
    ]
    b = sum(
        pair["model"]["won"] and not pair[reference_role]["won"] for pair in matched
    )
    c = sum(
        pair[reference_role]["won"] and not pair["model"]["won"] for pair in matched
    )
    return {
        "denominator": len(matched),
        "new_only_wins": b,
        "reference_only_wins": c,
        "mcnemar_exact_two_sided_p": mcnemar_exact(b, c),
        "threshold": 0.01,
        "interpretation": "只纳入双方均正常终局且无传输错误的同seed；p按本进阶单列，不按层数作McNemar。",
    }


def prepare(
    output: Path = OUTPUT, baseline: Path = BASELINE, protocols: Path = PROTOCOLS
) -> dict[str, Any]:
    """不导入sim/eval运行模块；40个老师终局及源码/日志逐项只读核对。"""
    if os.getenv("STS2_RUNAI_HONEST") not in (None, "belief"):
        raise ValueError("只允许诚实beliefdraw")
    archived_sources = load(baseline / "source_manifest_final.json")["source_sha256"]
    source_checks = {
        name: {"baseline": value, "current": sha(Path(name))}
        for name, value in archived_sources.items()
    }
    if any(item["baseline"] != item["current"] for item in source_checks.values()):
        raise ValueError(
            "历史源码与当前执行源码有变化，先核对差异，不能声称相同harness"
        )
    cells = []
    for ascension in ASCENSIONS:
        cell = f"Ironclad_A{ascension}"
        protocol_path = protocols / f"{cell}.json"
        protocol = load(protocol_path)
        verify_protocol(protocol, ascension)
        old_path = baseline / cell / "summary.json"
        old = load(old_path)
        if not old["complete"] or projection(protocol) != projection(old["protocol"]):
            raise ValueError("历史单元未完成或有效协议不一致")
        teacher_metadata = old["teacher_metadata"]
        if (
            sha(Path(teacher_metadata["model_path"]))
            != teacher_metadata["verified_sha256"]
        ):
            raise ValueError("历史PPO冠军权重SHA不一致")
        selected = {row["seed"]: row for row in old["selected_results"]}
        if set(selected) != set(SEEDS) or len(old["runs"]) != 20:
            raise ValueError("老师配对必须恰有种子0—19")
        pairs = []
        for seed in SEEDS:
            source = selected[seed]
            if not source["valid"] or source.get("invalidated_by"):
                raise ValueError("历史选择结果有失效标记")
            pair_path = baseline / source["summary_path"]
            pair = load(pair_path)
            if (
                pair["seed"] != seed
                or pair["decision_mode"] != "agent"
                or pair["teacher_decision_mode"] != "agent"
            ):
                raise ValueError("历史配对身份/模式不符")
            if not all(terminal_valid(pair[role]) for role in ("model", "teacher")):
                raise ValueError("历史配对含工程失败，不能直接当正常参考")
            log_check = audit_log(pair_path.parent / "model.jsonl", protocol)
            teacher_log = pair_path.parent / "teacher.jsonl"
            last = None
            with teacher_log.open() as stream:
                for line in stream:
                    last = json.loads(line)
            if (
                last is None
                or last.get("类型") != "结束"
                or any(
                    last.get(key) != pair["teacher"].get(key)
                    for key in (
                        "status",
                        "floor",
                        "won",
                        "over",
                        "steps",
                        "decision_mode",
                    )
                )
            ):
                raise ValueError("老师原日志终局与所选summary不同")
            pairs.append(
                {
                    "seed": seed,
                    "teacher": pair["teacher"],
                    "base_model": pair["model"],
                    "teacher_source": {
                        "summary_path": str(pair_path),
                        "summary_sha256": sha(pair_path),
                        "teacher_log_path": str(teacher_log),
                        "teacher_log_sha256": sha(teacher_log),
                    },
                    "baseline_model_log_audit": log_check,
                }
            )
        cells.append(
            {
                "cell": cell,
                "protocol_path": str(protocol_path),
                "protocol_sha256": sha(protocol_path),
                "reference_summary": str(old_path),
                "protocol": protocol,
                "comparison_projection": projection(protocol),
                "teacher_metadata": teacher_metadata,
                "pairs": pairs,
                "baseline_model": describe([pair["base_model"] for pair in pairs]),
                "reused_teacher": describe([pair["teacher"] for pair in pairs]),
            }
        )
    result = {
        "stage": "prepared_not_started",
        "planned_model_games": 40,
        "new_teacher_games": 0,
        "new_api_requests": 0,
        "cells": cells,
        "source_checks": source_checks,
        "logging_contract": "直接复用run_game；每次模型输出/请求失败保留实际messages与完整公开局面，战斗只交CombatTeacher(seed=0)。",
        "endpoint_policy": "仅run显式提供的base-url；不回退协议中旧GPU5或其他地址，prepare不访问网络。",
        "sampling": {
            "client_overrides": {},
            "expected_server_defaults_from_baseline": {
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.8,
            },
            "new_deployment_evidence": "待主提供新endpoint/model及精确deployment evidence，核对权重/merge来源；不修改服务。",
        },
        "selection_policy": "模型由主在新增稳定性扫描后显式指定；不读取旧strict-best报告、不绑定旧run名称、不自动选权重。",
        "deployment_required_before_run": True,
    }
    save(output / "preparation.json", result)
    for cell in cells:
        save(output / "reference_protocols" / f"{cell['cell']}.json", cell["protocol"])
    commands = """# 40局配对准备（本文件不是最终报告）

prepare不建局、不发模型请求；只跑模型战略，战斗仍由现有MCTS执行。老师终局复用40份历史同seed结果。

```bash
uv run --no-sync python -m train.sft.knowledge.full_round1_games prepare

# 最终稳定性选权之后，主提供新endpoint/model及deployment-evidence.json才执行。
# 此命令只读本地证据和权重，不发HTTP，也不启动服务或游戏。
uv run --no-sync python -m train.sft.knowledge.full_round1_games verify-deployment \\
  --base-url "$ROUND1_BASE_URL" --model "$ROUND1_MODEL" \\
  --deployment-evidence "$ROUND1_DEPLOYMENT_EVIDENCE"

# 验证通过且主授权运行40局后才执行；不继承旧GPU5地址。
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false STS2_RUNAI_HONEST=belief \\
uv run --no-sync python -m train.sft.knowledge.full_round1_games run \\
  --base-url "$ROUND1_BASE_URL" --model "$ROUND1_MODEL" --key-file "$ROUND1_KEY_FILE" \\
  --deployment-evidence "$ROUND1_DEPLOYMENT_EVIDENCE" --workers 20 --attempt 1

uv run --no-sync python -m train.sft.knowledge.full_round1_games summarize --attempt 1
```

固定Ironclad A0/A5、各0—19；每单元seed0先顺序验证，正常结束后再并行其余19。每个进程独占一个环境。
每局model.jsonl保留messages、公开局面和原回复；summary.json关联旧teacher/base同seed路径及SHA，不新建老师对局。
工程失败、预算终止、传输错误与胜亡分开；均层给正常终局分母；usage缺失保留缺失，reasoning不重复加总。
中断/失败需查原因；同一attempt不覆盖。确认重试时显式--attempt 2，只补没有正常终局的seed，并保留失败attempt。
默认输出stability/games/，不改原games/或40审阅产物。模型仅由主最终选定，不读取旧strict-best或旧run名单。\n直接消费full_round1_serve的deployment-evidence.json：必须匹配显式endpoint/model，实际launch和weight_files，以及游戏0.7/k20/p0.8；逐文件只读校验SHA。\n未来stability/merged/<run>从相邻<run>.merge.json读取stability/<run>/final来源并校验adapter_files，不按run名称猜测。纯采样配置不再足以放行游戏。\n多个endpoint可重复--base-url与--deployment-evidence，每个地址一份、全部绑定同一最终模型。客户端仍不覆盖服务游戏采样。
"""
    (output / "COMMANDS.md").write_text(commands)
    return result


def result_path(output: Path, cell: str, seed: int, attempt: int) -> Path:
    return (
        output / cell / f"attempt-{attempt:02d}" / f"seed-{seed:02d}" / "summary.json"
    )


def existing_result(
    output: Path, cell: str, seed: int, attempt: int
) -> dict[str, Any] | None:
    last = None
    for number in range(1, attempt + 1):
        path = result_path(output, cell, seed, number)
        if path.exists():
            last = load(path)
            if terminal_valid(last["model"]):
                return last
    return last


def play_model(task: dict[str, Any]) -> dict[str, Any]:
    """唯一启动游戏的入口；没有Teacher/reference/run_pair调用。"""
    from eval.error_trace import error_trace
    from eval.llm_client import OpenAIClient
    from eval.run_baseline import log_metrics
    from eval.run_game import run_game
    from sim.env import SpireEnv

    seed, protocol = task["seed"], task["protocol"]
    directory = Path(task["directory"])
    directory.mkdir(parents=True, exist_ok=False)
    log = directory / "model.jsonl"
    env = None
    client = None
    started = time.monotonic()
    started_at = datetime.now(UTC).isoformat()
    result: dict[str, Any] = {"status": "error", "over": False, "won": False}
    with log.open("x") as stream:
        try:
            key = (
                Path(task["key_file"]).read_text().strip()
                if task["key_file"]
                else os.environ["OPENAI_API_KEY"]
            )
            env = SpireEnv().reset(
                seed,
                protocol["character"],
                protocol["ascension"],
                protocol["game_version"],
                neow_start=protocol["neow_start"],
                mode=protocol["decision_mode"],
                excluded_events=protocol["metadata"]["event_exclusions"]["ids"],
            )
            client = OpenAIClient(
                base_url=task["endpoint"],
                model=task["model"],
                api_key=key,
                **protocol["client"],
            )
            result = run_game(
                env, client, stream, endpoint=task["endpoint"], **protocol["game"]
            )
        except Exception as exc:  # noqa: BLE001 — 整局边界不保存可能含密钥的异常正文。
            result = {
                "status": "error",
                "over": False,
                "won": False,
                "floor": env.floor if env else None,
                "error_type": type(exc).__name__,
                "error_trace": error_trace(exc),
            }
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception as exc:  # noqa: BLE001 — 同上。
                    result.update(status="error", error_type=type(exc).__name__)
    result.update(
        started_at=started_at,
        ended_at=datetime.now(UTC).isoformat(),
        decision_mode="agent",
        endpoint=task["endpoint"],
    )
    result.setdefault("elapsed_seconds", time.monotonic() - started)
    result.update(log_metrics(log))
    try:
        contract = audit_log(log, protocol)
    except (ValueError, json.JSONDecodeError) as exc:
        contract = {"ok": False, "error_type": type(exc).__name__}
        result.update(original_status=result["status"], status="log_contract_error")
    pair = {
        "seed": seed,
        "cell": task["cell"],
        "attempt": task["attempt"],
        "server_model": task["model"],
        "model": result,
        "teacher": task["reference"]["teacher"],
        "base_model": task["reference"]["base_model"],
        "teacher_source": task["reference"]["teacher_source"],
        "new_teacher_games": 0,
        "model_log": str(log),
        "log_contract": contract,
        "protocol_projection": projection(protocol),
    }
    save(directory / "summary.json", pair)
    return pair


def summarize_saved(output: Path, plan: dict[str, Any], attempt: int) -> dict[str, Any]:
    cells = []
    all_attempts = []
    for cell in plan["cells"]:
        selected = []
        for seed in SEEDS:
            pair = existing_result(output, cell["cell"], seed, attempt)
            if pair:
                selected.append(pair)
            for number in range(1, attempt + 1):
                path = result_path(output, cell["cell"], seed, number)
                if path.exists():
                    all_attempts.append(load(path))
        cells.append(
            {
                "cell": cell["cell"],
                "model": describe([pair["model"] for pair in selected]),
                "baseline_model": cell["baseline_model"],
                "reused_teacher": cell["reused_teacher"],
                "paired_with_base": paired_stats(selected, "base_model"),
                "paired_with_teacher": paired_stats(selected, "teacher"),
                "pending_seeds": [
                    seed
                    for seed in SEEDS
                    if seed not in {pair["seed"] for pair in selected}
                ],
                "selected_pairs": selected,
            }
        )
    report = {
        "planned_games": 40,
        "new_teacher_games": 0,
        "cells": cells,
        "complete": all(
            cell["model"]["normal_terminal_denominator"] == 20 for cell in cells
        ),
        "all_seeds_attempted": all(cell["model"]["observed"] == 20 for cell in cells),
        "all_model_attempts": len(all_attempts),
        "engineering_failed_attempts": sum(
            not terminal_valid(pair["model"]) for pair in all_attempts
        ),
        "all_attempt_metrics": {
            key: value
            for key, value in describe(
                [pair["model"] for pair in all_attempts], expected=len(all_attempts)
            ).items()
            if key
            in (*METRIC_FIELDS, "mean_request_latency_seconds", "token_totals_complete")
        },
        "interpretation": "胜率以无传输错误正常终局为分母，失败/预算终止单列；missing是未执行。老师elapsed为历史记录，不算本轮计算成本。token仅累加已报告值，reasoning是输出子项。",
    }
    save(output / "summary.json", report)
    return report


def execute(
    output: Path,
    base_urls: list[str],
    model: str,
    key_file: Path | None,
    workers: int = 20,
    attempt: int = 1,
    deployment_evidence: Path | list[Path] | None = None,
) -> dict[str, Any]:
    if not base_urls or not model or not 1 <= workers <= 20 or not 1 <= attempt <= 99:
        raise ValueError("run需要显式endpoint/model，workers1—20、attempt1—99")
    for url in base_urls:
        parsed = urlparse(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            raise ValueError("endpoint必须是无内嵌凭据的http(s)地址")
    if not (key_file and key_file.is_file()) and not os.getenv("OPENAI_API_KEY"):
        raise ValueError("需要key-file或OPENAI_API_KEY；prepare不需要密钥")
    evidence_paths = (
        [deployment_evidence]
        if isinstance(deployment_evidence, Path)
        else (deployment_evidence or [])
    )
    binding = deployment_binding(evidence_paths, base_urls, model)
    for name in ("CUDA_VISIBLE_DEVICES",):
        os.environ[name] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("STS2_RUNAI_HONEST", "belief")
    plan = prepare(output)
    identity = {
        "model": model,
        "base_urls": base_urls,
        "deployment_binding": binding,
        "workers": workers,
    }
    identity_path = output / "execution_identity.json"
    if identity_path.exists() and load(identity_path) != identity:
        raise ValueError("输出目录已绑定不同模型/endpoint/部署配置，不能混入同一40局")
    save(identity_path, identity)
    started = time.monotonic()
    for cell in plan["cells"]:

        def task_for(seed: int, cell: dict[str, Any] = cell) -> dict[str, Any]:
            old = existing_result(output, cell["cell"], seed, attempt)
            if old and old["server_model"] != model:
                raise ValueError("已有seed来自不同模型")
            return {
                "seed": seed,
                "cell": cell["cell"],
                "attempt": attempt,
                "directory": str(
                    result_path(output, cell["cell"], seed, attempt).parent
                ),
                "protocol": cell["protocol"],
                "reference": cell["pairs"][seed],
                "model": model,
                "endpoint": base_urls[seed % len(base_urls)],
                "key_file": str(key_file) if key_file else None,
            }

        first = existing_result(output, cell["cell"], 0, attempt)
        if first is None or (
            not terminal_valid(first["model"])
            and not result_path(output, cell["cell"], 0, attempt).exists()
        ):
            first = play_model(task_for(0))
        if not terminal_valid(first["model"]):
            break
        tasks = []
        for seed in SEEDS[1:]:
            old = existing_result(output, cell["cell"], seed, attempt)
            if old and terminal_valid(old["model"]):
                continue
            if result_path(output, cell["cell"], seed, attempt).exists():
                continue
            tasks.append(task_for(seed))
        if workers == 1:
            for task in tasks:
                pair = play_model(task)
                print(
                    json.dumps(
                        {
                            "cell": pair["cell"],
                            "seed": pair["seed"],
                            "status": pair["model"]["status"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        elif tasks:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                futures = {pool.submit(play_model, task): task for task in tasks}
                for future in as_completed(futures):
                    pair = future.result()
                    print(
                        json.dumps(
                            {
                                "cell": pair["cell"],
                                "seed": pair["seed"],
                                "status": pair["model"]["status"],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
    report = summarize_saved(output, plan, attempt)
    report["current_session_wall_seconds"] = time.monotonic() - started
    save(output / "summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        choices=("prepare", "verify-deployment", "run", "summarize"),
        default="prepare",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--base-url", action="append")
    parser.add_argument("--model")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument(
        "--deployment-evidence",
        type=Path,
        action="append",
        help="主提供的deployment-evidence.json；可按endpoint重复，含精确权重SHA，run必需",
    )
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.command == "verify-deployment":
        binding = deployment_binding(
            args.deployment_evidence or [], args.base_url or [], args.model or ""
        )
        save(args.output / "deployment-verification.json", binding)
        print(json.dumps(binding, ensure_ascii=False, indent=2))
        return
    if args.command == "run":
        result = execute(
            args.output,
            args.base_url or [],
            args.model or "",
            args.key_file,
            args.workers,
            args.attempt,
            args.deployment_evidence,
        )
        print(
            json.dumps(
                {
                    "complete": result["complete"],
                    "cells": [
                        {
                            "cell": cell["cell"],
                            "model": cell["model"],
                            "paired_with_base": cell["paired_with_base"],
                            "paired_with_teacher": cell["paired_with_teacher"],
                        }
                        for cell in result["cells"]
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        raise SystemExit(
            int(
                not result["complete"]
                or any(cell["model"]["engineering_failure"] for cell in result["cells"])
            )
        )
    plan = prepare(args.output)
    if args.command == "summarize":
        print(
            json.dumps(
                summarize_saved(args.output, plan, args.attempt),
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(
            json.dumps(
                {
                    "stage": plan["stage"],
                    "planned_model_games": 40,
                    "new_teacher_games": 0,
                    "source_files_match": len(plan["source_checks"]),
                    "cells": [
                        {
                            "cell": cell["cell"],
                            "baseline_model": cell["baseline_model"],
                            "reused_teacher": cell["reused_teacher"],
                        }
                        for cell in plan["cells"]
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
