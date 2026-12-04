"""CPU 审计角色冠军配置与 PPO 选牌；新增目录落盘，拒绝覆盖旧日志。

运行：uv run python -m eval.audit_decision_modes --output log/decision_modes_schema_cpu --modes agent
最多 8 个单局 worker；战斗预算和循环与 eval.run_baseline.reference 一致。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import statistics
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# 在载入 Rust 扩展前固定 CPU 线程数，worker 不调用 GPU 或真实模型服务。
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from sim.env import (
    CHARACTERS,
    EXCLUDED_EVENT_IDS,
    CombatTeacher,
    SpireEnv,
    Teacher,
    teacher_champion_config,
)

TARGET_ACTIONS = {
    "remove_deck_card", "upgrade_deck_card", "transform_deck_card", "smith_card",
    "enchant_deck_card", "grant_deck_card", "shop_remove_card", "pick_card_reward",
    "confirm_deck_selection",
}


def save(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def score(teacher: Teacher, env: SpireEnv) -> dict[str, Any]:
    """先读取真实 PPO 分布，再由未经替换的 Teacher.step 执行；prepare 幂等。"""
    evaluated = teacher.agent.evaluate_with_actions(env.rm)
    if evaluated is None:
        return {"source": "ppo_auto_take", "expected_action": None}
    actions, probs, value, argmax = evaluated
    return {
        "source": "ppo", "expected_action": actions[argmax], "candidates": actions,
        "probabilities": probs, "value": value, "argmax": argmax,
    }


def verify_pick(scored: dict[str, Any], record: dict[str, Any], legal: list[dict[str, Any]]) -> None:
    if scored["expected_action"] is not None:
        if record["action"] != scored["expected_action"]:
            raise RuntimeError(f"PPO evaluate/step 动作不一致: {scored}, {record}")
    else:
        # evaluate=None 在本审计的非战斗阶段只允许单选或满药水商店屏蔽后单选。
        masked = legal
        rm_action = record["action"]
        if len(masked) != 1:
            masked = [a for a in legal if a["action"] != "shop_buy_potion"]
        if len(masked) != 1 or rm_action != masked[0]:
            raise RuntimeError(f"未经推断的多选动作，来源无法确证: {legal}, {record}")


def choice_probes() -> list[dict[str, Any]]:
    """明确标注的 debug 夹具，仅验证实际推断、执行及牌组变化，不计入40局。"""
    rows = []
    for kind in ("remove", "upgrade", "transform", "smith", "enchant", "potion"):
        env = SpireEnv().reset(0, mode="agent", interactive_potion_swap=kind == "potion", neow_start=False)
        rm = env.rm
        assert rm is not None
        rm.force_add_card("INFLAME")
        if kind == "remove":
            rm.debug_queue_deck_removals(1)
        elif kind == "upgrade":
            rm.debug_queue_deck_upgrades(1)
        elif kind == "transform":
            rm.debug_queue_deck_transforms(1)
        elif kind == "enchant":
            rm.debug_queue_deck_enchant("SHARP", amount=2)
        elif kind == "potion":
            rm.debug_set_potion_state(potions=["FIRE_POTION", "BLOCK_POTION", "DEXTERITY_POTION"])
            rm.debug_queue_potion_swap("FIRE_POTION")
        else:
            options = rm.debug_enter_rest_site()
            env.step({"action": "rest_option", "idx": options.index("SMITH")})
        before = {"deck": rm.master_deck_detailed(), "enchantments": rm.master_deck_enchantments()}
        teacher = Teacher(seed=0, sims=1000, boss_sims=4000)
        scored = score(teacher, env)
        legal = env.legal_actions()
        record = teacher.step(env)
        if record is None:
            raise RuntimeError(f"{kind} 没有实际动作")
        verify_pick(scored, record, legal)
        rows.append({
            "kind": kind, "fixture_only": True, "mode_before": "agent", "mode_after": rm.mode,
            "scored": scored, "record": record, "before": before,
            "after": {"deck": rm.master_deck_detailed(), "enchantments": rm.master_deck_enchantments()},
            "pending_after": {k: getattr(rm, k) for k in (
                "pending_deck_removals", "pending_deck_upgrades", "pending_deck_transforms", "pending_deck_enchants",
            )},
        })
    return rows


def shop_and_smith_probes() -> list[dict[str, Any]]:
    """商店删牌、篝火锻造在两种模式下都逐牌开放；验证公开观察与实际目标执行。"""
    from sim.observation import ObservationBuilder

    rows = []
    for mode in ("parity", "agent"):
        for kind in ("shop", "smith"):
            env = SpireEnv().reset(0, mode=mode, neow_start=False)
            rm = env.rm
            assert rm is not None
            rm.force_add_card("INFLAME")
            if kind == "shop":
                rm.set_player(gold=999)
                rm.debug_open_shop({"cards": [], "relics": [], "potions": [], "removal_cost": 75, "removal_used": False})
                visible = ObservationBuilder(lang="eng").observe(env)["decision"]
            else:
                options = rm.debug_enter_rest_site()
                env.step({"action": "rest_option", "idx": options.index("SMITH")})
                visible = None
            before = rm.master_deck_detailed()
            legal = env.legal_actions()
            # 用分身明确指定最后一张，证明目标按编号执行（独立于 PPO 偏好）。
            twin = env.clone()
            twin_rm = twin.rm
            assert twin_rm is not None
            manual = {"action": "shop_remove_card", "deck_idx": 10} if kind == "shop" else {"action": "smith_card", "idx": 10}
            manual_result = twin.step(manual)
            manual_after = twin_rm.master_deck_detailed()
            expected = before[:10] if kind == "shop" else before[:10] + [(before[10][0], True)]
            if manual_after != expected:
                raise RuntimeError(f"{mode}/{kind} 未执行指定目标: {manual_after}")
            teacher = Teacher(seed=0)
            scored = score(teacher, env)
            record = teacher.step(env)
            if record is None:
                raise RuntimeError(f"{mode}/{kind} PPO 没有实际执行")
            verify_pick(scored, record, legal)
            rows.append({
                "mode": mode, "kind": kind, "fixture_only": True, "legal_actions": legal,
                "visible_decision": visible, "before": before, "scored": scored, "record": record,
                "after": rm.master_deck_detailed(), "mode_after": rm.mode,
                "manual_action_on_clone": manual, "manual_result": manual_result, "manual_after": manual_after,
            })
    return rows


def encoder_schema_probes() -> list[dict[str, Any]]:
    """比较上游默认／空 schema、显式冠军 schema 与当前 Teacher 的真实评分。"""
    import sts2_rs

    engine: Any = sts2_rs
    champion = teacher_champion_config("Ironclad")
    trained_features = champion["features"]
    rows = []
    for kind in ("enchanted_deck", "upgraded_reward"):
        env = SpireEnv().reset(0, mode="agent", neow_start=False)
        rm = env.rm
        assert rm is not None
        rm.force_add_card("INFLAME")
        if kind == "enchanted_deck":
            rm.debug_queue_deck_enchant("SHARP", amount=2)
            env.step({"action": "enchant_deck_card", "idx": 10})
            rm.debug_queue_deck_upgrades(1)
        else:
            rm.debug_open_card_offer([{"id": "Inflame", "upgraded": True}, "Bash", "Inflame"])
        variants = {}
        for features in (None, "", trained_features):
            kwargs = {} if features is None else {"features": features}
            agent = engine.PpoRunAgent(seed=0, **kwargs)
            scored = agent.evaluate_with_actions(rm)
            if scored is None:
                raise RuntimeError("schema夹具应存在多个可评分目标")
            actions, probs, value, argmax = scored
            variants["default" if features is None else features] = {
                "actions": actions, "probabilities": probs, "value": value, "argmax": argmax,
            }
        default = variants["default"]
        empty = variants[""]
        trained = variants[trained_features]
        current = Teacher(seed=0).agent.evaluate_with_actions(rm)
        if current is None:
            raise RuntimeError("Teacher 应返回多选评分")
        actions, probs, value, argmax = current
        variants["teacher"] = {"actions": actions, "probabilities": probs, "value": value, "argmax": argmax}
        rows.append({
            "kind": kind, "fixture_only": True, "champion": champion, "variants": variants,
            "teacher_matches_trained": variants["teacher"] == trained,
            "default_equals_empty_features": default == empty,
            "max_probability_delta_default_vs_trained": max(abs(a - b) for a, b in zip(default["probabilities"], trained["probabilities"], strict=True)),
        })
    return rows


def role_champion_probes() -> list[dict[str, Any]]:
    """真实角色开局上核对 Teacher 权重；同时核实上游无参数入口固定使用铁甲权重。"""
    import sts2_rs

    engine: Any = sts2_rs
    ironclad = teacher_champion_config("Ironclad")
    upstream = engine.PpoRunAgent(seed=0)
    explicit_ironclad = engine.PpoRunAgent(seed=0, model_path=ironclad["model_path"], features="")
    teacher = Teacher(seed=0)
    rows = []
    for character in CHARACTERS:
        env = SpireEnv().reset(0, character, mode="agent")
        declared = teacher_champion_config(character)
        reference = engine.PpoRunAgent(seed=0, model_path=declared["model_path"], features=declared["features"])
        actual = teacher.agent.evaluate_with_actions(env.rm)
        expected = reference.evaluate_with_actions(env.rm)
        raw = upstream.evaluate_with_actions(env.rm)
        iron = explicit_ironclad.evaluate_with_actions(env.rm)
        if actual is None or raw is None or actual != expected:
            raise RuntimeError(f"{character} Teacher 与显式冠军评分不一致")
        rows.append({
            "character": character, "fixture_only": True, "champion": declared,
            "teacher_matches_explicit_champion": actual == expected,
            "upstream_default_matches_explicit_ironclad_empty_schema": raw == iron,
            "candidates": actual[0], "teacher_probabilities": actual[1], "upstream_default_probabilities": raw[1],
            "max_probability_delta_teacher_vs_upstream_default": max(abs(a - b) for a, b in zip(actual[1], raw[1], strict=True)),
        })
    return rows


def run_one(task: tuple[str, int, str]) -> dict[str, Any]:
    mode, seed, output = task
    started = time.monotonic()
    env = SpireEnv().reset(seed, "Ironclad", 0, mode=mode, interactive_potion_swap=False)
    assert env.rm is not None
    teacher = Teacher(seed=0, sims=1000, boss_sims=4000)
    combat = CombatTeacher(seed=0, sims=1000, boss_sims=4000)
    actions: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    target_sources: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    results: Counter[str] = Counter()
    combat_search: Counter[str] = Counter()
    steps, status, error = 0, "max_steps", None
    path = Path(output) / f"{mode}-seed-{seed:02d}.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        try:
            while steps < 10000 and not env.is_over:
                actual_mode = env.rm.mode
                modes[actual_mode] += 1
                if actual_mode != mode:
                    raise RuntimeError(f"mode 改变: {mode} -> {actual_mode}")
                phase, floor = env.phase, env.floor
                is_combat = env.in_combat
                scored = None if is_combat else score(teacher, env)
                legal = [] if is_combat else env.legal_actions()
                record = (combat if is_combat else teacher).step(env)
                if record is None:
                    raise RuntimeError("老师没有执行合法动作")
                steps += 1
                if env.rm.mode != actual_mode:
                    raise RuntimeError(f"step 改变 mode: {actual_mode} -> {env.rm.mode}")
                kind = record["action"]["action"]
                actions[kind] += 1
                results[str(record.get("result"))] += 1
                if is_combat:
                    # PyO3 CombatTeacher 不暴露 fallback 原因；仅记录是否有搜索统计。
                    combat_search["with_search" if record.get("combat_search") else "without_search"] += 1
                else:
                    assert scored is not None
                    verify_pick(scored, record, legal)
                    sources[scored["source"]] += 1
                    if kind in TARGET_ACTIONS:
                        target_sources[f"{kind}:{scored['source']}"] += 1
                    row = {
                        "step": steps, "phase": phase, "floor_before": floor, "floor_after": env.floor,
                        "mode_before": actual_mode, "mode_after": env.rm.mode,
                        "action": record["action"], "result": record.get("result"), "scored": scored,
                    }
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if env.is_over:
                status = "victory" if env.won else "death"
        except BaseException as exc:  # noqa: BLE001 — 包括 PyO3 PanicException；记录故障，禁止降级策略。
            status, error = "error", {"type": type(exc).__name__, "message": str(exc)}
    result = {
        "mode": mode, "seed": seed, "teacher_champion": teacher_champion_config(env.character),
        "status": status, "normal_terminal": env.is_over and status in {"victory", "death"},
        "won": env.won, "floor": env.floor, "steps": steps, "summary": env.summary(),
        "readback_mode_final": env.rm.mode, "mode_checks_before_step": dict(modes),
        "action_counts": dict(actions), "target_action_counts": {a: actions[a] for a in sorted(TARGET_ACTIONS)},
        "strategic_source_counts": dict(sources), "target_source_counts": dict(target_sources),
        "strategic_fallback_count": 0 if status != "error" else None,
        "combat_search_counts": dict(combat_search), "combat_fallback_count": None,
        "result_counts": dict(results), "elapsed_seconds": time.monotonic() - started, "error": error,
    }
    save(Path(output) / f"{mode}-seed-{seed:02d}.json", result)
    print(f"{mode} seed={seed}: {status}, floor={env.floor}, steps={steps}", flush=True)
    return result


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for mode in ("parity", "agent"):
        selected = [r for r in rows if r["mode"] == mode]
        if not selected:
            continue
        counts: Counter[str] = Counter()
        sources: Counter[str] = Counter()
        for row in selected:
            counts.update(row["target_action_counts"])
            sources.update(row["strategic_source_counts"])
        output[mode] = {
            "wins": sum(r["status"] == "victory" for r in selected), "attempted": len(selected),
            "normal_terminal": sum(r["normal_terminal"] for r in selected),
            "mean_floor": statistics.mean(r["floor"] for r in selected),
            "median_floor": statistics.median(r["floor"] for r in selected),
            "target_action_counts": dict(counts), "strategic_source_counts": dict(sources),
            "mode_unchanged_runs": sum(r["readback_mode_final"] == mode and set(r["mode_checks_before_step"]) == {mode} for r in selected),
        }
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--modes", nargs="+", choices=("parity", "agent"), default=["agent"])
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 8:
        parser.error("workers 必须为1—8；每个worker单线程")
    if os.getenv("STS2_RUNAI_HONEST") not in (None, "belief"):
        parser.error("STS2_RUNAI_HONEST 仅允许未设置或belief")
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    manifest = root / "third_party/spire-mentor/sts2-pycli/data/ppo/champions.toml"
    # 固定源代码提交及外部开关；不更改 champions 或推断配置。
    revision = subprocess.check_output(["git", "-C", str(root / "third_party/spire-mentor"), "rev-parse", "HEAD"], text=True).strip()
    champions = {}
    for character in CHARACTERS:
        declared = teacher_champion_config(character)
        actual_sha256 = hashlib.sha256(Path(declared["model_path"]).read_bytes()).hexdigest()
        if actual_sha256 != declared["sha256"]:
            raise RuntimeError(f"{character} 冠军权重 SHA256 与清单不符")
        champions[character] = {**declared, "actual_sha256": actual_sha256}
    modes = list(dict.fromkeys(args.modes))
    config = {
        "character": "Ironclad", "ascension": 0, "seeds": list(range(20)), "modes": modes,
        "teacher_champions": champions,
        "teacher_schema_source": "champions.toml 的显式 model_path 与 features；按 RunManager.character 分派",

        "game_version": "v0.111.0", "neow_start": True, "interactive_potion_swap": False,
        "excluded_events": list(EXCLUDED_EVENT_IDS), "teacher_seed": 0, "combat_teacher_seed": 0,
        "sims": 1000, "boss_sims": 4000, "max_steps": 10000, "workers": args.workers,
        "upstream_revision": revision, "champions_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "environment": {k: v for k, v in os.environ.items() if k.startswith("STS2_")},
        "source_attribution": "非战斗逐步 evaluate_with_actions/实际step相符；单选自动执行。战斗fallback计数未暴露，记null。",
    }
    save(args.output / "config.json", config)
    save(args.output / "choice_probes.json", choice_probes())
    save(args.output / "shop_and_smith_probes.json", shop_and_smith_probes())
    save(args.output / "encoder_schema_probes.json", encoder_schema_probes())
    save(args.output / "role_champion_probes.json", role_champion_probes())
    tasks = [(mode, seed, str(args.output)) for seed in range(20) for mode in modes]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(run_one, tasks))
    summary = {"config": config, "aggregate": aggregate(rows), "runs": rows}
    save(args.output / "summary.json", summary)
    print(json.dumps(summary["aggregate"], ensure_ascii=False, indent=2), flush=True)
    return int(any(not row["normal_terminal"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
