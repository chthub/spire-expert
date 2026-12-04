"""两个独占原生宿主：原过程与奖励净调用的完整存档逐字段核对。"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from sim.native_strategic import NativeStrategicAdapter
from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_tools import CHOICE, REVEAL, dispatch
from strategic_json_host import JsonHost, W
from strategic_net_plan import net_reward_arguments
from strategic_source_match import matching_selection
from strategic_state_diff import field_differences as _raw_field_differences

_TIMING_AUDITS = []


def field_differences(expected, actual):
    raw = _raw_field_differences(expected, actual)
    timing = [row for row in raw if row["path"] == "/win_time"]
    differences = [row for row in raw if row["path"] != "/win_time"]
    if timing:
        _TIMING_AUDITS.append(
            {
                "comparison": len(_TIMING_AUDITS),
                "only_timing_different": not differences,
                "differences": timing,
            }
        )
    return differences


def saved_state(host):
    value = host.json("strategic_checkpoint")
    # 两次独立运行的计时元数据，不参与任何局内结算。
    return {
        key: item
        for key, item in value.items()
        if key not in {"start_time", "run_time", "save_time"}
    }


def run_job(job, base, output, scene_types=("REWARDS",), emit_tools=False):
    _TIMING_AUDITS.clear()
    base, output = Path(base), Path(output)
    key = job["key"]
    print(json.dumps({"key": key, "stage": "load_source"}), flush=True)
    folder = output / key
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(job["replay"], "rt") as stream:
        header = json.loads(next(stream))
        replay = [json.loads(line) for line in stream]
    with gzip.open(base / "raw" / key / "decisions.jsonl.gz", "rt") as stream:
        records = [json.loads(line) for line in stream]
    by_step = {row["step"]: row for row in records}
    from strategic_pages import public_battles

    _, battle_summaries = public_battles(
        base / "raw" / key,
        records,
        json.loads((base / "raw" / key / "result.json").read_text()),
    )
    cross_version = job["character"] in {"IRONCLAD", "NECROBINDER"}
    engine = (
        W / "out/strategic-host-xver7/engine"
        if cross_version
        else W / "upstream/game-v0.111.0/engine"
    )
    dll = job.get("host_dll") or (
        W
        / "out/strategic-host-xver7/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
        if cross_version
        else None
    )
    adapter = NativeStrategicAdapter(
        W / "out/game/res/localization/zhs",
        vocabulary=tuple((engine / "catalog/vocab.txt").read_text().splitlines()),
    )
    request = {
        "op": "reset",
        "mode": "run",
        "character": job["character"],
        "seed": job["seed"],
        "ascension": job["ascension"],
        "obs_format": {
            "DEFECT": 19,
            "REGENT": 20,
            "SILENT": 23,
            "IRONCLAD": 28,
            "NECROBINDER": 28,
        }[job["character"]],
        "labels": True,
        "snapshots": True,
        "route_summary": True,
        "loop_cut": job.get("loop_cut", False),
        "stall_turns": job.get("stall_turns", 0),
    }
    baseline = candidate = None
    generation = 0
    audits = []
    index = 0
    candidate_steps = 0
    plan_state = {"plan": [], "walked": [], "plan_act": None}
    recorder = None
    print(
        json.dumps({"key": key, "stage": "source_loaded", "emit_tools": emit_tools}),
        flush=True,
    )

    def game_for_current():
        assert candidate is not None
        owner = candidate
        factory = lambda step: owner.public_row(
            key, job["character"], job["ascension"], job["seed"], step
        )
        game = NativeStrategicGame(candidate, adapter, factory)
        game.battle_summaries = battle_summaries
        game.native_step = candidate_steps
        game.plan = list(plan_state["plan"])
        game.walked = list(plan_state["walked"])
        game.plan_act = plan_state["plan_act"]
        return game

    def remember(game):
        plan_state.update(
            plan=list(game.plan), walked=list(game.walked), plan_act=game.plan_act
        )

    def call(game, name, args, start, end):
        return (
            recorder.call(game, name, args, range(start, end))
            if recorder
            else dispatch(game, name, args)
        )

    def fresh(label, prefix):
        host = JsonHost(key + "-" + label, dll=dll)
        host.obs(request)
        for record in replay[:prefix]:
            host.obs({"op": "step", "action": record["a"]})
        return host

    try:
        if emit_tools:
            from strategic_tool_trace import ToolTrace

            recorder = ToolTrace(job)
            print(json.dumps({"key": key, "stage": "tokenizer_ready"}), flush=True)
        baseline = fresh("pair-original", 0)
        candidate = fresh("pair-net-0", 0)
        enabled = False
        print(json.dumps({"key": key, "stage": "hosts_ready"}), flush=True)
        last_progress = -1
        while index < len(replay):
            try:
                if index // 100 != last_progress:
                    last_progress = index // 100
                    print(
                        json.dumps(
                            {"key": key, "source_step": index, "scenes": len(audits)}
                        ),
                        flush=True,
                    )
                source = by_step.get(index)
                if not enabled and (
                    "REWARDS" in scene_types
                    or emit_tools
                    or source
                    and source["decision"] == "SHOP"
                ):
                    candidate.json("strategic_tools_enable")
                    enabled = True
                if "SHOP" in scene_types and source and source["decision"] == "SHOP":
                    from strategic_shop_plan import cart_operations, execute_cart

                    start = index
                    end = next(
                        (
                            row["step"]
                            for row in records
                            if row["step"] > start
                            and (
                                row["decision"] == "MAP"
                                or row["state"]["run"]["coord"]
                                != source["state"]["run"]["coord"]
                            )
                        ),
                        len(replay),
                    )
                    span = [row for row in records if start <= row["step"] < end]
                    audit = {
                        "type": "SHOP",
                        "key": key,
                        "start": start,
                        "end": end,
                        "source_native_steps": list(range(start, end)),
                        "calls": [],
                        "status": "error",
                    }
                    for position, record in enumerate(replay[index:end], start=index):
                        original = by_step.get(position)
                        if original and original["decision"] == "SHOP":
                            captured = baseline.public_row(
                                key,
                                job["character"],
                                job["ascension"],
                                job["seed"],
                                position,
                                tool_mode=False,
                            )
                            if captured["public_details"].get("event_shop") is not None:
                                if captured["state"]["run"] != original["state"]["run"]:
                                    raise ValueError("独立原生事件商店与来源入场不同")
                                with (folder / "source-shop-frames.jsonl").open(
                                    "a"
                                ) as stream:
                                    stream.write(
                                        json.dumps(captured, ensure_ascii=False) + "\n"
                                    )
                        baseline.obs({"op": "step", "action": record["a"]})
                    index = end
                    expected_save = saved_state(baseline)
                    game = game_for_current()
                    try:
                        audit["calls"] = execute_cart(
                            game,
                            cart_operations(span, adapter),
                            lambda game, name, args, start=start, end=end: call(
                                game, name, args, start, end
                            ),
                        )
                        differences = field_differences(
                            expected_save, saved_state(candidate)
                        )
                        audit.update(
                            status="equal" if not differences else "different",
                            differences=differences,
                        )
                        candidate_steps = game.native_step
                    except Exception as error:  # noqa: BLE001 — 保留未知宿主异常并将该界面判为不可用。
                        audit.update(
                            status="error", reason=f"{type(error).__name__}: {error}"
                        )
                    if recorder:
                        recorder.validation(game, audit)
                    audits.append(audit)
                    (folder / "audit.json").write_text(
                        json.dumps(audits, ensure_ascii=False, indent=2) + "\n"
                    )
                    if audit["status"] != "equal":
                        candidate.close()
                        generation += 1
                        candidate = fresh("pair-net-" + str(generation), index)
                        candidate_steps = index
                    else:
                        candidate.json("strategic_tools_disable")
                    enabled = False
                    continue
                if emit_tools and source:
                    assert recorder is not None
                    from sim.strategic_auto import single_action_is_automatic
                    from strategic_generic_plan import generic_call

                    game = game_for_current()
                    name, args, source_count, planned, usable = generic_call(
                        game, source, records, adapter
                    )
                    current = game.surface()
                    before_steps = game.native_step
                    primaries = [
                        action
                        for action in current.actions
                        if action["action"] != "discard_potion"
                    ]
                    if planned:
                        recorder.automatic(game, game.follow_plan, [index])
                        source_count = 1
                    elif (
                        single_action_is_automatic(primaries, current.target_roots)
                        and not current.rewards
                    ):
                        recorder.automatic(
                            game,
                            lambda game=game, action=primaries[0]: game.submit(action),
                            [index],
                        )
                        source_count = 1
                    else:
                        response = call(game, name, args, index, index + source_count)
                        if not response.applied:
                            raise RuntimeError("局外工具未执行:" + response.reason)
                    if game.native_step - before_steps != source_count:
                        raise RuntimeError(
                            f"工具实际提交{game.native_step - before_steps}步，来源需{source_count}步"
                        )
                    for record in replay[index : index + source_count]:
                        baseline.obs({"op": "step", "action": record["a"]})
                    index += source_count
                    candidate_steps = game.native_step
                    remember(game)
                    if (
                        candidate.json("state")["decision"] == "Treasure"
                        and baseline.json("state")["decision"] != "Treasure"
                    ):
                        menu = game.surface()
                        picks = [
                            number + 1
                            for number, action in enumerate(menu.actions)
                            if action["action"] == "pick_relic_reward"
                        ]
                        if len(picks) != 1:
                            raise ValueError("原过程自动开箱缺少唯一遗物对应")
                        call(game, "选择", {"选项": picks}, index, index)
                        candidate_steps = game.native_step
                        remember(game)
                    # 新奖励的原生老师已自动领遗物；工具模式在完整奖励集合结算后统一核对。
                    pending = candidate.json("strategic_public").get("reward_items")
                    if not pending:
                        differences = field_differences(
                            saved_state(baseline), saved_state(candidate)
                        )
                        audit = {
                            "type": source["decision"],
                            "key": key,
                            "start": source["step"],
                            "end": index,
                            "status": "different" if differences else "equal",
                            "differences": differences,
                        }
                        recorder.validation(game, audit)
                        audits.append(audit)
                        (folder / "audit.json").write_text(
                            json.dumps(audits, ensure_ascii=False, indent=2) + "\n"
                        )
                        if differences:
                            candidate.close()
                            generation += 1
                            candidate = fresh("pair-net-" + str(generation), index)
                            candidate_steps = index
                            enabled = False
                    elif recorder.current is not None:
                        recorder.current["validation"].append(
                            {
                                "type": source["decision"],
                                "status": "deferred_to_rewards",
                                "start": source["step"],
                                "end": index,
                            }
                        )
                    if not usable and recorder.current is not None:
                        recorder.current["validation"].append(
                            {
                                "type": "MAP",
                                "status": "unusable",
                                "reason": "老师实际路线未到达当幕最终首领",
                            }
                        )
                else:
                    selected = replay[index]["a"]
                    if source:
                        expected_choice = source["state"]["choices"][source["action"]]
                        current_choices = candidate.json("state")["choices"]
                        matches = [
                            number
                            for number, choice in enumerate(current_choices)
                            if choice == expected_choice
                        ]
                        if not matches:
                            raise RuntimeError(
                                "原过程动作在工具模式中缺失:"
                                + repr(expected_choice)
                                + "; 当前:"
                                + repr(current_choices)
                            )
                        selected = selected if selected in matches else matches[0]
                    baseline.obs({"op": "step", "action": replay[index]["a"]})
                    candidate.obs({"op": "step", "action": selected})
                    index += 1
                    candidate_steps += 1
                if candidate.last_observation.in_combat:
                    continue
                state = candidate.json("state")
                if state.get("over"):
                    continue
                details = candidate.json("strategic_public")
                if not details.get("reward_items") or "REWARDS" not in scene_types:
                    if enabled:
                        candidate.json("strategic_tools_disable")
                    enabled = False
                    continue
                start = index
                end = next(
                    (
                        row["step"]
                        for row in records
                        if row["step"] >= start
                        and not row["public_details"].get("reward_items")
                        and row["decision"] not in {"REWARDS", "CARD_REWARD"}
                    ),
                    len(replay),
                )
                span = [row for row in records if start <= row["step"] < end]
                audit = {
                    "type": "REWARDS",
                    "key": key,
                    "start": start,
                    "end": end,
                    "source_native_steps": list(range(start, end)),
                    "native_entry": state["decision"],
                    "calls": [],
                    "status": "error",
                }
                for record in replay[index:end]:
                    baseline.obs({"op": "step", "action": record["a"]})
                index = end
                expected_state = baseline.json("state")
                expected_save = saved_state(baseline)
                game = game_for_current()
                selections = iter(
                    row
                    for row in span
                    if row["decision"] not in {"REWARDS", "CARD_REWARD"}
                )
                try:
                    from strategic_shop_plan import teacher_action

                    for source_use in span:
                        action = teacher_action(source_use, adapter)
                        if action["action"] != "use_potion":
                            continue
                        slot = action["potion_slot"]
                        current_potions = game.row["state"]["run"]["potions"]
                        source_potions = source_use["state"]["run"]["potions"]
                        if (
                            slot >= len(current_potions)
                            or current_potions[slot] != source_potions[slot]
                        ):
                            prefix = [
                                row for row in span if row["step"] < source_use["step"]
                            ]
                            arguments = net_reward_arguments(
                                game.row, prefix, source_use["state"]["run"]
                            )
                            arguments["离开"] = False
                            receipt = call(
                                game, "奖励", arguments, start, source_use["step"]
                            )
                            audit["calls"].append(
                                {
                                    "name": "奖励",
                                    "arguments": arguments,
                                    "text": receipt.text(),
                                    "native_steps": receipt.native_steps,
                                }
                            )
                            current_potions = game.row["state"]["run"]["potions"]
                            if (
                                slot >= len(current_potions)
                                or current_potions[slot] != source_potions[slot]
                            ):
                                raise ValueError("按停点领取后，用药药栏仍与来源不符")
                        args = {"药水": slot + 1, "动作": "使用"}
                        if action.get("target_index") is not None:
                            args["目标"] = action["target_index"] + 1
                        receipt = call(
                            game,
                            "药水",
                            args,
                            source_use["step"],
                            source_use["step"] + 1,
                        )
                        audit["calls"].append(
                            {
                                "name": "药水",
                                "arguments": args,
                                "text": receipt.text(),
                                "native_steps": receipt.native_steps,
                            }
                        )
                        if not receipt.applied:
                            raise ValueError("净结果用药未执行:" + receipt.reason)
                    alternatives = [
                        row
                        for row in span
                        if row["decision"] == "CARD_REWARD"
                        and row["state"]["choices"][row["action"]][0] == "card_alt"
                        and row["state"]["choices"][row["action"]][1]
                        in {"ALT:SACRIFICE", "ALT:REROLL"}
                    ]
                    for _ in range(60):
                        current = game.surface()
                        if current.phase not in {"rewards", "card_reward", "selection"}:
                            break
                        if current.phase == "selection":
                            source = next(selections, None)
                            if source is None:
                                if expected_state.get("decision") == "CardSelect":
                                    audit["stopped_at_source_pending_selection"] = True
                                    break
                                raise ValueError("待选择缺少原过程可对应目标")
                            name, args = (
                                "选择",
                                {"选项": [matching_selection(game, source)]},
                            )
                        elif alternatives:
                            source_alt = alternatives[0]
                            slot = source_alt["public_details"]["reward_active_slot"]
                            if (
                                current.phase == "card_reward"
                                and game.row["public_details"].get("reward_active_slot")
                                == slot
                            ):
                                name, args = (
                                    "选择",
                                    {"选项": [matching_selection(game, source_alt)]},
                                )
                                alternatives.pop(0)
                            elif current.phase == "rewards":
                                selected_before = {
                                    item["slot"]
                                    for item in source_alt["public_details"][
                                        "reward_items"
                                    ]
                                    if item["selected"]
                                }
                                prefix_claims = [
                                    item["slot"] + 1
                                    for item in game.row["public_details"][
                                        "reward_items"
                                    ]
                                    if not item["selected"]
                                    and item["slot"] in selected_before
                                ]
                                if prefix_claims:
                                    prefix = [
                                        row
                                        for row in span
                                        if row["step"] < source_alt["step"]
                                    ]
                                    args = net_reward_arguments(
                                        game.row, prefix, source_alt["state"]["run"]
                                    )
                                    args["离开"] = False
                                else:
                                    args = {"领取": [slot + 1], "离开": False}
                                name = "奖励"
                            else:
                                raise ValueError("换牌或献祭不对应当前已打开的奖励组")
                        else:
                            if expected_state.get("run") is None:
                                raise ValueError("原过程终局未保留玩家入场字段")
                            name, args = (
                                "奖励",
                                net_reward_arguments(
                                    game.row, span, expected_state["run"]
                                ),
                            )
                        before = game.native_step
                        receipt = call(game, name, args, start, end)
                        audit["calls"].append(
                            {
                                "name": name,
                                "arguments": args,
                                "text": receipt.text(),
                                "native_steps": receipt.native_steps,
                            }
                        )
                        if game.native_step == before:
                            raise ValueError("工具没有提交动作:" + receipt.reason)
                        if receipt.reason not in {CHOICE, REVEAL} and not alternatives:
                            break
                    else:
                        raise RuntimeError("奖励续轮超过60次")
                    candidate_steps = game.native_step
                    differences = field_differences(
                        expected_save, saved_state(candidate)
                    )
                    audit.update(
                        status="equal" if not differences else "different",
                        differences=differences,
                    )
                except Exception as error:  # noqa: BLE001 — 保留未知宿主异常并将该界面判为不可用。
                    audit.update(
                        status="error", reason=f"{type(error).__name__}: {error}"
                    )
                if recorder:
                    recorder.validation(game, audit)
                audits.append(audit)
                (folder / "audit.json").write_text(
                    json.dumps(audits, ensure_ascii=False, indent=2) + "\n"
                )
                if audit["status"] != "equal":
                    candidate.close()
                    generation += 1
                    candidate = fresh("pair-net-" + str(generation), index)
                    candidate_steps = index
                    enabled = False
                else:
                    candidate.json("strategic_tools_disable")
                    enabled = False
            except Exception as error:  # AD12按房间隔离，随后恢复原生状态。
                if not job.get("room_tolerant"):
                    raise
                from strategic_teacher_recovery import failed_room

                index, failure = failed_room(
                    recorder, candidate, records, index, error, len(replay)
                )
                audits.append(failure)
                (folder / "audit.json").write_text(
                    json.dumps(audits, ensure_ascii=False, indent=2) + "\n"
                )
                baseline.close()
                candidate.close()
                generation += 1
                baseline = fresh("pair-original", index)
                candidate = fresh("pair-net-" + str(generation), index)
                candidate_steps = index
                enabled = False
                plan_state = {"plan": [], "walked": [], "plan_act": None}
        final_diff = field_differences(saved_state(baseline), saved_state(candidate))
        result = {
            "key": key,
            "scenes": len(audits),
            "equal": sum(audit["status"] == "equal" for audit in audits),
            "different": sum(audit["status"] == "different" for audit in audits),
            "errors": sum(audit["status"] == "error" for audit in audits),
            "resets": generation,
            "final_equal_after_resync": not final_diff,
            "final_differences": final_diff,
            "source_steps": index,
            "source_win": header.get("win", job.get("expected_win")),
        }
    except Exception as error:  # noqa: BLE001 — 按局记录失败，避免中断其余来源。
        result = {
            "key": key,
            "status": "error",
            "source_step": index,
            "reason": f"{type(error).__name__}: {error}",
        }
        if job.get("room_tolerant") and recorder is not None:
            from strategic_teacher_tail import mark_tail

            battle_entries = [
                json.loads(line)
                for line in (base / "raw" / key / "battles.jsonl")
                .read_text()
                .splitlines()
            ]
            mark_tail(recorder, records, index, error, battle_entries)
            result["unusable_tail_from"] = index
            result["compilation_accounted"] = True
    finally:
        if baseline is not None:
            baseline.close()
        if candidate is not None:
            candidate.close()
    (folder / "timing-audit.json").write_text(
        json.dumps(_TIMING_AUDITS, ensure_ascii=False, indent=2) + "\n"
    )
    if recorder:
        source_result = json.loads((base / "raw" / key / "result.json").read_text())
        if source_result.get("terminal_observed") is False:
            from strategic_teacher_tail import mark_tail

            entries = [
                json.loads(line)
                for line in (base / "raw" / key / "battles.jsonl")
                .read_text()
                .splitlines()
            ]
            mark_tail(
                recorder,
                records,
                records[-1]["step"],
                RuntimeError("原生动作上限6000，终局未观察到"),
                entries,
            )
        (folder / "viewer.json").write_text(
            json.dumps(
                recorder.document(
                    source_result,
                    complete=index == len(replay)
                    or bool(result.get("compilation_accounted")),
                ),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
    (folder / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    return result
