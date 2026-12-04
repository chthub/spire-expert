"""页面去重、提示移位与排版的离线完整 messages token 对照。

保存请求表只重渲染已记录的公开 snapshot，不执行动作；夹具表使用真实引擎
局部页面，旧侧是当前公开数据配旧组件的对照，不冒充旧版本实际请求。
仅加载本地 tokenizer；不调用模型、不跑整局、不做搜索。
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml

from eval.conversation import Conversation, reconstruct
from eval.input_metrics import measure_log
from eval.llm_client import Messages, request_messages
from eval.token_count import DEFAULT_TOKENIZER, load_token_counter
from public_menu import displayed_actions
from sim.actions import ActionMenu, _disambiguate_labels, action_label, prepare_actions
from sim.decision_view import _normalise_actions, clean_decision
from sim.env import Action, SpireEnv
from sim.render_audit import capture_fallbacks

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "log/input_cleanup_mock_v7/seed-00-final/model.jsonl"
DEFAULT_OUTPUT = ROOT / "log/input_page_review_20261116"
CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder")
FIXTURE_PAGES = ("event", "map", "card_reward", "card_bundle", "rest", "smith", "shop",
                 "upgrade", "remove", "transform", "enchant", "optional_enchant", "grant_cards",
                 "boss_relic", "potion_full", "relic_reward_parity", "optional_transform", "transform_confirm")
UNAVAILABLE_FIXTURES = {
    "treasure": "无原生打开宝箱页面的debug接口；定位后移动进入宝箱会自动结算并回到map_choice，无法停留。",
}


def read_log(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    config = next((row for row in rows if row.get("类型") == "配置"), rows[0] if rows else {})
    return config, [row for row in rows if row.get("messages") and "公开局面" in row]


def public_menu(messages: Messages) -> list[dict[str, Any]]:
    user = next(message["content"] for message in reversed(messages) if message["role"] == "user")
    return displayed_actions(yaml.safe_load(user.split("\n", 1)[1]))


def restore_actions(snapshot: dict[str, Any], actions: list[dict[str, Any]]) -> tuple[Action, ...]:
    """只恢复公开菜单能确证的动作；移动坐标只用于本页规则，不用于执行。"""
    labels = [action["说明"] for action in actions]
    restored = _normalise_actions(snapshot, actions, labels)
    for raw, label in zip(restored, labels, strict=True):
        match = re.fullmatch(r"前往 .+\((\d+),(\d+)\)(?:（消耗1次飞鞋）)?", label)
        if match:
            raw.clear()
            raw.update(action="move", col=int(match[1]))
    return tuple(restored)


def page_type(snapshot: dict[str, Any], actions: Sequence[Action]) -> str:
    kinds = {action["action"] for action in actions}
    for kind, label in (("smith_card", "锻造选牌"), ("upgrade_deck_card", "升级目标"),
                        ("remove_deck_card", "移除目标"), ("transform_deck_card", "变化目标"),
                        ("enchant_deck_card", "附魔目标"), ("grant_deck_card", "获得牌目标"),
                        ("potion_swap", "满槽药水"), ("move", "地图"),
                        ("rest_option", "普通篝火"), ("event_choice", "事件"),
                        ("pick_card_reward", "卡牌奖励"), ("pick_relic_reward", "遗物领取"),
                        ("pick_boss_relic", "首领遗物"), ("collect_treasure", "宝箱")):
        if kind in kinds:
            return label
    if kinds == {"confirm_deck_selection"}:
        return "选牌确认"
    if any(kind.startswith("shop_") for kind in kinds):
        return "商店"
    return str(snapshot.get("当前阶段", "未分类"))


def rerender_source(path: Path, count: Callable[[Messages], int]) -> list[dict[str, Any]]:
    config, rows = read_log(path)
    if any(row.get("尝试", 1) != 1 for row in rows):
        raise ValueError(f"{path}: 含修复请求，需显式恢复修复历史，不能按成功步骤重放")
    mode = config.get("input_mode", rows[0].get("input_mode", "independent") if rows else "independent")
    context = Conversation(input_mode=mode, token_count=count,
                           context_budget_tokens=config.get("context_budget_tokens", 16384),
                           server_max_model_len=config.get("server_max_model_len", 16384), max_output_tokens=512)
    result = []
    for number, row in enumerate(rows, 1):
        before = copy.deepcopy(row["公开局面"])
        original_messages = copy.deepcopy(row["messages"])
        if reconstruct(original_messages) != before:
            raise ValueError(f"{path}: 第{number}次原messages无法还原保存snapshot")
        actions = public_menu(original_messages)
        labels = tuple(action["说明"] for action in actions)
        native = restore_actions(before, actions)
        with capture_fallbacks() as fallbacks:
            after, labels = clean_decision(before, actions, labels)
        labels = tuple(_disambiguate_labels(native, after, list(labels)))
        phase = "map_choice" if any(action["action"] == "move" for action in native) else "saved_public_page"
        menu = ActionMenu(phase, native, after, labels, map_layout=row.get("map_layout", config.get("map_layout", "full")))
        request = context.prepare(menu)
        if reconstruct(request.messages) != after:
            raise ValueError(f"{path}: 第{number}次重渲染messages无法还原snapshot")
        assistant = row.get("外部响应", {}).get("content")
        context.commit(menu, request, assistant)
        result.append({
            "scope": "saved_request_rerender", "rerender_only": True, "actual_new_request": False,
            "source": str(path), "request_index": number, "step": row.get("步"),
            "page_type": page_type(before, native), "input_mode": mode, "map_layout": menu.map_layout,
            "max_output_tokens": 512, "before_tokens": count(original_messages), "after_tokens": count(request.messages),
            "before_snapshot": before, "after_snapshot": after,
            "before_messages": original_messages, "after_messages": request.messages,
            "before_public_actions": actions, "after_public_actions": menu.public_actions(),
            "recovered_actions_for_rules_only": native, "original_assistant": assistant,
            "after_context_reset": request.context_reset, "after_reset_reason": request.reset_reason or None,
            "after_context_segment": request.context_segment,
            "reconstruct_verified": True, "development_fallbacks": copy.deepcopy(fallbacks),
        })
    return result


class _LegacyDumper(yaml.SafeDumper):
    """上一轮组件：短标量列表全flow，多行字符串双引号，width=inf。"""


def _legacy_list(dumper, values):
    inline = all(value is None or isinstance(value, (int, float, bool))
                 or isinstance(value, str) and len(value) <= 80 for value in values)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", values, flow_style=inline)


def _legacy_string(dumper, value):
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style='"' if "\n" in value else None)


_LegacyDumper.add_representer(list, _legacy_list)
_LegacyDumper.add_representer(str, _legacy_string)


def legacy_messages(snapshot: dict[str, Any], actions: list[dict[str, Any]], reference: Messages) -> Messages:
    header = next(message["content"] for message in reversed(reference) if message["role"] == "user").split("\n", 1)[0]
    system = next(message["content"] for message in reference if message["role"] == "system")
    payload = {"公开局面": snapshot, "合法动作": actions}
    text = yaml.dump(payload, Dumper=_LegacyDumper, allow_unicode=True, sort_keys=False, width=float("inf")).rstrip()
    if json.dumps(yaml.safe_load(text), ensure_ascii=False) != json.dumps(payload, ensure_ascii=False):
        raise ValueError("旧组件序列化未无损保留公开数据")
    return [{"role": "system", "content": system}, {"role": "user", "content": header + "\n" + text}]


def fixture_env(page: str, character: str = "Ironclad") -> SpireEnv:
    """通过原生接口建立当前页，只执行到涅奥奖励、锻造或Claws确认所需的局部动作。"""
    if page == "relic_reward_parity":
        env = SpireEnv().reset(4, character=character, mode="parity")
        env.legal_actions()  # materialize正常涅奥当前页面，不读取后续奖励。
        env.step({"action": "event_choice", "idx": 0})
        kinds = {action["action"] for action in env.legal_actions()}
        if not {"pick_relic_reward", "skip_relic"} <= kinds:
            raise ValueError(f"{character}: 旧兼容夹具未进入遗物领取确认页")
        return env
    env = SpireEnv().reset(42, character=character, mode="agent", neow_start=False)
    rm = env.rm
    if rm is None:
        raise RuntimeError("真实引擎未创建")
    rm.set_player(hp=10, gold=300)
    rm.debug_set_master_deck(["Injury", "StrikeIronclad", "DefendIronclad", "StrikeIronclad", "Bash"])
    if page in {"optional_transform", "transform_confirm"}:
        rm.debug_set_master_deck(["StrikeIronclad"] * 8)
        rm.force_add_relic("Claws")
        if page == "transform_confirm":
            for _ in range(6):
                env.step(next(action for action in env.legal_actions() if action["action"] == "transform_deck_card"))
    elif page == "map":
        entry = rm.full_map()["rows"][0][0]
        rm.debug_place_on_map(1, entry["col"], entry["row"], [], 0, 0)
    elif page == "event":
        rm.debug_enter_event("MorphicGrove")
    elif page in {"rest", "smith"}:
        rm.debug_enter_rest_site()
        if page == "smith":
            env.step({"action": "rest_option", "idx": 1})
    elif page == "card_reward":
        rm.debug_open_card_offer(["Bash", {"id": "Anger", "upgraded": True}])
    elif page == "card_bundle":
        rm.debug_open_card_offer([], bundles=[["Bash", "Anger"], ["DefendIronclad"]])
    elif page == "shop":
        rm.debug_open_shop({"cards": [{"id": "Bash", "price": 20, "available": True}],
                            "relics": [{"id": "Anchor", "price": 80, "available": True}],
                            "potions": [{"id": "FirePotion", "price": 30, "available": True}],
                            "removal_cost": 75, "removal_used": False})
    elif page == "upgrade":
        rm.debug_queue_deck_upgrades(2)
    elif page == "remove":
        rm.debug_queue_deck_removals(2)
    elif page == "transform":
        rm.debug_queue_deck_transforms(2, basic_only=True)
    elif page in {"enchant", "optional_enchant"}:
        rm.debug_queue_deck_enchant("GOOPY", optional=page == "optional_enchant", count=2)
    elif page == "grant_cards":
        rm.debug_queue_card_grant(["Bash", "Anger"], pick=2, min_pick=0)
    elif page == "boss_relic":
        rm.debug_open_boss_relic(["Anchor", "BurningBlood"])
    elif page == "potion_full":
        rm.debug_set_potion_state(["FIRE_POTION", "BLOCK_POTION", "DEXTERITY_POTION"])
        rm.debug_queue_potion_swap("ENERGY_POTION")
    elif page != "map":
        raise ValueError(f"没有原生夹具: {page}")
    return env


def fixture_comparisons(reference: Messages, count: Callable[[Messages], int], *,
                        characters: Sequence[str] = CHARACTERS,
                        pages: Sequence[str] = FIXTURE_PAGES) -> list[dict[str, Any]]:
    records = []
    for character in characters:
        for page in pages:
            env = fixture_env(page, character)
            identity = lambda snapshot, actions, labels: (copy.deepcopy(snapshot), tuple(labels))
            with patch("sim.decision_view.clean_decision", side_effect=identity):
                raw = prepare_actions(env)
            labels = tuple(raw.labels[i] if action["action"] == "move" else action_label(action, raw.snapshot)
                           for i, action in enumerate(raw.actions))
            public = [{"动作": i, "说明": label} for i, label in enumerate(labels, 1)]
            before = legacy_messages(raw.snapshot, public, reference)
            after = prepare_actions(env)
            messages = request_messages(after.prompt())
            if reconstruct(messages) != after.snapshot:
                raise ValueError("夹具重渲染不能还原snapshot")
            records.append({"scope": "fixture_component_comparison", "actual_new_request": False,
                            "fixture_page": page, "character": character, "page_type": page_type(after.snapshot, after.actions),
                            "input_mode": "independent", "map_layout": "full", "max_output_tokens": 512,
                            "decision_mode": env.mode, "legacy_compatibility_fixture": page == "relic_reward_parity",
                            "before_tokens": count(before), "after_tokens": count(messages),
                            "before_snapshot": raw.snapshot, "after_snapshot": after.snapshot,
                            "before_messages": before, "after_messages": messages,
                            "before_public_actions": public, "after_public_actions": after.public_actions(),
                            "reconstruct_verified": True})
    return records


def summarise(records: Sequence[dict[str, Any]], key: str = "page_type") -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        groups.setdefault(str(row[key]), []).append(row)
    return [{key: name, "samples": len(rows),
             "before_mean_messages_tokens": statistics.mean(row["before_tokens"] for row in rows),
             "after_mean_messages_tokens": statistics.mean(row["after_tokens"] for row in rows),
             "mean_saved_tokens": statistics.mean(row["before_tokens"] - row["after_tokens"] for row in rows)}
            for name, rows in sorted(groups.items())]


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def write_source_products(records: Sequence[dict[str, Any]], output: Path, tokenizer: str) -> list[dict[str, Any]]:
    """另存兼容measure_log的派生日志，原回复仅用于离线重建历史。"""
    mappings = []
    for source in dict.fromkeys(row["source"] for row in records):
        selected = [row for row in records if row["source"] == source]
        source_path = Path(source)
        name = "main-27" if source_path == DEFAULT_SOURCE else source_path.stem
        folder = output / "sources" / name
        if any(mapping["directory"] == str(folder) for mapping in mappings):
            raise ValueError(f"追加日志文件名重复，不能覆盖派生产物: {name}")
        folder.mkdir(parents=True, exist_ok=True)
        config, _ = read_log(source_path)
        derived = [{"类型": "开始", "derived_rerender": True, "actual_new_request": False,
                    "source": source, "input_mode": selected[0]["input_mode"],
                    "map_layout": selected[0]["map_layout"], "max_output_tokens": 512,
                    "stable_map": config.get("stable_map"), "tokenizer_path": tokenizer}]
        for row in selected:
            derived.append({"类型": "模型输出", "步": row["step"], "尝试": 1,
                            "derived_rerender": True, "actual_new_request": False,
                            "source": source, "source_request_index": row["request_index"],
                            "input_mode": row["input_mode"], "map_layout": row["map_layout"],
                            "context_reset": row["after_reset_reason"],
                            "conversation_segment": row["after_context_segment"],
                            "messages": row["after_messages"], "公开局面": row["after_snapshot"],
                            "输入": row["after_messages"][-1]["content"],
                            "local_input_tokens": row["after_tokens"],
                            "外部响应": {"content": row["original_assistant"], "usage": None},
                            "original_assistant_reused": True,
                            "derivation_note": "仅离线重渲染；回复取自原日志以重建历史，没有新模型请求或新回复。"})
        new_log = folder / "model.jsonl"
        _write_jsonl(new_log, derived)
        metrics = measure_log(new_log, tokenizer) | {
            "derived_rerender": True, "actual_new_request": False, "source": source,
            "reply_basis": "original_assistant_reused_for_history_only", "max_output_tokens": 512}
        metrics_path = folder / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _write_jsonl(folder / "per_request.jsonl", selected)
        mappings.append({"source": source, "directory": str(folder), "derived_log": str(new_log),
                         "metrics": str(metrics_path), "per_request": str(folder / "per_request.jsonl"),
                         "requests": len(selected)})
    return mappings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", default=[], help="追加保存请求日志；可重复，始终单列默认27次主表")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--skip-fixtures", action="store_true")
    args = parser.parse_args()
    count = load_token_counter(args.tokenizer)
    sources = list(dict.fromkeys([DEFAULT_SOURCE, *(path.resolve() for path in args.source)]))
    records = [row for source in sources for row in rerender_source(source, count)]
    main_records = [row for row in records if row["source"] == str(DEFAULT_SOURCE)]
    if len(main_records) != 27:
        raise ValueError(f"默认主表应有27次已保存请求，实际{len(main_records)}次")
    _, original = read_log(DEFAULT_SOURCE)
    fixtures = [] if args.skip_fixtures else fixture_comparisons(original[0]["messages"], count)
    args.output.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.output / "rerender_records.jsonl", records)
    _write_jsonl(args.output / "fixture_records.jsonl", fixtures)
    mappings = write_source_products(records, args.output, args.tokenizer)
    (args.output / "metrics.json").write_text(json.dumps([
        json.loads(Path(mapping["metrics"]).read_text(encoding="utf-8")) for mapping in mappings
    ], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics = [{key: row[key] for key in ("source", "request_index", "step", "page_type", "input_mode", "map_layout",
                                          "before_tokens", "after_tokens", "after_context_reset", "after_reset_reason", "after_context_segment")}
               for row in records]
    report = {"method": "保存请求离线重渲染；不是新实际请求。旧侧为保存的完整messages；新侧复用生产clean_decision/ActionMenu/Conversation。",
              "token_scope": "完整messages，包含system、历史和聊天模板生成前缀；预留输出512 tokens不计入输入。",
              "tokenizer": args.tokenizer, "max_output_tokens": 512,
              "main_source": str(DEFAULT_SOURCE), "main_table": summarise(main_records),
              "source_statistics": [{"source": str(source), "requests": len(selected), "pages": summarise(selected),
                                     "overall": summarise([dict(row, group="全部") for row in selected], "group")}
                                    for source in sources if (selected := [row for row in records if row["source"] == str(source)])],
              "per_request": metrics, "source_mapping": mappings,
              "main_table_note": "27次中若含其它真实目标页则额外单列，不把变化目标混入事件或锻造。",
              "replies_note": "所有派生日志回复均复用原assistant，仅用于重建消息历史；没有新模型请求或回复。",
              "fixture_scope": "夹具组件对照：同一当前引擎公开页面，未去重snapshot配旧Dumper/旧user通用规则/旧system；不是原版本整局或实际旧请求。",
              "fixture_table": summarise(fixtures, "fixture_page"), "fixture_samples": len(fixtures),
              "unavailable_native_fixtures": UNAVAILABLE_FIXTURES,
              "artifacts": {"saved_requests": "rerender_records.jsonl", "fixtures": "fixture_records.jsonl"}}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "saved_requests": len(records), "fixtures": len(fixtures), "main_table": report["main_table"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
