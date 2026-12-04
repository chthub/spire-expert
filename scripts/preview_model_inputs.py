"""CPU mock完整对局：输入清理验收、同场景token计数和开发回退记录。

只加载本地tokenizer，固定公开最短篝火路线与锻造优先，不访问模型服务。
每牌单行仅为此脚本的离线估计，不改变生产序列化。
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from eval.llm_client import ModelInput, ModelReply, mock_reply, request_messages
from eval.run_game import run_game
from eval.token_count import load_token_counter
from public_menu import displayed_actions
from sim.env import SpireEnv
from sim.map_forecast import shortest_target_steps
from sim.map_view import public_map_from_env
from sim.render import _TextDumper
from sim.render_audit import capture_fallbacks


class _InlineCard(dict[str, Any]):
    """仅用于离线估计的无损YAML flow mapping。"""


class _EstimateDumper(_TextDumper):
    pass


def _inline_card(dumper, card):
    return dumper.represent_mapping("tag:yaml.org,2002:map", card, flow_style=True)


_EstimateDumper.add_representer(_InlineCard, _inline_card)


def one_line_deck_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """只将主牌组归并条目压成一行，保留全部字段、类型和其它输入。"""
    result = copy.deepcopy(messages)
    rules, body = result[-1]["content"].split("\n", 1)
    payload = yaml.safe_load(body)
    deck = payload["公开局面"].get("牌组", [])
    payload["公开局面"]["牌组"] = [_InlineCard(card) for card in deck]
    rendered = yaml.dump(payload, Dumper=_EstimateDumper, allow_unicode=True,
                         sort_keys=False, width=float("inf")).rstrip()
    # JSON文本也区分bool/int、int/float，避免Python相等比较掩盖类型变化。
    assert json.dumps(yaml.safe_load(rendered), ensure_ascii=False) == json.dumps(payload, ensure_ascii=False)
    result[-1]["content"] = rules + "\n" + rendered
    return result


def campfire_mock(env: SpireEnv, prompt: ModelInput) -> ModelReply:
    """只用公开观察排序；与改前验收使用同一动作策略。"""
    user = request_messages(prompt)[-1]["content"]
    payload = yaml.safe_load(user.split("\n", 1)[1])
    actions = displayed_actions(payload)
    purpose = payload["公开局面"].get("当前决策", {}).get("用途")
    targets = actions if purpose in {"锻造升级目标", "升级目标"} else []
    if targets:
        choice = next((a for a in targets if "痛击" in a["说明"]), targets[0])
    else:
        smith = [a for a in actions if "选择篝火选项：锻造" in a["说明"]]
        moves = [a for a in actions if a["说明"].startswith("前往 ")]
        if smith:
            choice = smith[0]
        elif moves:
            graph = public_map_from_env(env, full=True)
            assert graph.current is not None

            def rank(item):
                match = re.search(r"\((\d+),(\d+)\)", item["说明"])
                assert match is not None
                target = (int(match[1]), int(match[2]))
                if graph.nodes[target].kind == "RestSite":
                    return 0
                assert graph.current is not None
                cost = int(target not in graph.nodes[graph.current].children)
                future = replace(graph, current=target,
                                 flight_charges_left=graph.flight_charges_left - cost)
                steps = shortest_target_steps(future)["RestSite"]
                return steps if steps is not None else 10000

            choice = min(moves, key=rank)
        else:
            return mock_reply(prompt)
    # mock只验证执行链路；固定验收策略不冒充模型的战略解释。
    return ModelReply(json.dumps({"理由": f"按公开篝火路线与锻造优先的固定验收策略，选择{choice['说明']}。",
                                  "动作": choice["动作"]}, ensure_ascii=False))


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _identity(snapshot: dict[str, Any]) -> dict[str, Any]:
    keys = ("游戏版本", "角色", "进阶", "层数", "当前阶段", "当前房间", "玩家")
    result = {key: snapshot[key] for key in keys if key in snapshot}
    result["牌组"] = [{key: card[key] for key in ("编号", "数量", "名称", "已升级", "费用")
                     if key in card} for card in snapshot["牌组"]]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--before-log", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = SpireEnv().reset(0, mode="agent")
    log = args.output / "model.jsonl"
    with capture_fallbacks() as audit, log.open("x") as stream:
        summary = run_game(env, lambda request: campfire_mock(env, request), stream,
                           sims=1000, boss_sims=4000, max_output_tokens=512)
    unique = [dict(zip(("category", "entity", "detail"), row, strict=True))
              for row in sorted({(r["category"], r["entity"], r["detail"]) for r in audit})]
    (args.output / "fallbacks.json").write_text(json.dumps({
        "scope": "Ironclad A0 seed0 agent independent/full complete CPU mock run",
        "calls": len(audit), "unique_entries": unique,
        "categories": dict(Counter(r["category"] for r in audit)),
    }, ensure_ascii=False, indent=2) + "\n")
    after = [r for r in _records(log) if r.get("类型") == "模型输出"]
    for row in after:
        for message in row["messages"]:
            assert not re.search(r"未核验|未校验|尚未|unverified|简短", message["content"], re.IGNORECASE)
    before_records = _records(args.before_log) if args.before_log else []
    before = [r for r in before_records if r.get("类型") == "模型输出"]
    count = load_token_counter()
    comparisons = []
    if before:
        assert len(before) == len(after)
        old_end = before_records[-1]
        assert all(old_end[key] == summary[key] for key in ("status", "floor", "steps", "requests", "auto_steps"))
        for old, new in zip(before, after, strict=True):
            assert old["步"] == new["步"]
            assert _identity(old["公开局面"]) == _identity(new["公开局面"])
        old_choices = [r["选择"]["动作"] for r in before_records if r.get("类型") == "战略执行"]
        new_choices = [r["选择"]["动作"] for r in _records(log) if r.get("类型") == "战略执行"]
        assert old_choices == new_choices
        (args.output / "before_inputs.json").write_text(json.dumps([
            {"step": row["步"], "snapshot": row["公开局面"], "messages": row["messages"]} for row in before
        ], ensure_ascii=False, indent=2) + "\n")
    for index, row in enumerate(after):
        current = count(row["messages"])
        compact = count(one_line_deck_messages(row["messages"]))
        comparisons.append({"step": row["步"], "phase": row["公开局面"]["当前阶段"],
                            "deck_groups": len(row["公开局面"]["牌组"]),
                            "before_tokens": count(before[index]["messages"]) if before else None,
                            "after_tokens": current, "one_line_deck_tokens": compact,
                            "extra_saved_tokens": current - compact})
    result = {"summary": summary, "paired_same_states": bool(before),
              "tokenizer": "models/Qwen3-4B-Instruct-2507", "token_scope": "full messages with chat template",
              "deck_estimate_scope": "main deck grouped entries only, all fields and types retained; not implemented in renderer",
              "comparisons": comparisons}
    (args.output / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **{key: summary[key] for key in (
        "status", "floor", "steps", "requests", "auto_steps", "invalid_outputs", "transport_errors", "fallbacks"
    )}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
