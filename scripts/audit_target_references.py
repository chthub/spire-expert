"""真实v7商店/锻造已保存请求：目标瘦引用与当前排版的离线token对照。

原请求只读，排除修复尝试；新侧只重渲染公开snapshot，不运行游戏、搜索或模型。
--select-only 可在renderer开发期间先保存取样清单，不生成最终计数或覆盖文档。
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

from eval.llm_client import Messages, request_messages
from eval.token_count import DEFAULT_TOKENIZER, load_token_counter
from public_menu import displayed_actions, page_actions
from scripts.audit_input_pages import public_menu, restore_actions
from sim.actions import ActionMenu, _disambiguate_labels
from sim.decision_view import clean_decision
from sim.render_audit import capture_fallbacks

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "log/单局预览_v7_full/seed-00/model.jsonl"
DEFAULT_OUTPUT = ROOT / "log/target_reference_review_v7"
CLEANUP_DOCUMENT = ROOT / "log/提示词预览/输入清理与行内列表.md"
SMITH_DOCUMENT = ROOT / "log/提示词预览/交互式选牌_篝火锻造.md"
_TARGET_META = frozenset({"用途", "牌组编号", "动作", "数量", "编号", "代表编号", "升级后", "升级变化"})


def _same(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, ensure_ascii=False, allow_nan=False) == json.dumps(
        right, sort_keys=True, ensure_ascii=False, allow_nan=False)


def select_requests(source: Path) -> list[dict[str, Any]]:
    """完整公开商店及锻造目标页，只取尝试1；不按残余合法动作清单判断页型。"""
    selected = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("messages") or row.get("尝试", 1) != 1:
            continue
        snapshot = row.get("公开局面", {})
        decision = snapshot.get("当前决策", {})
        smith = decision.get("用途") == "锻造升级目标" or any(
            target.get("用途") == "锻造升级目标" for target in decision.get("目标牌组", []))
        if snapshot.get("当前阶段") == "商店" or smith:
            selected.append(row)
    return selected


def _payload(messages: Messages) -> dict[str, Any]:
    user = next(message["content"] for message in reversed(messages) if message["role"] == "user")
    return yaml.safe_load(user.split("\n", 1)[1])


def _numbers(rows: Sequence[dict[str, Any]]) -> list[int]:
    result = [row["动作"] for row in rows]
    if any(type(number) is not int or number < 1 for number in result) or len(set(result)) != len(result):
        raise ValueError("完整动作菜单必须含互不相同的正整数N")
    return result


def validate_action_coverage(payload: dict[str, Any], expected: Sequence[int]) -> dict[str, int]:
    """分别检查页面与余项，不能用会去重的displayed_actions掩盖重复动作号。"""
    rows = [*page_actions(payload["公开局面"]), *payload.get("合法动作", [])]
    counts = Counter(row["动作"] for row in rows)
    if set(counts) != set(expected) or any(amount != 1 for amount in counts.values()):
        raise ValueError(f"动作N缺失或重复：{dict(counts)}，应为{list(expected)}")
    if _numbers(displayed_actions(payload)) != sorted(expected):
        raise ValueError("完整展示菜单与原动作号不一致")
    return {str(number): counts[number] for number in sorted(counts)}


def validate_plain_routes(body: str) -> int:
    """只检查已知路线字段的YAML scalar样式，不靠正文关键词猜测引号。"""
    route_fields = {"表达式", "expression", "当前计划路线", "planned_route", "剩余表达式", "remaining_expression", "表达式行"}
    scalars: list[yaml.ScalarNode] = []

    def visit(node: Any, route: bool = False) -> None:
        if isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                visit(value, key.value in route_fields)
        elif isinstance(node, yaml.SequenceNode):
            for value in node.value:
                visit(value, route)
        elif isinstance(node, yaml.ScalarNode) and route:
            scalars.append(node)

    visit(yaml.compose(body))
    if any(node.style is not None for node in scalars):
        raise ValueError("路线表达式仍有引号或块标量marker")
    return len(scalars)


def _masters(target: dict[str, Any]) -> list[int]:
    indices = target["牌组编号"]
    return [indices] if type(indices) is int else list(indices)


def _face(snapshot: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    faces = []
    for index in _masters(target):
        matches = [card for card in snapshot["牌组"] if index in (
            card["编号"] if isinstance(card["编号"], list) else [card["编号"]])]
        if len(matches) != 1:
            raise ValueError(f"目标牌组实体编号{index}不能唯一关联根牌面")
        faces.append({key: value for key, value in matches[0].items() if key not in _TARGET_META})
    if not faces or any(not _same(face, faces[0]) for face in faces):
        raise ValueError("目标引用的根牌面不一致")
    return copy.deepcopy(faces[0])


def validate_target_semantics(before: dict[str, Any], after: dict[str, Any]) -> list[dict[str, Any]]:
    if not _same(before["牌组"], after["牌组"]):
        raise ValueError("根牌组字段、类型或数值发生变化")
    old_decision, new_decision = before.get("当前决策", {}), after.get("当前决策", {})
    old_targets = {row["动作"]: row for row in old_decision.get("目标牌组", [])}
    new_targets = {row["动作"]: row for row in new_decision.get("目标牌组", [])}
    if set(old_targets) != set(new_targets):
        raise ValueError("目标动作N绑定发生变化")
    bindings = []
    for number, old in old_targets.items():
        new = new_targets[number]
        if _masters(old) != _masters(new) or old.get("名称") != new.get("名称"):
            raise ValueError(f"动作{number}关联的牌组实体或名称改变")
        if len(_masters(new)) == 1 and type(new["牌组编号"]) is not int:
            raise ValueError("单牌目标应使用int牌组编号")
        old_purpose = old.get("用途", old_decision.get("用途"))
        new_purpose = new.get("用途", new_decision.get("用途"))
        if old_purpose != new_purpose:
            raise ValueError(f"动作{number}操作用途改变")
        base = _face(after, new)
        old_current = {key: value for key, value in old.items() if key not in _TARGET_META}
        if any(key not in base or not _same(value, base[key]) for key, value in old_current.items()):
            raise ValueError(f"动作{number}当前牌面不能从根牌组恢复")
        upgraded = None
        if "升级后" in old:
            if "升级变化" not in new:
                raise ValueError(f"动作{number}丢失升级变化")
            changes = copy.deepcopy(new["升级变化"])
            removed = changes.pop("移除字段", [])
            upgraded = {key: value for key, value in base.items() if key not in removed}
            upgraded.update(changes)
            if not _same(upgraded, old["升级后"]):
                raise ValueError(f"动作{number}升级变化不能重建原完整升级后牌面")
        bindings.append({"动作": number, "牌组编号": _masters(new), "用途": new_purpose,
                         "current_face": base, "upgraded_face": upgraded})
    for field in ("卡牌", "遗物", "药水"):
        expected = copy.deepcopy(old_decision.get(field, []))
        for row in expected:
            for flag in ("未售罄", "可购买"):
                if row.get(flag) is True:
                    row.pop(flag)
        if not _same(expected, new_decision.get(field, [])):
            raise ValueError(f"商品{field}除默认true flags之外的属性或动作绑定发生变化")
    return bindings


def rerender_request(row: dict[str, Any], count: Callable[[Messages], int]) -> dict[str, Any]:
    before = copy.deepcopy(row["公开局面"])
    before_messages = copy.deepcopy(row["messages"])
    if not _same(_payload(before_messages)["公开局面"], before):
        raise ValueError("原完整messages与保存snapshot不一致")
    public = public_menu(before_messages)
    numbers = _numbers(public)
    # ActionMenu接收完整1..N菜单。拒绝不完整来源，不能给残清单重新编号。
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError("来源不是完整连续1..N菜单；禁止重新编号")
    native = restore_actions(before, public)
    with capture_fallbacks() as audit:
        after, labels = clean_decision(before, public, [action["说明"] for action in public])
    labels = tuple(_disambiguate_labels(native, after, list(labels)))
    menu = ActionMenu("saved_public_page", native, after, labels, map_layout=row.get("map_layout", "full"))
    text_prompt, json_prompt = menu.prompt(), menu.prompt(format="json")
    text_payload = yaml.safe_load(text_prompt.split("\n", 1)[1])
    json_payload = json.loads(json_prompt.split("\n", 1)[1])
    if not _same(text_payload, json_payload) or not _same(text_payload["公开局面"], after):
        raise ValueError("JSON/text反解未保留同一份snapshot、字段类型或数值")
    occurrences = validate_action_coverage(text_payload, numbers)
    route_count = validate_plain_routes(text_prompt.split("\n", 1)[1])
    bindings = validate_target_semantics(before, after)
    after_messages = request_messages(text_prompt)
    return {"step": row["步"], "attempt": 1,
            "page_type": "商店" if before["当前阶段"] == "商店" else "锻造选牌",
            "derived_rerender": True, "actual_new_request": False, "source_is_real_4b": True,
            "max_output_tokens": 512, "before_messages": before_messages, "after_messages": after_messages,
            "before_snapshot": before, "after_snapshot": after,
            "before_tokens": count(before_messages), "after_tokens": count(after_messages),
            "before_public_actions": public, "after_public_actions": displayed_actions(text_payload),
            "before_action_numbers": numbers, "after_action_numbers": _numbers(displayed_actions(text_payload)),
            "after_number_occurrences": occurrences, "target_bindings": bindings, "route_scalar_count": route_count,
            "residual_actions": text_payload.get("合法动作", []), "after_json_prompt": json_prompt,
            "validation": {"root_deck_unchanged": True, "target_operations_preserved": True,
                           "unique_complete_action_numbers": True, "json_text_snapshot_identical": True,
                           "route_scalars_plain_without_markers_or_quotes": True},
            "development_fallbacks": copy.deepcopy(audit)}


def summarize(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for page in ("商店", "锻造选牌"):
        rows = [row for row in records if row["page_type"] == page]
        if not rows:
            continue
        result.append({"page_type": page, "samples": len(rows), "steps": [row["step"] for row in rows],
                       "before_mean_messages_tokens": statistics.mean(row["before_tokens"] for row in rows),
                       "after_mean_messages_tokens": statistics.mean(row["after_tokens"] for row in rows),
                       "mean_saved_tokens": statistics.mean(row["before_tokens"] - row["after_tokens"] for row in rows)})
    return result


def _message_blocks(messages: Messages) -> str:
    return "\n\n".join(f"### message {number} · {message['role']}\n\n```text\n{message['content'].rstrip()}\n```"
                        for number, message in enumerate(messages, 1))


def export_documents(records: Sequence[dict[str, Any]], source: Path, *,
                     cleanup: Path = CLEANUP_DOCUMENT, smith: Path = SMITH_DOCUMENT) -> None:
    shop_row = next(row for row in records if row["page_type"] == "商店")
    smith_row = next(row for row in records if row["page_type"] == "锻造选牌")
    summary = summarize(records)
    header = ("包含真实4B v7日志中尝试1的5次商店与1次锻造选牌输入；不含第81步修复尝试2。"
              "改前是原完整messages，改后是保存公开snapshot按当前生产格式离线重渲染，未发起新模型请求或新对局。种子0保留评测，禁止入训。\n\n"
              f"原日志：`{source.relative_to(ROOT) if source.is_relative_to(ROOT) else source}`（只读，未覆盖）。"
              "完整messages token由本地Qwen3-4B聊天模板计算，含system与generation prompt；预留输出512 token不计入输入。\n")
    table = "| 页面 | 样本数 | 原平均完整messages token | 当前重渲染平均token | 平均减少token |\n| --- | ---: | ---: | ---: | ---: |\n"
    for group in summary:
        table += f"| {group['page_type']} | {group['samples']} | {group['before_mean_messages_tokens']:.2f} | {group['after_mean_messages_tokens']:.2f} | {group['mean_saved_tokens']:.2f} |\n"
    notes = ("## 当前输入约定与验证\n\n"
             "- 根牌组完整保留；目标牌组通过牌组编号引用，单牌编号为int，同用途提升至页级。\n"
             "- `升级变化`只列相对根牌面的变化，缺字段沿用；`移除字段`显式说明升级后不再存在的属性。\n"
             "- 商品省略默认true的未售罄／可购买，false、价格、特价和效果等属性保留。\n"
             "- 当前决策内带`动作:N`的项目就是可选动作；末尾合法动作仅列额外项。完整菜单须合并两处，沿用原N，不能给余项重新编号。\n"
             "- 路线scalar由生产normalize_route_scalars规范化，文本以标准plain续行展示，无块标量marker；JSON/text反解共享同一snapshot。\n"
             "- 六份输入均验证原N完整且每个N只出现一次、根牌组不丢、目标与升级变化可无损重建；商品非默认状态保持。\n\n"
             "开发产物：`log/target_reference_review_v7/report.json`、`records.jsonl`和`selected_requests.jsonl`。"
             "旧历史日志和其它产物保留；本页当前完整块只展示首次商店与锻造。\n")
    examples = []
    for name, row in (("首次真实商店", shop_row), ("真实篝火锻造目标页", smith_row)):
        examples.append(f"## {name}：第{row['step']}步\n\n"
                        f"原完整输入{row['before_tokens']} token，当前重渲染{row['after_tokens']} token；"
                        f"完整动作号{row['after_action_numbers']}。以下是当前离线重渲染的全部messages。\n\n"
                        + _message_blocks(row["after_messages"]))
    cleanup.write_text("# 真实v7输入：目标引用、商品状态与动作去重\n\n" + header + "\n## 同类平均完整输入token\n\n" + table + "\n" + notes + "\n" + "\n\n".join(examples) + "\n", encoding="utf-8")
    smith_header = ("只展示真实4B v7日志中第167步尝试1的锻造目标页；不包含商店完整块或第81步修复请求。"
                    "改前是原完整messages，改后是保存公开snapshot按当前生产格式离线重渲染，未发起新模型请求或新对局。"
                    "种子0保留评测，禁止入训。\n\n"
                    f"原日志：`{source.relative_to(ROOT) if source.is_relative_to(ROOT) else source}`（只读，未覆盖）。"
                    "本地Qwen3-4B聊天模板统计完整messages，含system与generation prompt；预留输出512 token不计入输入。\n")
    smith.write_text("# 真实v7第167步：篝火锻造目标页当前完整输入\n\n" + smith_header + "\n"
                    f"此页取第{smith_row['step']}步，原输入{smith_row['before_tokens']} token，当前离线重渲染{smith_row['after_tokens']} token。"
                    "完整牌面保留在根牌组，目标只引用编号与升级变化。\n\n## 完整messages\n\n"
                    + _message_blocks(smith_row["after_messages"]) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--write-docs", action="store_true", help="renderer最终验收后覆盖此次负责的两份完整预览文档")
    args = parser.parse_args()
    selected = select_requests(args.source)
    if args.source.resolve() == DEFAULT_SOURCE and [row["步"] for row in selected] != [81, 82, 83, 167, 191, 192]:
        raise ValueError("真实v7取样范围与已核对的五商店一锻造不符")
    if args.select_only and args.write_docs:
        parser.error("--select-only不能同时覆盖最终文档")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "selected_requests.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8")
    selection = {"source": str(args.source), "steps": [row["步"] for row in selected], "attempt": 1,
                 "excluded": [{"step": 81, "attempt": 2, "reason": "修复请求，不重复计同一局面"}],
                 "final_export_ready": not args.select_only}
    if args.select_only:
        (args.output / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(selection, ensure_ascii=False))
        return
    count = load_token_counter(args.tokenizer)
    records = [rerender_request(row, count) for row in selected]
    (args.output / "records.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    report = selection | {"derived_rerender": True, "actual_new_request": False,
                          "tokenizer": args.tokenizer, "token_scope": "full messages with chat template and generation prompt",
                          "max_output_tokens": 512, "summary": summarize(records),
                          "per_request": [{key: row[key] for key in ("step", "attempt", "page_type", "before_tokens", "after_tokens",
                                                                      "before_action_numbers", "after_action_numbers", "validation")} for row in records]}
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.write_docs:
        export_documents(records, args.source)
    print(json.dumps({"output": str(args.output), "summary": report["summary"], "documents_written": args.write_docs}, ensure_ascii=False))


if __name__ == "__main__":
    main()
