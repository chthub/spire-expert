"""原600局的开销、退回原因和接管关联；不估计移除老师后的胜率。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from metrics import paired_rows


def category(reason):
    if "ModelCallError" in reason:
        return "模型调用异常"
    if "matches=[]" in reason or "唯一合法候选" in reason:
        return "本体动作绑定"
    if "ImportFailure" in reason:
        return "状态导入或续接"
    if "选择屏" in reason:
        return "选择屏"
    return "其他转换或执行异常"


def analyze(metrics):
    rows = metrics["rows"]
    if len(rows) != 600 or not metrics["complete_600"]:
        raise ValueError("分析要求600局完整结算")
    pair = paired_rows(rows, "llm", "llm+rollout")
    if pair["pairs"] != 300:
        raise ValueError("分析要求两臂300个相同开局键")
    result = {"paired": pair, "arms": {}}
    for arm in ("llm", "llm+rollout"):
        selected = [row for row in rows if row["arm"] == arm]
        tagged = [row for row in selected if row["fallback_count"] > 0]
        totals = {
            "games": len(selected),
            "wins": sum(row["win"] for row in selected),
            "fallback_games": len(tagged),
            "fallback_game_wins": sum(row["win"] for row in tagged),
            "no_fallback_game_wins": sum(
                row["win"] for row in selected if not row["fallback_count"]
            ),
            "strategic_requests": sum(row["strategic_requests"] for row in selected),
            "combat_requests": sum(row["combat_model_requests"] for row in selected),
            "wall_seconds": sum(row["wall_seconds"] for row in selected),
            "returned_tokens": sum(
                row["usage"].get("total_tokens", 0) for row in selected
            ),
            "missing_combat_usage": sum(row["missing_usage"] for row in selected),
            "unmetered_fallback_battles": sum(
                len(row["unmetered_fallback_battles"]) for row in selected
            ),
            "pre_model_fallback_battles": sum(
                len(row.get("pre_model_fallback_battles", [])) for row in selected
            ),
            "fallback_categories": dict(
                Counter(
                    category(reason)
                    for row in selected
                    for reason in row["fallback_reasons"]
                )
            ),
        }
        totals["requests"] = totals["strategic_requests"] + totals["combat_requests"]
        result["arms"][arm] = totals
    return result


def markdown(result):
    arms = result["arms"]
    left, right = arms["llm"], arms["llm+rollout"]
    p = result["paired"]
    lines = [
        "## 基线结论与开销差距",
        "",
        f"完整配法胜局为llm {left['wins']}/300、llm+rollout {right['wins']}/300；同键仅左胜{p['left_only']}局、仅右胜{p['right_only']}局，精确McNemar p={p['exact_mcnemar_p']:.8g}。这是包含AlphaDefect整场接管的配法比较。",
        "",
        "|配法|有整场退回的局/全部局|这些局获胜/有退回的局|无整场退回的胜局/全部局|",
        "|---|---|---|---|",
    ]
    for arm, row in arms.items():
        lines.append(
            f"|{arm}|{row['fallback_games']}/300|{row['fallback_game_wins']}/{row['fallback_games']}|{row['no_fallback_game_wins']}/300|"
        )
    lines += [
        "",
        "退回发生与局面复杂度、流程长度有关，上表不能估计移除老师后的胜率；无整场退回也不排除局外自动动作。",
        "",
        "|配法|局外调用总数|战斗提议调用总数|每局已记录总调用|每局已返回token|每局实际经过秒数|",
        "|---|---|---|---|---|---|",
    ]
    for arm, row in arms.items():
        lines.append(
            f"|{arm}|{row['strategic_requests']:,}|{row['combat_requests']:,}|{row['requests'] / 300:,.1f}|{row['returned_tokens'] / 300:,.1f}|{row['wall_seconds'] / 300:,.1f}|"
        )
    lines += [
        "",
        f"两臂各300局，rollout/llm的已记录调用比{right['requests'] / left['requests']:.2f}、已返回token比{right['returned_tokens'] / left['returned_tokens']:.2f}、每局实际经过时间比{right['wall_seconds'] / left['wall_seconds']:.2f}。时间包含并发争用及宿主/推演耗时，未折算货币费用。",
        "",
        "|配法|状态导入或续接|本体动作绑定|选择屏|模型调用异常|其他转换或执行异常|",
        "|---|---|---|---|---|---|",
    ]
    labels = (
        "状态导入或续接",
        "本体动作绑定",
        "选择屏",
        "模型调用异常",
        "其他转换或执行异常",
    )
    for arm, row in arms.items():
        counts = row["fallback_categories"]
        lines.append(
            "|"
            + arm
            + "|"
            + "|".join(str(counts.get(label, 0)) for label in labels)
            + "|"
        )
    lines += [
        "",
        "原因表单位为转交整场的战斗，精确异常文本保留在后文；模型调用异常仅按已记录错误分类。",
    ]
    for arm, row in arms.items():
        lines.append(
            f"- {arm}：战斗调用usage缺失{row['missing_combat_usage']}次，无法确认开销的未记账退回{row['unmetered_fallback_battles']}场；另有{row['pre_model_fallback_battles']}场在模型客户端建立前初始化失败、未调用模型。调用与token为已记录量，缺失开销不补零。"
        )
    audit = result.get("api_failure_audit")
    if audit:
        seconds = audit["seconds"]
        lines += [
            "",
            f"连接失败审计：{audit['errors']}次记录均为APIConnectionError，耗时最小/中位/最大为{seconds['min']:.4f}/{seconds['median']:.4f}/{seconds['max']:.4f}秒；排除240秒调用超时。两服务日志未检出ERROR/Traceback；原客户端抹去底层cause，现有记录无法唯一定位连接建立或复用失败的原因。后续版本需只记录异常链类别及errno，再复现核验，禁止记录密钥或响应正文。证据：baseline-api-failure-audit.json。",
        ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--api-audit", type=Path)
    args = parser.parse_args()
    result = analyze(json.loads(args.metrics.read_text()))
    if args.api_audit:
        audit = json.loads(args.api_audit.read_text())
        result["api_failure_audit"] = {
            key: audit[key] for key in ("errors", "kinds", "seconds")
        }
    args.json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    args.markdown.write_text(markdown(result))


if __name__ == "__main__":
    main()
