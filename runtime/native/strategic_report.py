"""本轮来源150局的覆盖、同局面对拍、样例与完整浏览。"""

from __future__ import annotations

import gzip
import html
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

W = Path(__file__).resolve().parents[1]
B = Path(os.environ.get("AD_STRATEGIC_BASE", str(W / "out/strategic-pages/revision3")))
NAMES = {
    "ANCIENT": "先古",
    "MAP": "地图",
    "REWARDS": "逐项奖励",
    "CARD_REWARD": "选牌奖励",
    "EVENT": "事件",
    "UPGRADE": "升级",
    "REST_SITE": "篝火",
    "SHOP": "商店",
    "ENCHANT": "附魔",
    "TRANSFORM": "变化",
    "REMOVE": "移除",
    "CARD_SELECT": "其他选牌",
    "DISCARD_POTION": "主动弃瓶",
    "OUTSIDE_POTION": "战外用药",
    "TREASURE": "宝箱",
    "MINIGAME": "水晶球",
    "BUNDLE": "牌包",
    "GENERATED_CARD_CHOICE": "生成牌选择",
}


def load(path):
    return json.loads(path.read_text())


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def stream(game):
    with gzip.open(B / "rendered" / game["key"] / "pages.jsonl.gz", "rt") as source:
        yield from map(json.loads, source)


def sample_md(frame):
    groups = [
        {
            key: action[key]
            for key in (
                "number",
                "text",
                "action",
                "native_indices",
                "target_deck_indices",
                "native_probability",
                "mapped",
                "reason",
                "conditional_probability",
                "joint_probability",
            )
            if key in action
        }
        for action in frame["actions"]
    ]
    diagnostic = {
        "执行者": frame["actor"],
        "原生步": frame["step"],
        "原生选择下标": frame["native_action"],
        "实际选择": frame["selected"],
        "仅查询": frame.get("query_only", False),
        "原生后续步": frame.get("native_continuation_step"),
        "页面动作与引用": groups,
        "全部原生候选": frame["native_choices"],
        "全部候选概率": frame["probabilities"],
        "价值头": frame["value"],
    }
    return (
        f"# {NAMES.get(frame['category'], frame['category'])} · {frame['key']} · 步{frame['step']}\n\n## 模型公开输入\n\n```text\n{frame['text'].rstrip()}\n```\n\n## 诊断（不属于模型输入）\n\n同一原生选择组展开的目标共享组概率，不能把这些数再次相加。只有实际进入目标页时才记录条件概率和联合概率。\n\n```json\n"
        + json.dumps(diagnostic, ensure_ascii=False, indent=2)
        + "\n```\n"
    )


def full_browser(game):
    key = game["key"]
    rows = list(stream(game))
    title = f"{key}：{'胜利' if game['result']['win'] else '阵亡'}；原生终层{game['result']['floor']}"
    body = [
        "<!doctype html><meta charset='utf-8'><title>"
        + html.escape(title)
        + "</title>",
        "<style>body{max-width:1100px;margin:24px auto;font:16px sans-serif}pre{white-space:pre-wrap;background:#f5f5f5;padding:16px}article{border-top:2px solid #aaa;margin-top:24px}</style>",
        "<h1>"
        + html.escape(title)
        + "</h1><p>执行者：AlphaDefect。公开输入与概率、价值分开。保留原生全时间线；已合并的后续页明确标记。</p>",
    ]
    md = ["# " + title, ""]
    for frame in rows:
        heading = f"原生步{frame['step']}" + (
            "（已合并到上步的原生后续页）" if frame.get("merged_into_previous") else ""
        )
        text = frame.get("text") or "渲染失败：" + frame["reason"]
        chosen = json.dumps(
            frame.get("selected") or {"query_only": frame.get("query_only", False)},
            ensure_ascii=False,
        )
        body += [
            "<article><h2>"
            + html.escape(heading)
            + "</h2><pre>"
            + html.escape(text)
            + "</pre><p>实际动作："
            + html.escape(chosen)
            + "</p><details><summary>完整候选、概率与价值（诊断）</summary><pre>"
            + html.escape(
                json.dumps(
                    {
                        key: frame[key]
                        for key in (
                            "native_choices",
                            "probabilities",
                            "value",
                            "actions",
                        )
                        if key in frame
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            + "</pre></details></article>"
        ]
        md += [
            "## " + heading,
            "",
            "```text",
            text.rstrip(),
            "```",
            "",
            "实际动作：`" + chosen + "`",
            "",
        ]
    directory = B / "samples/full-games"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{key}.html").write_text("\n".join(body))
    (directory / f"{key}.md").write_text("\n".join(md))
    return {
        "key": key,
        "pages": len(rows),
        "rendered": sum(row["rendered"] for row in rows),
        "html": str((directory / f"{key}.html").relative_to(W)),
    }


def main():
    panel = load(B / "source150-render-audit.json")
    games = panel["games"]
    totals = {
        field: Counter()
        for field in (
            "counts",
            "rendered",
            "mapped",
            "candidates",
            "candidate_mapped",
            "failures",
        )
    }
    for game in games:
        for field, counts in totals.items():
            counts.update(game[field])
    samples = defaultdict(list)
    event_samples = {}
    events = defaultdict(Counter)
    privacy = []
    probability_error = 0.0
    frames = 0
    merged = queries = 0
    forbidden = {
        "rng",
        "rng_cursor",
        "rng_index",
        "random_state",
        "run_save",
        "tok_priv",
        "probabilities",
        "value",
    }

    def scan_private(obj, path):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key.lower() in forbidden:
                    privacy.append(path + "/" + key)
                scan_private(value, path + "/" + key)
        elif isinstance(obj, list):
            for index, value in enumerate(obj):
                scan_private(value, path + "/" + str(index))

    for game in games:
        for frame in stream(game):
            frames += 1
            probs = frame["probabilities"]
            assert len(probs) == len(frame["native_choices"]) and all(
                math.isfinite(p) and 0 <= p <= 1 for p in probs
            )
            probability_error = max(probability_error, abs(sum(probs) - 1))
            merged += bool(frame.get("merged_into_previous"))
            queries += bool(frame.get("query_only"))
            if not frame["rendered"]:
                continue
            scan_private(frame["snapshot"], game["key"] + "/" + str(frame["step"]))
            category = frame["category"]
            if len(samples[category]) < 3:
                samples[category].append(frame)
            if category in {"EVENT", "ANCIENT"}:
                match = re.search(r"当前决策: 事件：([^\n]+)", frame["text"])
                if match:
                    name = match[1]
                    events[name]["rendered"] += 1
                    if category == "EVENT" and "当前房间: 先古(" not in frame["text"]:
                        event_samples.setdefault(name, frame)
    extra_games = (
        load(B / "extra-samples-summary.json")["games"]
        if (B / "extra-samples-summary.json").exists()
        else []
    )
    for game in extra_games:
        for frame in stream(game):
            if (
                frame["rendered"]
                and frame["category"] == "BUNDLE"
                and len(samples["BUNDLE"]) < 3
            ):
                scan_private(frame["snapshot"], game["key"] + "/" + str(frame["step"]))
                samples["BUNDLE"].append(frame)
    samples_dir = B / "samples"
    samples_dir.mkdir(exist_ok=True)
    sample_index = {}
    for category, examples in sorted(samples.items()):
        paths = []
        for i, frame in enumerate(examples, 1):
            path = samples_dir / f"{category.lower()}-{i}.md"
            path.write_text(sample_md(frame))
            paths.append(str(path.relative_to(W)))
        sample_index[category] = paths
    event_index = {}
    for i, (name, frame) in enumerate(list(event_samples.items())[:10], 1):
        path = samples_dir / f"event-distinct-{i}.md"
        path.write_text(sample_md(frame))
        event_index[name] = str(path.relative_to(W))
    dump(
        B / "sample-audit.json",
        {"categories": sample_index, "distinct_events": event_index},
    )
    by_key = {game["key"]: game for game in games}
    browsers = [
        full_browser(by_key[key])
        for key in ("source-DEFECT-NXRL8TYB3Z", "source-SILENT-VW9W4MSPL9")
    ]
    initial = load(B / "parity30-summary.json")["rows"]
    mid = load(B / "mid150/audit.json")
    selection = load(B / "mid150/selection-plan.json")
    language = load(B / "language-audit.json")
    initial_ok = sum(row["same_scene"] and row["text_equal"] for row in initial)
    mid_ok = sum(row["status"] == "equal" for row in mid)
    excluded = Counter(row["reason"] for row in selection["excluded"])
    roles = {
        role: Counter(row["status"] for row in mid if row["character"] == role)
        for role in ("DEFECT", "REGENT", "SILENT")
    }
    render_failures = {
        key: value
        for key, value in totals["failures"].items()
        if key.startswith("渲染:")
    }
    checks = {
        "source150": len(games) == 150,
        "all_frames_rendered": sum(totals["rendered"].values()) == frames
        and not render_failures,
        "initial30": len(initial) == initial_ok == 30,
        "mid150": len(mid) == mid_ok == 150
        and all(counts["equal"] == 50 for counts in roles.values()),
        "language": language["pages_with_unexplained_ascii"] == 0,
        "candidate_mapping": all(
            totals["candidate_mapped"][category] == count
            for category, count in totals["candidates"].items()
            if category != "MINIGAME"
        ),
        "samples": all(len(paths) >= 3 for paths in sample_index.values()),
        "events10": len(event_index) == 10,
        "two_full_games": all(item["rendered"] == item["pages"] for item in browsers),
        "probabilities": probability_error < 1e-5,
        "privacy": not privacy,
    }
    audit = {
        "complete": all(checks.values()),
        "checks": checks,
        "frames": frames,
        "totals": totals,
        "initial_equal": initial_ok,
        "mid_equal": mid_ok,
        "mid_roles": roles,
        "unimportable_encountered": excluded,
        "events": events,
        "sample_index": sample_index,
        "extra_sample_games": [game["key"] for game in extra_games],
        "event_index": event_index,
        "browsers": browsers,
        "max_probability_sum_error": probability_error,
        "private_snapshot_keys": privacy,
        "merged_continuations": merged,
        "query_round_trips": queries,
        "training_allowed": False,
    }
    dump(B / "completion-audit.json", audit)
    lines = [
        "# 原生战略页：返工版",
        "",
        "本版以原150个来源对局计覆盖；另用v5重跑两个旧种子只补牌包样例，并扫描同目录全部冒烟及额外页面。这两局不计入150局覆盖和中段对拍分母；其余旧版低阶与产能对局未纳入本版验收，全部数据均未入训。",
        "",
        f"来源 {len(games)}/150 局；公开页面 {sum(totals['rendered'].values())}/{frames}；初始同局面 {initial_ok}/30 逐字一致；中段 {mid_ok}/{len(mid)} 逐字一致（三角色各50）。",
        "",
        "## 实现与边界",
        "",
        "复用 `ObservationBuilder`、`compact_snapshot`、`format_compact_text`。公开输入使用官方中文；当前事件完整 DynamicVars、对象变量和后续页面来自原生宿主 release/v5（schema native-strategic-v4）。概率与价值仅保留在诊断区。",
        "",
        "中段在进房前存原生 run save，独立建立 Rust RunManager，恢复入场后用当前公开快照覆盖房间中已发生的变化，再由 Rust 打开真实菜单并独立渲染；没有完整恢复原生存档的随机流、事件会话及全部实例状态。无法恢复的页面按能力列在下表，不计入150个可比样例；这是抽样期间遇到的记录数，非全库比例。",
        "",
        "| 无法导入原因 | 记录数 |",
        "|---|---:|",
    ]
    lines += [f"| {reason} | {count} |" for reason, count in excluded.items()]
    lines += [
        "",
        "逐例双方原文与 diff：[`scene-texts.tar.gz`](out/strategic-pages/revision3/mid150/scene-texts.tar.gz)；抽样顺序、类别配额及排除记录见 [`selection-plan.json`](out/strategic-pages/revision3/mid150/selection-plan.json)。地图11、选牌奖励10、商店5、篝火5、升级5、移除3、变化4、附魔4、事件3，每角色50例；排序不使用文本是否相等。",
        "",
        "## 页面覆盖",
        "",
        "各格均为成功数/该类总数；水晶球保留可渲染、不可映射。",
        "",
        "| 类别 | 渲染/页面 | 实际选择映射/页面 | 原生候选映射/候选 |",
        "|---|---:|---:|---:|",
    ]
    for category, total in sorted(totals["counts"].items()):
        lines.append(
            f"| {NAMES.get(category, category)} | {totals['rendered'][category]}/{total} | {totals['mapped'][category]}/{total} | {totals['candidate_mapped'][category]}/{totals['candidates'][category]} |"
        )
    lines += [
        "",
        "商店移除和篝火锻造展开为完整目标动作；依据原生资格和完整公开牌面归组，保留根牌组编号及所有原生引用。只对实际进入的后续目标页记录条件概率；取消记为查询往返。重抽与取消使用 `sim/actions.py` 动作名称。本轮核对动作语义和原生引用，未对全部候选执行 Rust 动作回归。",
        "",
        "## 中文、变量与失败",
        "",
        f"ASCII逐页扫描：{language['pages']}页，未解释 {language['pages_with_unexplained_ascii']}页；官方名称中的 AI/V/X 和牌面数学变量X逐页记录原因，见 [`language-audit.json`](out/strategic-pages/revision3/language-audit.json)。",
        "",
        f"渲染失败合计 {sum(render_failures.values())} 次。按事件名汇总如下（后续页计入同名事件；未成功渲染时不得以0变量补齐）：",
        "",
        "| 事件 | 渲染页 | 失败页 |",
        "|---|---:|---:|",
    ]
    lines += [
        f"| {name} | {counts['rendered']} | {counts['failed']} |"
        for name, counts in sorted(events.items())
    ]
    lines += ["", "## 样例与完整浏览", ""]
    for category, paths in sorted(sample_index.items()):
        lines.append(
            f"- {NAMES.get(category, category)}："
            + "、".join(f"[例{i}]({path})" for i, path in enumerate(paths, 1))
        )
    lines += [
        "",
        "十个不同事件："
        + "、".join(f"[{name}]({path})" for name, path in event_index.items()),
        "",
    ]
    lines += [
        f"- [{item['key']}]({item['html']})：{item['rendered']}/{item['pages']}页。"
        for item in browsers
    ]
    lines += [
        "",
        "## 审计",
        "",
        f"完整softmax概率和最大误差 {probability_error:.12g}；公开快照禁入键 {len(privacy)} 个。保留原始采集、宿主源码/DLL哈希、独立Rust构建与补丁；未改正式战斗核心、系统Rust或冻结Rust，未commit/push。",
        "",
        "最终机器验收：[`completion-audit.json`](out/strategic-pages/revision3/completion-audit.json)。旧版同名审计不作为本轮证明。",
        "",
    ]
    (W / "STRATEGIC_PAGES.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {"complete": audit["complete"], "checks": checks, "frames": frames},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
