"""600局完成后生成交付报告；只用原300键的配对对照。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

CHARACTERS = {
    "DEFECT": "故障机器人",
    "IRONCLAD": "铁甲战士",
    "NECROBINDER": "亡灵契约师",
    "REGENT": "储君",
    "SILENT": "静默猎手",
}
ROOMS = {"Monster": "普通", "Elite": "精英", "Boss": "首领", "Event": "事件"}


def rate(w, n):
    return f"{w}/{n}（{w / n:.1%}）" if n else "待跑（0局）"


def avg(values):
    return sum(values) / len(values) if values else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--analysis", type=Path, help="同一600局生成的开销与接管关联说明")
    a = p.parse_args()
    m = json.loads(a.metrics.read_text())
    refs = json.loads(a.references.read_text())
    audit_record = json.loads(a.audit.read_text())
    audit = audit_record.get("counts", audit_record)
    if audit.get("pages") != 300 or audit.get("result_compared") != 300:
        raise RuntimeError("300点页面和结果段审计未齐，不发布终版")
    rows = m["rows"]
    s = m["summary"]
    arms = ("llm", "llm+rollout")
    if len(rows) != 600:
        raise RuntimeError(f"还未收齐600局，目前{len(rows)}局，不发布终版")
    expected = {record["job"]["key"] for record in refs}
    if len(refs) != 300 or len(expected) != 300:
        raise RuntimeError("历史对照必须是原300个唯一开局")
    for arm in arms:
        selected = [record for record in rows if record["arm"] == arm]
        if (
            len(selected) != 300
            or {record["job"]["key"] for record in selected} != expected
        ):
            raise RuntimeError("评测键不完整或重复：" + arm)
    lines = [
        f"回合页：{audit['page_equal']}/{audit['pages']}完全相等；工具结果段{audit['result_equal']}/{audit['pages']}完全相等，其余逐项列出。",
        "战斗退回："
        + "；".join(
            f"{arm} {rate(s[arm]['fallback'], s[arm]['combat_count'])}" for arm in arms
        )
        + "。",
    ]
    wins = []
    for arm in ("alphadefect", *arms):
        cells = []
        for level in (0, 5, 10):
            selected = [
                r
                for r in (refs if arm == "alphadefect" else rows)
                if r["job"]["ascension"] == level
                and (arm == "alphadefect" or r["arm"] == arm)
            ]
            cells.append(
                f"A{level} {rate(sum(r[arm]['win'] if arm == 'alphadefect' else r['win'] for r in selected), len(selected))}"
            )
        wins.append(arm + "：" + "、".join(cells))
    lines += [
        "胜率：" + "；".join(wins) + "。",
        "每局开销："
        + "；".join(
            f"{arm} 已记录{avg([r['strategic_requests'] + r['combat_model_requests'] for r in rows if r['arm'] == arm]):.1f}次模型调用、{avg([r['usage'].get('total_tokens', 0) for r in rows if r['arm'] == arm]):,.0f}个已返回token、{avg([r['wall_seconds'] for r in rows if r['arm'] == arm]):.1f}秒"
            for arm in arms
        )
        + "。",
        "",
        "# 原生宿主模型战斗对照",
        "",
        "包括原第一轮300开局的两种模型战斗配法，以及相同键的V2局外模型＋AlphaDefect、teacher历史对照；不纳入V2后来增加的另外300开局。失败局保留并计入分母，开发预检不纳入正式胜率。",
        "",
        "同一100开局/进阶的AlphaDefect对照是A0 92/100、A5 91/100、A10 51/100；公开引用的更大集合结果与本表开局集合不同，配对统计只用这里的原300个开局。",
        "",
        "本页交付LV2基线；LV2b本体直接渲染、原生NOSL推演及后续复测尚未验收，整个任务仍未完成。",
        "",
        "## 角色与进阶",
        "",
        "|战斗配法|角色|进阶|胜/局|Wilson 95%区间|",
        "|---|---|---|---|---|",
    ]
    if a.analysis:
        position = lines.index("## 角色与进阶")
        lines[position:position] = a.analysis.read_text().splitlines() + [""]
    from metrics import wilson

    for arm in arms:
        for role in sorted({r["job"]["character"] for r in rows}):
            for level in (0, 5, 10):
                selected = [
                    r
                    for r in rows
                    if r["arm"] == arm
                    and r["job"]["character"] == role
                    and r["job"]["ascension"] == level
                ]
                w = sum(r["win"] for r in selected)
                ci = wilson(w, len(selected))
                interval = f"{ci[0]:.1%}–{ci[1]:.1%}" if ci else "待跑"
                lines.append(
                    f"|{arm}|{CHARACTERS[role]}|A{level}|{rate(w, len(selected))}|{interval}|"
                )
    lines += [
        "",
        "## 同键配对",
        "",
        "|比较|左胜右负|左负右胜|精确McNemar p|",
        "|---|---|---|---|",
    ]
    for key, value in m["paired"].items():
        lines.append(
            f"|{key}|{value['left_only']}|{value['right_only']}|{value['exact_mcnemar_p']:.6g}|"
        )
    lines += [
        "",
        "预登记判断阈值p<0.01；teacher与AlphaDefect对照是原生历史执行结果，不能把双方不同进场状态的战斗逐场当作同一入场配对。",
        "",
        "## 终层与开销",
        "",
    ]
    for arm in arms:
        selected = [r for r in rows if r["arm"] == arm]
        floors = [r["floor"] for r in selected if r["floor"] is not None]
        failed = [r for r in selected if not r["complete"]]
        unknown = sum(r["missing_usage"] for r in selected)
        partial = sum(len(r["unmetered_fallback_battles"]) for r in selected)
        pre_model = sum(len(r.get("pre_model_fallback_battles", [])) for r in selected)
        lines.append(
            f"- {arm}：终层分布{dict(sorted(Counter(floors).items()))}；完整结算{sum(r['complete'] for r in selected)}/{len(selected)}局；失败{len(failed)}/{len(selected)}局。"
        )
        lines.append(
            f"- {arm}：服务端usage完全缺失{unknown}次；无法确认调用开销的未记账退回{partial}场，另有{pre_model}场在建立模型客户端前因状态初始化失败退出、未调用模型。token按已返回usage相加，未把缺失值写为0；已禁用thinking，服务端未给出的reasoning字段仍单列未知。"
        )
    lines += [
        "",
        "## 战斗结算",
        "",
        "分母为实际收到outcome的战斗；战损为入场HP减离场HP，包含战内回复，允许负数。主动用药只数宿主实际执行的“用 …”动作，弃瓶与自动触发不计入。",
        "",
        "|配法|幕/房型|战斗胜/场|平均净战损|主动喝药瓶数|入场药栏瓶数分布|",
        "|---|---|---|---|---|---|",
    ]
    for arm in arms:
        for key, value in sorted(s[arm]["battle_groups"].items()):
            act, room = key.split("/", 1)
            label = f"第{act}幕/{ROOMS.get(room, room)}"
            lines.append(
                f"|{arm}|{label}|{rate(value['wins'], value['n'])}|{value['mean_hp_loss']:.2f}|{value['active_potions']}|{dict(sorted(Counter(v for v in value['entry_potions'] if v is not None).items()))}|"
            )
    lines += ["", "## 战斗退回与失败局", ""]
    for arm in arms:
        lines.append(f"### {arm}")
        for reason, n in sorted(
            s[arm]["fallback_reasons"].items(), key=lambda item: -item[1]
        ):
            lines.append(f"- {n}场：`{reason}`")
        for row in rows:
            if row["arm"] == arm and not row["complete"]:
                lines.append(f"- 失败局`{row['key']}`：`{row['failure']}`")
    lines += [
        "",
        "## 300点文本审计与状态恢复限制",
        "",
        "五角色×三幕×普通/精英/首领45组合全部覆盖。完整逐项表见`out/native-combat/audit-notes/differences.md`及JSON，所选各组合点数见`coverage.json`；不把候选池点数作为审计分母。",
        "",
        "页面完全相等表示相同导入态经同一份training-27b渲染代码所得文字一致。导入到Rust的实例状态有已知缺口，不能据页面相等认定无损：回响形态在14个点出现额外重放；超质量体在1个点固定目标伤害12对7；2个倾泻点因诚实未知牌序而自动打出不同牌。79个手牌差异点同时涉及未知牌序/候选和净变化计数，未一概标为规则相同。其余106个点缺少中间触发、次数或来源。",
        "",
        "本体事件缺失时只按公开状态净差转成训练渲染器的事件字典；不伪造球触发、重复次数、顺序或来源。Rust状态导出还会漏掉部分敌方次要意图图标，状态牌命名存在规范化别名；这些均保留为已知限制。",
        "",
        "## 执行与诚实性",
        "",
        "- C#宿主提交所有真实动作；Rust只供渲染、合法引用绑定和诚实推演，搜索结果不回写本体。",
        "- 工具注册表、页面及批量停点沿用training-27b；局外system固定两行，局内用原训练system。",
        "- 每个玩家回合一段对话，连续6次非法或一回合30次请求触发强制结束；先处理合法待选。转换、恢复或绑定失败则余下整场退回AlphaDefect。",
        "- llm为temperature=0；llm+rollout为8个temperature=0.7/top_p=0.95提议，每个4个beliefdraw世界；沿用R贪心叶策略和现有终局估值，按四世界平均字典序得分选招。所有8个提议的调用/usage均计入。",
        "- 私有随机流仅在宿主已经提交动作后的选择恢复诊断使用；模型与搜索不读未来牌序。",
        "- 27个CPU协议/桥接/统计/修复/调度/报告/纯排版与补充分析测试通过（tests-baseline-report-v2.log）；本地镜像530/530个Python源文件与training-27b字节一致，证据source-manifest.json。原生直接模型预检和rollout预检各1/1局胜，均为开发检查，不进入正式结果。",
        "",
    ]
    a.out.write_text("\n".join(lines) + "\n")
    print(a.out)


if __name__ == "__main__":
    main()
