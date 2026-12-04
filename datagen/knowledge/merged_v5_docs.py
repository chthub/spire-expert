"""merged_v5 的数据卡（``data/knowledge/v0/merged_v5/DATA_CARD.md``）与日志（``log/知识数据_merged_v5.md``），由 build_report 生成。"""

from __future__ import annotations

import json
from typing import Any

from datagen.knowledge.merged_v5 import FORMS, OUT, ROOT

Record = dict[str, Any]
NAMES = {
    "keyword_consequence_forms": "关键词后果：选择／是非／只写牌堆名（题库协议）",
    "turn_end_order": "回合结束结算顺序：扩题、按结局均衡、四种形式",
    "similar_pair": "相近牌辨析：两组训练局面×自然语言／带符号差值末行／JSON 对象／选择",
    "keywords_face": "关键词：完整牌面判断、逐词是非、选择",
    "upgrade_effect_json": "升级对比：JSON 作答（升级前、升级后两半）",
    "hp_bounds": "生命下限／上限：只答数值（JSON）",
    "desc_calc": "从牌面描述推导的计算题",
    "mechanism_causal": "机制因果推断（原因／区别／纠错）",
    "boss": "首领专题（含 JSON、选择、是非、数值作答协议）",
    "mad_science": "疯狂科学：打造时间事件选项→牌面变体",
    "patch_mechanics": "公告核对的27条机制理解题",
    "restored_after_patch": "补丁0002后重放放回的组合题",
}
FORM_ZH = {
    "natural": "自然语言",
    "choice": "选择",
    "yes_no": "是非",
    "number": "只答数值",
    "calc": "算式＋末行数值",
    "text": "JSON文字",
    "list": "JSON列表",
    "json_object": "JSON对象",
}


def _w(n: int) -> str:
    return f"{n / 10000:.1f}万"


def _form_rows(table: dict[str, dict[str, int]]) -> list[str]:
    head = "| 类别 | " + " | ".join(FORM_ZH[f] for f in FORMS) + " |"
    out = [head, "| --- |" + " ---: |" * len(FORMS)]
    for cat, c in table.items():
        out.append(f"| {cat} | " + " | ".join(str(c.get(f, "")) for f in FORMS) + " |")
    return out


def _samples(report: Record, key: str, n: int = 3) -> list[str]:
    out = []
    for q, a in report["samples"].get(key, [])[:n]:
        out.append(
            f"  - 问：{q.replace(chr(10), '⏎')[:260]}　答：{a.replace(chr(10), '⏎')[:200]}"
        )
    return out


def _exam_samples(report: Record, key: str, n: int = 3) -> list[str]:
    out = []
    for q, ch, a in report["exam_samples"].get(key, [])[:n]:
        opt = f"　选项：{json.dumps(ch, ensure_ascii=False)}" if ch else ""
        out.append(
            f"  - 题：{q.replace(chr(10), '⏎')[:240]}{opt}　金标：{json.dumps(a, ensure_ascii=False)}"
        )
    return out


def _single_form(report: Record) -> list[str]:
    v4, v5 = report["forms_v4"], report["forms"]["train"]
    out = []
    for cat, c in v4.items():
        if len(c) != 1:
            continue
        now = v5.get(cat)
        now_txt = (
            "、".join(f"{FORM_ZH[f]}{n}" for f, n in now.items()) if now else "已替换"
        )
        out.append(f"| {cat} | {FORM_ZH[next(iter(c))]} | {now_txt} |")
    return out


def body(report: Record) -> list[str]:
    a, ex, sc = report["added"], report["exam"], report["selfcheck"]
    rs, teo = report["restored"], report["turn_end_order"]
    lines = [
        "## 相对 merged_v4 的改动",
        "",
        "| 项 | 训练条数 | 其中题库作答协议 | token |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k, label in NAMES.items():
        v = a[k]
        lines.append(
            f"| {label} | {v['rows']} | {v['protocol_rows']} | {_w(v['tokens'])} |"
        )
    pr = report["protocol_rewrite"]
    rewritten = sum(v["rewritten"] for v in pr.values())
    lines += [
        "",
        f'- **题库作答协议改写**：各类别约三成训练问答改写成题库的作答指令与格式（题库 system 原句＋`{{"question":…}}` 题面＋`{{"答案":…}}`，计算题为算式＋末行数值，组合题为题面所列键的 JSON 对象，内嵌“A. …”选项的题改为 choices）；只改能取出可判分金标的条目，共改写 {rewritten} 条。英文问答同样改写（字段为 `answer`）。各类别的条数见 `build_report.json` 的 `protocol_rewrite`。',
        f"- **关键词后果**：沿用 merged_v4 的事实划分（训练 {report['keyword_consequence']['train_facts']} 个事实、题库 {report['keyword_consequence']['exam']} 道），每个训练事实补选择、只写牌堆名、是非三种题库协议形式；题库按事实轮换为选择 {report['keyword_consequence']['exam_forms'].get('choice', 0)}、是非 {report['keyword_consequence']['exam_forms'].get('yes_no', 0)}、只写牌堆名 {report['keyword_consequence']['exam_forms'].get('text', 0)} 道。",
        f"- **回合结束结算顺序**：局面网格扩到 {teo['facts']} 个（全部由引擎实际结束回合得到，与按顺序推算的结果不一致 {teo['engine_mismatch']} 个）；题库按结局各取 1/3 共 {teo['exam_items']} 道（获胜／死亡／继续各 {teo['exam_outcomes'].get('Victory', 0)}），训练 {teo['train_facts']} 个局面（{json.dumps(teo['train_outcomes'], ensure_ascii=False)}）×自然语言2问＋选择＋只写结局＋是非。第三轮“全选玩家死亡”：merged_v4 题库13题金标为获胜6／死亡5／继续2，训练只有自然语言作答；本版两侧形式与结局都均衡。",
        f"- **相近牌辨析**：每对牌两组训练局面，每组自然语言、带符号差值末行（与题库计算题同协议）、各自伤害的 JSON 对象、差值四选一；题库局面另取，形式轮换（{json.dumps(report['similar_pair']['exam_forms'], ensure_ascii=False)}）。",
        f"- **关键词**：题库按“有关键词／金标为无”分层：有 {report['keywords_exam']['has']} 道，“无”从 {report['keywords_exam']['none_before']} 道抽到 {report['keywords_exam']['none_kept']} 道。主配置摆动的原因：merged_v4 训练关键词问答“无”3244 条对“有”1016 条，组合题的手牌牌面文字反复给出“有关键词”的信号（{report['keyword_combo_signal']['combo_rows']} 条组合题里 {report['keyword_combo_signal']['with_keyword_text']} 条的牌面含“消耗。”“保留。”等关键词，共 {report['keyword_combo_signal']['occurrences']} 处），所以只有加组合题的配置稳定。本版在基础数据里补完整牌面判断（牌面末尾按游戏显示写出关键词）、逐个关键词是非与选择题。",
        "- **升级对比**：训练补题库同格式的 JSON 作答（每条都写升级前、升级后两半）；题库题面加“答案按“升级前：……升级后：……”的格式写在一个答案字段里，升级前、升级后两半都要写”。",
        "- **从牌面描述推导**：引擎计算题的训练事实各补一条“牌面原文→读出的数值→算式→结果”（X费牌不出，段数取决于题面没写的能量）；题库另出写明牌面的版本（`desc_given=true`）：留出牌的全部计算题＋其他牌固定抽150道。留出牌名单沿用 merged_v4（30张，`holdout_cards.json`）。",
        f"- **机制讲解**：merged_v4 的“已知结论…请说出对应情境”自由作答全部去掉，改为因果推断：给现象问原因 {report['mechanism_causal'].get('why', 0)}、两种情形问区别 {report['mechanism_causal'].get('contrast', 0)}、纠正错误说法 {report['mechanism_causal'].get('correct', 0)}（数值答案按引擎实证值改动一处作错误说法；是非答案只用以“吗？”结尾的是非问）。依据为断言原文（`full_mechanism/assertions.jsonl`），答案沿用已实证的正向问答。四选一保留。",
        "- **首领专题**：用 `boss_mechanics --out merged_v5_work/boss` 重跑（原生对局），题库金标改为可判分形式：一问多值改为题面写明键的 JSON 对象（如“格挡、每张打击伤害、掉血”）；“胜利／失败”“去哪个牌堆”“女王的招式顺序”等改为选择题；会／不会、能／不能改为布尔是非题（判分器把会／不会、能／不能视为是／否的等价词）；问英文招式名的题改为选择题；“None/4”是骑士夹具没打出重锤，改为只问消耗张数；题面只问能判分的内容。首领题维持 `boss_mechanic` 与 `handcrafted` 标签，`source_class=boss`。",
        f"- **疯狂科学**：打造时间事件先从武器／护具／装置里随机给两种牌型，再从该牌型的三个附加效果里随机给两个（武器＝削弱／暴力／扼杀，护具＝充能／智慧／混沌，装置＝专长／好奇／精进）。9个变体各在引擎里实际打出（另加力量、后续出牌的局面），与源码描述逐项一致；升级只多固有。训练 {report['mad_science']['train']} 条、题库 {report['mad_science']['exam']} 道。",
        f"- **公告机制理解题**：`log/官方公告核对_v0.111.1.md` 末尾27条全部出题，构建时在当前引擎上重跑对应实测（`log/公告核对_v0.111.1/sim_checks.py`），金标与实测一致才出（不一致 {len(report['patch_mechanics']['mismatch'])} 条）。每条拆成训练侧面与题库侧面（同一局面的不同事实或不同局面），训练 {report['patch_mechanics']['train']} 条、题库 {report['patch_mechanics']['exam']} 道。名称以游戏内中文为准（如独门技术、计划妥当、君王矿石、钻石头冠、烘焙手套、残酷、不安油灯、弱化之触、巨斧机器人）。",
        "- **英文**：纯英文问答进入全部默认清单；A/B 对照保留（A＝第一批中文＋首领，B＝A＋英文，与默认 base_only 相同）。`exam_en.jsonl` 每题补 `character`（缺省为 null）。",
        f"- **补丁0002后的往返失真**：重跑 `audit_roundtrip`，幻景、打碎、骸骨军团、同步、大限已至、蜃景、谋杀、黄金斧不再失真。此前去掉的这些牌的组合题 {rs['candidates']} 条（训练与题库）用各生成器自带的重放函数在当前引擎上重测：{json.dumps(rs['replayed'], ensure_ascii=False)}，一致的放回（训练 {rs['restored_qa']}、题库 {rs['restored_exam']}），不一致的继续排除（{json.dumps(rs['failed_reasons'], ensure_ascii=False)}）。谋杀的引擎计算题不放回：题面没给本场已抽牌数，伤害由夹具开局决定，题目欠定。仍失真：吞噬生命、夜魇、疯狂科学（导出不带变体）、飞溅、追踪之刃、紧追不放、毒性爆发，以及组装师、雾菇、直飞产卵虫、胧光怪（召唤物站位）、偷窃草蜢（偷走的牌）；含这些实体的组合题继续排除。`engine_verify.harness` 的建局与重建统一走 `safe_state_from_dict`，局面含失真实体就拒绝重建（`NeedsNativeFixture`）。",
        "- **从源头排除**：不再读 `merged_v4_exclusions.jsonl`，构建时按当前引擎状态判定：联机专属、状态重建失真（当前名单）、知识恶魔四张选项牌当普通牌出的题、把知识的诅咒写成固定瓦解的题、疯狂科学当固定牌出的题（本版按变体出题的除外）、领袖气质。异鸟宝宝（BYRDPIP）、建筑师（ARCHITECT）、佩尔的士兵（PAELS_LEGION）是宠物／结构体，生命9999是上游固定的占位值（`sts2-core/src/monsters.rs` 的 HpRoll 表），不是可打的敌人生命，生命类题去掉。",
        "- **标识符题**：源码标识符→中文名300题保留，`exam_skill=identifier`、`main_metric=false`，不进主指标。",
        "- **数据库修正**：火炬头聚合体冲撞（Tackle 2）18(22)、虱虫之祖蜷身成长A9为7、蜂群术士「蜜——蜂——！」A9起8段、知识恶魔四张选项牌：merged_v5 里涉及的数值都取自引擎实测（batch2 敌人与首领专题），基础批没有招式数值；文本中未发现旧值。",
        "",
        "去掉的条目：",
        "",
        "| 位置 | 原因 | 条数 |",
        "| --- | --- | ---: |",
    ]
    for d in report["drops"]:
        if d["count"]:
            lines.append(f"| {d['where']} | {d['reason']} | {d['count']} |")
    lines += [
        "",
        "## 规模",
        "",
        f"训练问答 {report['qa_rows']} 条（{_w(report['train_tokens_total'])} token，单条最长 {report['max_row_tokens']} token）；各类别：{json.dumps(report['qa_by_class'], ensure_ascii=False)}。题库 {ex['items']} 题，中途集 {ex['mid']} 题，英文题库 {ex['exam_en']} 题。",
        "",
        "| 清单 | 条数 | token | 加权token |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k, v in report["mixtures"].items():
        if (
            k.endswith(("qa_entity_code", "qa_entity_code_holdout_cards"))
            or "en_ab" in k
        ):
            st = v["stats"]
            lines.append(
                f"| {k} | {st['rows']} | {_w(st['tokens'])} | {_w(st['weighted_tokens'])} |"
            )
    lines += [
        "",
        "清单沿用 12 份结构（base_only／all_no_combo／all_balanced／all_full × 只用问答／问答＋实体源码／问答＋实体源码＋引擎代码）＋各自的 `_holdout_cards` 版本＋中英文 A/B，共26份。base_only 含 base、english、boss；all_no_combo 再加 structure、batch2、mechanism；all_balanced／all_full 含全部类别，all_balanced 组合题按 token 占四分之一加权。留出牌清单去掉这30张牌的应用、计算、后果、相近牌、组合与公告机制题（描述、属性问答与实体源码保留）。",
        "",
        "## 题库",
        "",
        f"- 按技能：{json.dumps(ex['by_skill'], ensure_ascii=False)}。",
        f"- 按作答形式：{json.dumps(ex['by_form'], ensure_ascii=False)}。",
        f"- 每题带 `source_class`、`exam_skill`、`form`、`template_seen`、`situation_in_train`、`holdout_card`（{ex['holdout_card']} 道）、`boss_mechanic`（{ex['boss']} 道）、`handcrafted`（{ex['handcrafted']} 道）、`language`、`main_metric`（false {ex['main_metric_false']} 道）。新增技能标签：`event_variant`（疯狂科学）、`patch_mechanic`（公告机制）、`identifier`。",
        f"- 中途集：merged_v4 中途集仍在题库里的题＋新题固定抽240道，共 {ex['mid']} 题。",
        "",
        "## 自检",
        "",
        f"- 训练与题库题面逐字重复（去格式指令后）：{sc['train_exam_verbatim']}；训练选择题与题库“题面＋选项集合”重复：{sc['choice_question_options_overlap']}。",
        f"- “事实×局面”重叠：{json.dumps(sc['fact_situation_overlap'], ensure_ascii=False) or 0}（逐类核对的题库题数：{json.dumps(sc['fact_situation_checked'], ensure_ascii=False)}）。单点记忆题考的是同一事实，只要求题面不重复。",
        "- 金标自评：按题面／system 要求的格式写出金标回复，用 `eval/knowledge_exam.py` 严格与宽松各评一遍："
        + "；".join(
            f"{k} {v['strict']}/{v['items']}（宽松 {v['loose']}，格式不一致 {v['format_mismatch_count']}）"
            for k, v in report["gold_self_eval"].items()
        )
        + "。",
        f"- 训练内部完全重复去掉 {report['duplicates_removed']} 条；新增条目与题库题面重复去掉 {sum(report['dropped_as_exam_overlap'].values())} 条。",
        "- 每项新增随机抽20条（`build_report.json` 的 `samples`／`exam_samples`）已通读并修掉：英文短答混入整句、内嵌选项的题改写后选项丢失、关键词后果改写后金标为引擎牌堆键、首领一问两项只给一个值、因果纠错题用了非是非问、X费牌推导题段数欠定。",
        "",
        "### 只有一种训练形式的类别（merged_v4）与本版",
        "",
        "| 类别 | merged_v4 | merged_v5 |",
        "| --- | --- | --- |",
        *_single_form(report),
        "",
        "仍只有一种形式的：计算类（application、common_rule、hp_change、upgrade，训练与题库同为“算式＋末行数值”）、introduction 与 hidden（题库无对应题）、英文的效果／介绍／生命区间等（英文题库只有选择与数值题）、首领的机制讲解与相互作用（没有可判分的短金标）。",
        "",
        "### 训练各类别的作答形式",
        "",
        *_form_rows(report["forms"]["train"]),
        "",
        "### 题库各类别的作答形式",
        "",
        *_form_rows(report["forms"]["exam"]),
        "",
        "## 已知不足",
        "",
        "- 机制因果推断题的“原因”直接取断言原文，同一断言的多问法答案措辞相近；“纠正”题只覆盖有数值或是非问的断言（"
        + str(report["mechanism_causal"].get("correct", 0))
        + " 条）。",
        "- 公告机制每条只有1—5个侧面，题库23道，题量小，只作分项观察。",
        "- 首领题库有3道题面或选项用到数据库里没有中文名的招式（Slash2、Enrage），按游戏显示写英文。",
        "- 组合题重放不一致的条目只去掉、未用新答案重新生成；这些题原标签与补丁后引擎不同，原因未逐条分析。",
        "- 谋杀的引擎计算题与 X 费牌的计算题题面欠定（本场抽牌数、能量），沿用旧题库的未作修订。",
        "- 疯狂科学的事件流程（两选一的牌型与附加效果）按上游源码写，没有在整局里实际触发事件；各变体的打出效果都是引擎实测。",
    ]
    return lines


def samples_block(report: Record) -> list[str]:
    lines = ["## 样例（各3条原文）", ""]
    for k, label in NAMES.items():
        lines.append(f"- {label}")
        lines += _samples(report, k)
    lines.append("- 题库作答协议改写")
    lines += _samples(report, "protocol_rewrite")
    lines.append("")
    lines.append("题库新题：")
    lines.append("")
    for k in (
        "keyword_consequence",
        "turn_end_order",
        "similar_pair",
        "desc_calc",
        "boss",
        "mad_science",
        "patch_mechanics",
        "restored",
    ):
        lines.append(f"- {k}")
        lines += _exam_samples(report, k)
    return lines


def write(report: Record) -> None:
    head = [
        "# 知识数据 merged_v5",
        "",
        "按第三轮训练结果补齐作答形式（同一事实多种问法与作答：自然语言、选择／是非、只答数值、JSON），修题库与首领手工题，并入首领专题、英文问答、疯狂科学与公告机制题，补丁0002后重放放回组合题。数据在 `data/knowledge/v0/merged_v5/`（不入 Git），重建：`uv run python -m datagen.knowledge.merged_v5 --force`（引擎中间结果在 `data/knowledge/v0/merged_v5_work/`，`--reuse-work` 复用）。merged_v3、merged_v3_1、merged_v4、merged_v4_exclusions.jsonl、merged_v5_boss 未改动。",
        "",
    ]
    card = head + body(report) + [""] + samples_block(report)
    (OUT / "DATA_CARD.md").write_text(
        "\n".join(card).replace(
            "# 知识数据 merged_v5", "# 知识数据 merged_v5 数据卡", 1
        )
        + "\n"
    )
    (ROOT / "log/知识数据_merged_v5.md").write_text("\n".join(card) + "\n")
