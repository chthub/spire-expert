"""由 build_report／selfcheck／通用规则审计生成数据卡与给人读的摘要。

数字全部从落盘 JSON 读取，避免手抄；随机样例按固定种子从训练问答中各类抽 4 条原文。
"""

from __future__ import annotations

import json
import random
from typing import Any

from datagen.knowledge.merged_v3.sources import CLASS_ZH, DATA, ROOT, read_jsonl

Record = dict[str, Any]
OUT = DATA / "merged_v3"
LOG = ROOT / "log/知识数据_merged_v3.md"
SAMPLE_SEED = 20261119
GROUPS = {
    "第一批": ("base",),
    "结构": ("structure",),
    "第二批": ("batch2",),
    "机制": ("mechanism",),
    "组合": ("combo_l1", "combo_l2", "combo_l3", "combo_l4"),
}
SKILL_ZH = {
    "recall": "单点记忆",
    "yes_no": "是非",
    "calc_simple": "简单计算（1—2步）",
    "calc_multi": "多步计算",
    "combo_l1": "组合第1层",
    "combo_l2": "组合第2层",
    "combo_l3": "组合第3层",
    "combo_l4": "组合第4层",
}
VERDICT_ZH = {
    "pass": "通过",
    "partial": "部分核对",
    "fail": "不符（已剔除）",
    "unverifiable": "无法核对",
}
KIND_ZH = {
    "attack": "伤害",  # 术语扫描：非名称
    "block": "格挡",
    "power_gain": "状态层数",
    "energy": "剩余能量",
    "monster_attack": "敌人首回合攻击",
}


def _load(name: str) -> Record:
    return json.loads((OUT / name).read_text())


def _w(n: float) -> str:
    return f"{n / 10000:.1f}万" if n >= 10000 else str(round(n))


def _samples() -> list[tuple[str, Record]]:
    """每类4条；组合题四层各2条。"""
    rng = random.Random(SAMPLE_SEED)
    buckets: dict[str, list[Record]] = {}
    for row in read_jsonl(OUT / "qa.jsonl"):
        cls = row["metadata"]["source_class"]
        key = (
            f"组合第{cls[-1]}层"
            if cls.startswith("combo_")
            else next(g for g, cs in GROUPS.items() if cls in cs)
        )
        buckets.setdefault(key, []).append(row)
    out = []
    for key in (
        "第一批",
        "结构",
        "第二批",
        "机制",
        "组合第1层",
        "组合第2层",
        "组合第3层",
        "组合第4层",
    ):
        n = 2 if key.startswith("组合") else 4
        out += [(key, r) for r in rng.sample(buckets[key], n)]
    return out


def _one_line(text: str) -> str:
    return text.replace("\n", "⏎")


def tables(report: Record) -> Record:
    train = report["train"]
    qa_tokens = train["tokens_by_file_class"]["qa.jsonl"]
    doc_tokens = train["tokens_by_file_class"]["entity_documents.jsonl"]
    rows = []
    for cls, zh in CLASS_ZH.items():
        rows.append(
            f"| {zh} | {train['qa_by_class'].get(cls, 0)} | {_w(qa_tokens.get(cls, 0))} | "
            f"{train['entity_documents_by_class'].get(cls, 0)} | {_w(doc_tokens.get(cls, 0))} |"
        )
    rows.append(
        f"| 公共引擎文档（第一批） | — | — | {train['engine_documents']} | "
        f"{_w(train['tokens_by_file_class']['engine_documents.jsonl'].get('base', 0))} |"
    )
    mixtures = []
    for name, m in report["mixtures"].items():
        stats = m["stats"]
        share = {
            "第一批": 0.0,
            "结构": 0.0,
            "第二批": 0.0,
            "机制": 0.0,
            "组合": 0.0,
        }
        for cls, v in stats["by_class"].items():
            group = next(g for g, cs in GROUPS.items() if cls in cs)
            share[group] += v["weighted_token_share"]
        combo_w = m["class_weights"].get("combo_l1")
        mixtures.append(
            f"| {name} | {stats['rows']} | {_w(stats['tokens'])} | {_w(stats['weighted_tokens'])} | "
            f"{'—' if combo_w is None else combo_w} | "
            + " / ".join(f"{share[g] * 100:.1f}%" for g in GROUPS)
            + " |"
        )
    return {"train": rows, "mixtures": mixtures}


def data_card() -> str:
    report = _load("build_report.json")
    check = _load("selfcheck.json")
    rules = _load("general_rules_audit.json")
    coverage = json.loads((OUT / "calc/coverage.json").read_text())
    mid = _load("mid_exam_manifest.json")
    t = tables(report)
    e = report["exam"]
    calc = report["calc"]
    lines = [
        "# 知识数据 merged_v3 数据卡",
        "",
        "五类原生知识（第一批基础、结构、第二批、机制讲解、组合题）合并为一份可训练数据；第一批计算题按已定标准铺到全部可执行实体，闭卷题库清理并统一协议。版本 v0.111.0；只读 `full_v2/`、`full_structure/`、`full_batch2_v2/`、`full_mechanism/engine_verification/trainable_*`、`full_combo/train_selected/`，原目录未改。",
        "",
        "## 文件",
        "",
        "| 文件 | 内容 |",
        "| --- | --- |",
        "| `qa.jsonl` | 全部训练问答：`prompt`（system＋user）／`completion`（assistant），`completion_only` |",
        "| `entity_documents.jsonl` | 实体源码文档（第一批）、结构规则原文、第二批实体文档，`full_text` |",
        "| `engine_documents.jsonl` | 公共引擎源码文档，`full_text` |",
        "| `config_manifests.json` | 训练器兼容的全量三配置（qa_only／qa_entity_code／qa_entity_engine_code），含 qa canonical SHA |",
        "| `mixtures/*.json` | 4种混合×3种源码组合＝12份清单：按类别列样本 id 与采样权重，不复制数据 |",
        "| `exam.jsonl`／`mid_exam.jsonl` | 闭卷全库／中途评测集（3000题）；`mid_exam_manifest.json` 记分层与 SHA |",
        "| `round1_mid_exam.jsonl` | 第一轮2000题中途集逐字节副本，供历史对比 |",
        "| `calc/` | 计算题实体拟合与覆盖；`general_rules_audit.json` 通用规则核对；`selfcheck.json` 自检；`build_report.json` 全部统计 |",
        "",
        "每条训练行 `metadata.source_class` 标来源类别：base／structure／batch2／mechanism／combo_l1—combo_l4；`metadata.origin` 标原文件。元数据不进入模型。",
        "",
        "## 训练集规模",
        "",
        "token 为本地 Qwen3-4B tokenizer：问答按完整聊天模板（system／user／assistant 与结束标记），文档为正文＋EOS。",
        "",
        "| 类别 | 问答条数 | 问答 token | 文档篇数 | 文档 token |",
        "| --- | ---: | ---: | ---: | ---: |",
        *t["train"],
        "",
        f"单条最长 {report['train']['max_tokens']} token（训练上限 8192）。",
        "",
        "## 第一批计算题（新生成）",
        "",
        f"新训练问答 {calc['train_qa']} 条、闭卷 {calc['exam']} 题；旧形态“升级差／生命差为0”训练问答移除 {report['base_qa']['removed_zero_delta']} 条、闭卷移除 {report['base_exam']['removed_zero_delta']} 题。非零差值旧题保留（已是先算式后结果）。",
        "",
        "- 夹具：`engine_verify.harness.Fx`，v0.111.0 原生建局，开局注入力量／敏捷／虚弱／易伤／脆弱或已有状态层数与能量，之后只执行合法动作；答案取引擎实测的生命／格挡／状态层数／能量差。种子1000起。",
        "- 每个实体先在条件网格上核对“基础值＋力量或敏捷，合乘倍率，最后向下取整，再乘段数”（状态与能量为固定增量），全部一致才出题；每张牌3组条件×升级前后＝6个事实，闭卷另取训练不用的条件（力量／敏捷4—5、层数6—7、能量7或9）×升级前后。",
        "- 每个事实4种自然问法（无前缀套话）；约三成带“先写一行算式，最后一行只写结果数字”的短格式指令，其余为“算式。结论句”。答案正文先写算式再给结果，如“（6＋3）×0.75×1.5＝10.125，向下取整为10”。",
        "",
        "| 类别 | 实体 | 出题实体 | 训练事实 | 闭卷事实 | 分量 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for cat in ("cards", "potions", "monsters"):
        c = coverage[cat]
        kinds = "、".join(f"{KIND_ZH[k]}{v}" for k, v in c["kinds"].items())
        lines.append(
            f"| {cat} | {c['entities']} | {c['covered']} | {c['train_facts']} | {c['exam_facts']} | {kinds} |"
        )
    lines += [
        f"| relics | {coverage['relics']['entities']} | 0 | 0 | 0 | — |",
        "",
        f"卡牌另有5张（{'、'.join(coverage['cards']['bespoke_v2_applications'])}）沿用 full_v2 的手工成组应用题（弃牌数／手牌数／能量条件）。未出题原因：",
        "",
    ]
    for cat in ("cards", "potions", "monsters"):
        for reason, n in coverage[cat]["uncovered_reasons"].items():
            lines.append(f"- {cat}：{reason}（{n}）")
    lines.append(f"- relics：{coverage['relics']['reason']}")
    lines += [
        "",
        "## 是非题统一",
        "",
        f"训练与题库统一为：JSON 回答用布尔 `true／false`，纯文本回答用“是／否”。结构 {report['yes_no_unified_train'].get('structure', 0)} 条、第二批 {report['yes_no_unified_train'].get('batch2', 0)} 条 JSON“是／否”已改为布尔并同步改写格式指令；第一批原已为布尔。题库布尔题标 `metadata.yes_no_equivalent=true`，`eval/knowledge_exam.py` 的严格与宽松分都把“是／否／true／false”视为同一答案；未标注的旧题库仍按原协议（布尔类型严格）。",
        "",
        "## 组合题第1、4层自然语言重写",
        "",
        "同一批引擎搭配记录（不重跑筛查、不改答案数值），题面只交代角色、手牌、遗物、状态、非默认能量／格挡／充能球栏位／已知抽牌堆与出牌顺序；被比较的量用玩家说法；答案先给结论和对照数值，再用一句话说原因（先打的牌耗尽能量，或取自游戏描述且与所问量直接相关的规则文字）；写不出原因的只给结论和对照。第4层只保留“哪张牌／哪件遗物／哪种状态会让目标牌的某个效果变强、变弱或打不出来”的辨识问法，原“交互量”数值选择题剔除。需要选牌的夹具只在手牌可选项不止一种时写明“选的是X”。约三成保留 JSON 短答案。",
        "",
        "| 层 | 重写前条数 | 重写前 token（平均） | 重写后条数 | 重写后 token（平均） | 问句框架数 | 场景框架数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| {k[-1]} | {v['before_rows']} | {_w(v['before_tokens'])}（{v['before_mean']}） | {v['after_rows']} | "
            f"{_w(v['after_tokens'])}（{v['after_mean']}） | {v['ask_frames']} | {v['scene_frames']} |"
            for k, v in report["combo_tokens"].items()
        ],
        "",
        "剔除："
        + "；".join(
            f"{k} {json.dumps(v['dropped'], ensure_ascii=False)}"
            for k, v in report["combo_render"].items()
        )
        + "。重写后条数还扣除了排除实体（啄击、坚韧之环、仿冒遗物）的题。",
        "",
        "校验：结果＝两项都有时的值、变化＝结果减去没有被问因素时的值，逐条与原答案一致才收录；题面必须含全部关键条件；同一题面对应不同答案的整组剔除。",
        "",
        "## 清理",
        "",
        f"- 完全相同的问答只留首次出现：移除 {json.dumps(report['dedupe']['qa'], ensure_ascii=False)}；相同文档移除 {json.dumps(report['dedupe']['entity_documents'], ensure_ascii=False)}。",
        f"- 低信息条目（非储君牌的星星费用0、敌人初始／出场格挡0）删除：训练问答 {json.dumps(report['low_information_removed']['qa'], ensure_ascii=False)}，闭卷 {json.dumps(report['low_information_removed']['exam'], ensure_ascii=False)}；其他值为0的题保留。",
        f"- 只能从排除事件获得的实体与引力剔除：问答 {json.dumps(report['excluded_entity_removal']['qa'], ensure_ascii=False)}、文档 {json.dumps(report['excluded_entity_removal']['entity_documents'], ensure_ascii=False)}、闭卷 {json.dumps(report['excluded_entity_removal']['exam'], ensure_ascii=False)}。名单：",
        "",
        "| 编号 | 中文名 | 原因 |",
        "| --- | --- | --- |",
        *[
            f"| {x['id']} | {x['name'] or '—'} | {x['reason']} |"
            for x in report["excluded_only_entities"]
        ],
        "",
        "- 20道与训练同模板、仅数值不同的条件留出应用题保留，标“见过模板”（`template_seen=seen_exact`）。",
        f"- 闭卷补题：闭卷中少于2题的状态用第二批状态记录的源码事实原句补“说法是否成立”判断题 {report['exam_supplement']['count']} 道。",
        "",
        "## 问法骨架集中度",
        "",
        f"骨架＝去格式指令后实体名换〈E〉、数字换〈N〉。绕口骨架整体改写、高频骨架在等价问法间分散：改写 {json.dumps(report['skeletons']['rewritten'], ensure_ascii=False)}，下采样 {json.dumps(report['skeletons']['downsampled'], ensure_ascii=False)}。改写过的骨架：",
        "",
        *[f"- {k}" for k in _rewritten_keys()],
        "",
        "| 类别 | 条数 | 骨架数 | 最高占比（改写前→后） |",
        "| --- | ---: | ---: | --- |",
        *[
            f"| {g} | {v['rows']} | {v['distinct']} | {report['skeletons']['before'][g]['top'][0]['share'] * 100:.2f}% → {v['top'][0]['share'] * 100:.2f}% |"
            for g, v in report["skeletons"]["after"].items()
        ],
        "",
        "各类占比最高的20个骨架（改写后）：",
        "",
        *[
            line
            for g, v in report["skeletons"]["after"].items()
            for line in [
                f"**{g}**",
                "",
                *[
                    f"{i + 1}. {x['share'] * 100:.2f}% {x['skeleton'][:90]}"
                    for i, x in enumerate(v["top"])
                ],
                "",
            ]
        ],
        "## 混合配置",
        "",
        "权重＝每个样本每轮期望被采样次数；all_balanced 把组合题四层同乘一个权重，使组合题约占加权 token 的25%。占比列为加权 token 的 第一批／结构／第二批／机制／组合。",
        "",
        "| 配置 | 条数 | token | 加权 token | 组合权重 | 类别占比 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        *t["mixtures"],
        "",
        "## 闭卷题库",
        "",
        f"原五类题库合计 {e['original_total']} 题（{json.dumps(e['original_counts'], ensure_ascii=False)}）；{_exam_flow(report)}，现 {e['after_cleanup']} 题。",
        "",
        "| 题型分项 | 题数 |",
        "| --- | ---: |",
        *[f"| {SKILL_ZH[k]} | {v} |" for k, v in e["by_skill"].items()],
        "",
        f'- 协议：计算题 `answer_policy=calculation_last_line`（{e["answer_policy"].get("calculation_last_line", 0)}题，允许先写一行算式，评分取最后非空行数值）；组合题 `json_object`（{e["answer_policy"].get("json_object", 0)}题，键集合与值精确相等）；其余沿用 `{{"答案":...}}`。严格与宽松两口径均可用（`grade_question`／`grade_question_loose`），`summarize` 另按 `source_class`、`exam_skill`、`template_seen` 分项。',
        f"- 问法模板：题面去格式指令后把实体名换〈E〉、数字换〈N〉。`seen_exact`（训练中有完全相同模板）{e['template_seen'].get('seen_exact', 0)}题，均为 full_v2 条件留出的成组应用题（同模板、不同数值）；`seen_near`（同来源最相近训练模板字二元组 Jaccard≥0.7）{e['template_seen'].get('seen_near', 0)}题；其余 `unseen`。组合题只判完全相同模板。",
        f"- 低信息题（非储君牌的星星费用0、敌人初始格挡0）已从题库删除 {report['low_information_removed']['exam'].get('base', 0)} 题。",
        f"- 中途集：种子 {mid['seed']}，按（来源类别，题型分项）分层，层配额按规模平方根分配、每层至少30题（不足全取），共 {mid['size']} 题，SHA `{mid['mid_sha256'][:16]}…`。第一轮2000题子集原样保留为 `round1_mid_exam.jsonl`（SHA `{report['round1_mid'].get('sha256', '')[:16]}…`）。",
        "",
        "| 来源 | 题型 | 全库 | 中途集 |",
        "| --- | --- | ---: | ---: |",
        *[
            f"| {CLASS_ZH[s['source_class']]} | {SKILL_ZH[s['exam_skill']]} | {s['pool']} | {s['chosen']} |"
            for s in mid["strata"]
        ],
        "",
        "## 通用规则补核对（16主题）",
        "",
        f"此前已执行13主题：{'、'.join(t.removeprefix('structure.rules.') for t in rules['previously_executed_topics'])}。本次其余16主题：",
        "",
        "| 主题 | 结论 | 说明 |",
        "| --- | --- | --- |",
    ]
    for topic, r in rules["topics"].items():
        note = r["note"] or "；".join(c["case"] for c in r["cases"][:3])
        lines.append(f"| {topic} | {VERDICT_ZH[r['verdict']]} | {note} |")
    lines += [
        "",
        f"不符剔除的主题：{'、'.join(report['general_rules']['removed_topics']) or '无'}。",
        "",
        "## 自检",
        "",
    ]
    lines += selfcheck_lines(check)
    lines += [
        "",
        "## 复现",
        "",
        "```bash",
        "uv run python -m datagen.knowledge.merged_v3 rules        # 通用规则核对 → data/knowledge/v0/merged_v3_work/",
        "uv run python -m datagen.knowledge.merged_v3 build --force # 生成（只清空 merged_v3/）",
        "uv run python -m datagen.knowledge.merged_v3 selfcheck",
        "uv run python -m datagen.knowledge.merged_v3 card",
        "uv run pytest -q tests/test_merged_v3.py",
        "```",
    ]
    return "\n".join(lines) + "\n"


def selfcheck_lines(check: Record) -> list[str]:
    d, leak, ident = check["duplicates"], check["leakage"], check["identifier_residue"]
    inter, sample = check["interactive_targets"], check["engine_resample"]
    lines = [
        f"- 重复：完全相同问答 {d['identical_qa_pairs']} 对（另有 {d['same_answer_after_removing_format_instruction']} 对仅格式指令措辞不同、题意与答案相同），同题面不同答案 {d['same_prompt_multiple_answers']} 组，相同文档 {d['identical_documents']} 篇。",
        f"- 泄漏：闭卷题面出现在训练 {leak['exam_questions_in_train']} 题；组合第3层训练／闭卷种子交集 {leak['combo_layer3_seed_overlap']}；组合手牌（去升级、计数量）交集按层 {leak['combo_hand_overlap_by_layer']}；训练元数据中保留种子0—19：{leak['reserved_seeds_0_19_in_train_metadata'] or '无'}。",
        f"- 内部标识／英文枚举／字段名残留（问答正文，大写下划线、蛇形、驼峰与字段名）：按类别命中行数 {ident['qa_rows_with_hits'] or '无'}。",
        f"- 交互式目标说成随机／自动：检查 {inter['entities_checked']} 个交互式遗物／事件的问答与文档，违规 {inter['violations']} 句；按规则允许 {inter['allowed_by_rule']}（游戏描述本身写明随机，或合格候选不多于所需数量时直接处理）。",
        f"- 排除实体出现次数：{json.dumps(check['excluded_entities'], ensure_ascii=False)}。",
        f"- 引擎抽查：{sample['checked']} 条中一致 {sample['agree']} 条（{sample['agree'] / sample['checked'] * 100:.1f}%）；按类型 "
        + "，".join(
            f"{k} {v['agree']}/{v['checked']}" for k, v in sample["by_type"].items()
        )
        + "。",
        "",
        "实体覆盖（训练＝问答问＋答与文档全文，闭卷＝题面＋选项，按中文名最长匹配计行数）：",
        "",
        "| 类别 | 实体数 | 训练次数 最小／P5／中位 | 训练为0 | 训练<5 | 闭卷为0 |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for cat, c in check["coverage"].items():
        tr = c["train"]
        lines.append(
            f"| {cat} | {c['entities']} | {tr.get('min')}／{tr.get('p5')}／{tr.get('median')} | "
            f"{len(c['train_zero'])} | {len(c['train_low_lt5'])} | {len(c['exam_zero'])} |"
        )
    zero = {
        cat: c["train_zero"] for cat, c in check["coverage"].items() if c["train_zero"]
    }
    low = {
        cat: c["train_low_lt10"]
        for cat, c in check["coverage"].items()
        if c["train_low_lt10"]
    }
    exam_zero = {
        cat: c["exam_zero"] for cat, c in check["coverage"].items() if c["exam_zero"]
    }
    lines += [
        "",
        f"- 训练覆盖为0：{json.dumps(zero, ensure_ascii=False) if zero else '无'}（商人？？？按排除事件主动剔除）。",
        f"- 训练出现少于10行：{json.dumps(low, ensure_ascii=False) if low else '无'}。",
        f"- 闭卷未出现：{json.dumps(exam_zero, ensure_ascii=False) if exam_zero else '无'}。",
    ]
    return lines


def _exam_flow(report: Record) -> str:
    e = report["exam"]
    render_drop = sum(
        sum(v["dropped"].values())
        for k, v in report["combo_render"].items()
        if k.endswith("exam")
    )
    return (
        f"移除升级差／生命差为0 {e['removed_zero_delta']}、低信息 {report['low_information_removed']['exam'].get('base', 0)}、"
        f"排除事件专属实体 {e['removed_excluded_entities']}、组合重写剔除 {render_drop}、泄漏 {e['removed_train_leaks']}、"
        f"重复 {e['removed_exam_duplicates']}；新增计算题 {e['added_calc']}、状态补题 {report['exam_supplement']['count']}"
    )


def _rewritten_keys() -> list[str]:
    from datagen.knowledge.merged_v3.cleanup import REWRITES

    return [
        f"{k} → {v[0][0]}" + ("（整体改写）" if v[2] else "（与原问法分散）")
        for k, v in REWRITES.items()
    ]


def _recall_templates(e: Record) -> str:
    counts: dict[str, int] = {}
    for key, n in e["recall_template_seen"].items():
        label = key.split("|", 1)[1]
        counts[label] = counts.get(label, 0) + n
    zh = {"seen_exact": "见过", "seen_near": "近似见过", "unseen": "未见过"}
    return "、".join(f"{zh[k]} {v}" for k, v in sorted(counts.items()))


def summary(card_text: str) -> str:
    report = _load("build_report.json")
    check = _load("selfcheck.json")
    rules = _load("general_rules_audit.json")
    coverage = json.loads((OUT / "calc/coverage.json").read_text())
    e, calc = report["exam"], report["calc"]
    verdicts: dict[str, list[str]] = {}
    for topic, v in rules["summary"].items():
        verdicts.setdefault(VERDICT_ZH[v], []).append(topic)
    t = tables(report)
    lines = [
        "# 知识数据 merged_v3",
        "",
        "五类原生知识合并为一份训练集，计算题铺到全部可执行实体，闭卷题库清理统一。数据在 `data/knowledge/v0/merged_v3/`（不入 Git），详见其 `DATA_CARD.md`。",
        "",
        "## 规模",
        "",
        "| 类别 | 问答 | 问答token | 文档 | 文档token |",
        "| --- | ---: | ---: | ---: | ---: |",
        *t["train"],
        "",
        "## 混合配置（加权token占比：第一批／结构／第二批／机制／组合）",
        "",
        "| 配置 | 条数 | token | 加权token | 组合权重 | 占比 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        *t["mixtures"],
        "",
        "## 计算题",
        "",
        f"- 新生成训练 {calc['train_qa']} 条（每事实4问法、约三成短格式）、闭卷 {calc['exam']} 题；出题实体：卡牌 {coverage['cards']['covered']}/{coverage['cards']['entities']}（另5张沿用手工成组题）、药水 {coverage['potions']['covered']}/{coverage['potions']['entities']}、敌人 {coverage['monsters']['covered']}/{coverage['monsters']['entities']}、遗物0（触发型，交给组合题）。",
        f"- 移除旧“升级差／生命差为0”训练 {report['base_qa']['removed_zero_delta']} 条、闭卷 {report['base_exam']['removed_zero_delta']} 题。",
        "",
        "## 题库",
        "",
        f"- 清理前五类合计 {e['original_total']} 题；{_exam_flow(report)}，现 {e['after_cleanup']} 题。分项："
        + "，".join(f"{SKILL_ZH[k]} {v}" for k, v in e["by_skill"].items())
        + "。",
        f"- 单点记忆按模板：{_recall_templates(e)}；另 {e['template_seen'].get('seen_exact', 0)} 道条件留出应用题与训练同模板（不同数值，标“见过模板”）。",
        f"- 组合题第1、4层重写：训练 token {_w(report['combo_tokens']['layer1']['before_tokens'])}→{_w(report['combo_tokens']['layer1']['after_tokens'])}（第1层，平均{report['combo_tokens']['layer1']['before_mean']}→{report['combo_tokens']['layer1']['after_mean']}）、{_w(report['combo_tokens']['layer4']['before_tokens'])}→{_w(report['combo_tokens']['layer4']['after_tokens'])}（第4层，平均{report['combo_tokens']['layer4']['before_mean']}→{report['combo_tokens']['layer4']['after_mean']}）；200条引擎重算与答案核对 {check['combo_render_resample']['agree']}/{check['combo_render_resample']['checked']}。",
        f"- 清理：低信息删训练 {report['low_information_removed']['qa'].get('base', 0)}、闭卷 {report['low_information_removed']['exam'].get('base', 0)}；排除事件专属实体 {len(report['excluded_only_entities'])} 个（名单见数据卡）；状态补题 {report['exam_supplement']['count']} 道；问法骨架各类最高占比均≤3%。",
        "- 中途集3000题覆盖五类全部题型分项（种子20261117）；第一轮2000题子集原样保留。",
        "- 评分器：计算题末行取数、组合题 JSON 对象、是非“是／否／true／false”等价；严格与宽松两口径，按来源／题型／模板分项。",
        "",
        "## 通用规则16主题",
        "",
        *[f"- {k}：{'、'.join(v)}" for k, v in verdicts.items()],
        "",
        "## 自检",
        "",
        *selfcheck_lines(check)[:6],
        "",
        "## 已知缺口",
        "",
        f"- 卡牌 {coverage['cards']['entities'] - coverage['cards']['covered']} 张未出计算题：单牌夹具不可直接打出（星星／奥斯提／需选择）、数值依赖局面、诅咒／状态／任务牌；药水 {coverage['potions']['entities'] - coverage['potions']['covered']} 瓶、敌人 {coverage['monsters']['entities'] - coverage['monsters']['covered']} 个同理。",
        "- 计算题条件以力量／敏捷／易伤／虚弱／脆弱／已有层数／能量为主；弃牌数、手牌数等逐卡条件仅5张手工题覆盖。",
        "- 题型分项中结构题的计算／记忆按题面启发式划分；“近似见过”阈值为字二元组 Jaccard 0.7。",
        "- 训练端闭卷入口（train/sft 的冻结评分）拒绝新 answer_policy，需改用 `eval.knowledge_exam` 的 `grade_question`／`grade_question_loose` 才能评 merged_v3 题库。",
        "",
        "## 训练问答随机样例（每类4条、组合题四层各2条，种子20261119，⏎为换行）",
        "",
    ]
    for group, row in _samples():
        lines.append(
            f"- 【{group}】问：{_one_line(row['prompt'][1]['content'])} 答：{_one_line(row['completion'][0]['content'])}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    card = data_card()
    (OUT / "DATA_CARD.md").write_text(card)
    LOG.write_text(summary(card))
    print(f"wrote {OUT / 'DATA_CARD.md'} and {LOG}")
