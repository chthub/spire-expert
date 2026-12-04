"""merged_v6 的数据卡与报告（log/知识数据_merged_v6.md 与 DATA_CARD.md 同文）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/knowledge/v0/merged_v6"
LOG = ROOT / "log/知识数据_merged_v6.md"

RANDOM_TABLE = [
    ("残杀千足虫（DECIMILLIPEDE_ELITE）", "三段开局招式", "起点 0—2 随机，左＝起点、中＝起点＋1、右＝起点＋2（模3）；0 扭动、1 胀大、2 紧缠", "是", "跳过（固定起点0）"),
    ("咬人卷轴×4（SCROLLS_OF_BITING_NORMAL）", "前三只开局招式；第四只固定", "前三只同上轮换；第四只固定下标2", "是", "跳过"),
    ("咬人卷轴×3（SCROLLS_OF_BITING_WEAK）", "三只开局招式", "起点随机，依次＋1", "是", "跳过"),
    ("双尾鼠×3（TWO_TAILED_RATS_NORMAL）", "三只开局招式；增援随机选招", "起点随机，依次＋1；增援从随机分支开始", "是", "跳过（初始三只）"),
    ("噬尸蛞蝓（CORPSE_SLUGS_NORMAL／WEAK）", "各只开局招式", "起点随机，依次＋1", "是", "跳过"),
    ("史莱姆（SLIMES_NORMAL）", "两只小史莱姆的先后", "树叶、树枝谁在前各1/2", "是", "跳过"),
    ("史莱姆（SLIMES_WEAK）", "两只小史莱姆与中型史莱姆的种类", "随机抽取", "是", "跳过"),
    ("盛碗虫（BOWLBUGS_NORMAL／WEAK）", "同伴盛碗虫种类", "随机抽取", "是", "跳过"),
    ("劫掠者（RUBY_RAIDERS_NORMAL）", "劫掠者组成", "随机抽取", "是", "跳过"),
    ("飞蝇菌子（FLYCONID_NORMAL）", "同场中型史莱姆种类", "树叶或树枝", "是", "跳过"),
    ("蛇行扼杀者（SLITHERING_STRANGLER_NORMAL）", "同伴类型", "随机抽取", "是", "跳过"),
    ("拳击构装体（打拳事件战斗）", "两只的初始生命减少", "各自减少 2—9 点", "否（事件战斗未建模）", "—"),
    ("飞蝇菌子、树叶史莱姆（小）、外骨骼虫（第四只）、双尾鼠增援", "首个招式", "状态机初始为随机分支（等权，不连续重复）", "是", "不跳过（运行时掷骰）"),
]


def _samples(rows: list[Any], k: int = 3) -> list[str]:
    out = []
    for x in rows[:k]:
        if isinstance(x, (list, tuple)) and len(x) == 2:
            out.append(f"问：{str(x[0])[:260]}　答：{str(x[1])[:400]}".replace("\n", "⏎"))
        elif isinstance(x, (list, tuple)):
            ch = f"　选项：{json.dumps(x[1], ensure_ascii=False)}" if x[1] else ""
            out.append(f"题：{str(x[0])[:260]}{ch}　金标：{json.dumps(x[2], ensure_ascii=False)}".replace("\n", "⏎"))
    return out


def render(r: Record) -> str:
    g = r["term_gate"]
    ex = r["exam"]
    lines: list[str] = ["# 知识数据 merged_v6", ""]
    lines += [
        (
        "首要目标：名称与文字全部以游戏本体为准（游戏本地化 v0.111.1、修正后的数据库与术语表）；其次修第四轮暴露的数据与题库问题。"
        "数据在 `data/knowledge/v0/merged_v6/`（不入 Git），重建：`uv run python -m datagen.knowledge.merged_v6 --force`"
        "（引擎中间结果在 `data/knowledge/v0/merged_v6_work/`，`--reuse-work` 复用）。输入为冻结的 merged_v5 与 merged_v5_work（只读）。"
        ),
        "",
        "## 规模",
        "",
        f"- 训练问答 {r['qa_rows']} 条（{r['train_tokens_total'] / 1e4:.1f}万 token，单条最长 {r['max_row_tokens']}）：{json.dumps(r['qa_by_class'], ensure_ascii=False)}。",
        f"- 题库 {ex['items']} 题，中途集 {ex['mid']} 题，英文题库 {ex['exam_en']} 题；按技能 {json.dumps(ex['by_skill'], ensure_ascii=False)}；按形式 {json.dumps(ex['by_form'], ensure_ascii=False)}。",
        f"- naming 标签（题面出现招式名）：题库 {ex['naming']} 题、训练 {r['naming_train']} 条。",
        "- 清单沿用 v5 的 26 份（4 种组合 × 3 种文档配置 × 是否留出牌，加中英文 A/B）；英文问答在默认清单里；留出牌名单为同一批 30 张。",
        "",
        "## 相对 v5 的改动",
        "",
    ]
    tf = r["text_fix"]
    lines += [
        "### 1. 名称与文字（术语表门禁）",
        "",
        (
        "- 生成器：`terminology.scan_source datagen/knowledge` 为 0 条（说明文字用行尾注释“术语扫描：非名称”标明）。手写的“id→中文名”字典与模板里写死的名字改为按 id 取名："
        "batch2 的招式名表（`monster_names.json` 已删）改由术语表 `move_map` 生成；角色名、关键词、意图标签、疯狂科学选项、临时能力名、残杀千足虫／实验体称呼都按 id 取。"
        ),
        "- 招式命名：图鉴可见名照用；有标题但图鉴不显示的作次选；没有标题的不起名，写“无名称的行动（意图与效果）”（`terminology.move_label`）。",
        "- 残杀千足虫三段写作“残杀千足虫（左）／（中）／（右）”，对应引擎前／中／后段（用户游戏内确认，登记在 `gamedb/build_terms.py` 的别名配置，`terminology.segment_label` 读取）。实验体统一简称“实验体”。",
        f"- 冻结文本的修正：旧生成器写的非官方名按 id 改成官方名（训练 {tf.get('qa_changed', 0)} 条、题库 {tf.get('exam_changed', 0)} 条、实体文档 {tf.get('entity_documents_changed', 0)} 条有改动）；给无标题招式起的名字、无法确定来源的“Temporary Strength”类英文名所在条目整条去掉（见“去掉的条目”）。",
        "- 事件选项名：第二批事件题引号里的选项名能唯一对上游戏选项的改成游戏原名（如“吃掉”→“吃掉这颗蛋”、“光门”→“光之门”）；对不上的（旧生成器按效果自拟的选项名，如“深入一次后取走财宝”）整条去掉，实体文档里保留原文。",
        "- 上游组合题答案自相矛盾（说“没有区别”又说“结果因此多了”）的去掉。",
        "- 通用用语：答案一律用首选写法（消耗牌堆、X点力量／敏捷、不能被打出、击晕／晕眩）；问法保留约一成同义说法。",
        "",
        "门禁（构建入口内，阻断级或占位文字非 0 即构建失败）：",
        "",
        "| 文件 | 条数 | 阻断级 | 修正前数据库占位文字 | 通用用语残留（不阻断） |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for k, v in g.items():
        lines.append(f"| {k} | {v['records']} | {v['blocking_records']} | {json.dumps(v['placeholders'], ensure_ascii=False)} | {json.dumps(v['style_terms'], ensure_ascii=False)} |")
    lines += [
        "",
        "### 2. 数据库修正的连带更新",
        "",
        f"- 修正前数据库的能力描述（含 [Amount] 占位、层数代入错误）在训练答案里按整句替换为修正后数据库原文：{tf.get('db_desc_replaced', 0)} 处；临时力量／敏捷／集中类组合名“临时力量降低（下砸）”改为游戏显示名“能力「下砸」”。",
        "- 实验体名称去掉固定的“#C14”；残杀千足虫英文占位名改为官方称呼；实验体生命取数据库现值（100，进阶8起111）。",
        "- 游戏文本自身的 3 处问题按数据库现值写：变形耗能增加1、蟹之怒 6 点力量、沉睡“X回合后苏醒”。",
        "",
        "### 3. 第四轮暴露的问题",
        "",
        f"- 相近牌辨析：训练与题库都要求先写算式再给结果。训练 {r['similar_pair']['train_rows']} 条（不写算式的对照 {r['similar_pair']['without_steps_train']} 条，`answer_without_steps=true`）；题库 {r['similar_pair']['exam']} 道，形式 {json.dumps(r['similar_pair']['exam_forms'], ensure_ascii=False)}（不写算式的对照 {r['similar_pair']['without_steps_exam']} 道单独打标签）。",
        f"- 伤害算式分步：形如“（a＋力量）×0.75×1.5＝x，向下取整为y”改为“a＋力量＝b；b×0.75＝c；c×1.5＝x，最后向下取整为y”。引擎实测确认只在最后取整（打击＋4点力量、虚弱、易伤：引擎11，逐步取整会得10）。改写 {tf.get('formula_stepwise', 0)} 处；原算式算术不符 {tf.get('formula_mismatch', 0)} 处（不改写、已计数）；单步算式核对：{json.dumps(r['arithmetic_check']['rows_with_errors'], ensure_ascii=False)}。",
        f"- 敌人“完整效果”题（金标是逐进阶生命表）删除 {r['monster_effect_split']['monster_effect_removed']} 道，拆成“进阶N刚出场时身上X有多少层”数值题 {r['monster_effect_split']['spawn_power_items']} 道（生命由 hp_min／hp_max 题覆盖）。",
        f"- 金标分布再平衡：{json.dumps(r['rebalance'], ensure_ascii=False)}（规则是非与不能被打出题约一半改为同一事实的肯定问法；生命全值题按（敌人，取值）去重）。",
        f"- 答案结构：机制因果 {sum(r['mechanism_causal'].values())} 条、组合题 {json.dumps(r['answer_structure'], ensure_ascii=False)} 改为“规则→应用→结论”。",
        "",
        "### 4. 首领手工题返工",
        "",
        (
        f"- 用改正后的生成器重跑首领专题（训练 {r['boss']['train']} 条、题库 {r['boss']['exam']} 道，替换 v5 的 {r['boss']['v5_train_removed']} 条）：名称按 id 取；题面提到打击／防御时交代角色；"
        "量词按牌面（“将3张小刀加入手牌”）；刀刃之舞、骑士团伙、实验体重锤等题面与答案自洽；生硬表达（“连打1张”“这个回合交替”“即将爆发记下”等）改写；瀑布巨兽两种做法的金标改为 JSON 对象。"
        ),
        "- 残杀千足虫开局招式更正：三段开局招式互不相同、起点随机（见下表），不再写成固定排列；首领一览文档同步重写。",
        "",
        "### 5. 结算时机（打出时／打出后）",
        "",
        f"- 每个能力先在原生对局里实测（带／不带该能力各打一次触发牌，比对引擎战斗日志多出的行相对“开始打出”“结算完毕”的位置）：一致 {len(r['play_timing']['verified'])} 个 {json.dumps(r['play_timing']['verified'], ensure_ascii=False)}；未能从日志判定 {json.dumps(r['play_timing']['unverified'], ensure_ascii=False)}（刺破帷幕的减费、骇人头盔与音乐盒的遗物效果在日志里没有对应行，未出题）。",
        "- 题型：五步流程；每个能力属于哪一类（自然语言、选择、是非）；配对应用题：同一局面同一张牌，分别配杂耍（打出时生效）与劫难（打出后生效），满手时结果不同（亮剑／劫掠的抽牌是否落空、随机攻击牌进弃牌堆），答案＝结论＋引擎逐步过程（每步后的手牌数）。训练用亮剑，题库用劫掠，局面不重叠；题库标签 `exam_skill=play_timing`。",
        f"- 训练 {r['play_timing']['train_rows']} 条、题库 {r['play_timing']['exam_items']} 道。",
        "",
        "### 5b. 遗物×卡牌×敌人机制联动",
        "",
        f"- 每组在原生对局里实测，答案附引擎逐步过程；应用题取多个自变量值，对照题去掉其中一个效果；训练与题库取不同的值或进阶，题库以进阶10为主，标签 `exam_skill=synergy`（带 `card_ids`、`boss`、`synergy_group`）。共 {len(r['synergy']['groups'])} 组：",
        "",
        "| 联动组 | 涉及实体 | 规则 | 训练条数 | 题库题数 |",
        "| --- | --- | --- | ---: | ---: |",
        *[f"| {g} | {'、'.join(t['ids'])} | {t['rule']} | {t['train']} | {t['exam']} |" for g, t in r["synergy"]["groups"].items()],
        "",
        "- 未做到：任务要求每个首领至少 5 组、每个角色若干组；本版只实测出上表几组（缓慢×出牌数×多段、滑溜×小刀、苦无×手里剑×小刀、精致折扇×攻击张数×敌人攻击），其余方向（凋萎存在、呼唤、沙坑、激怒、疼痛戳刺、无实体、魂缚锁链、灵魂汲取、知识的诅咒、抑制／恶咒、昏眩、瀑布巨兽爆炸、遭到包围等）待后续逐组实测补齐。",
        "",
        "### 6. 新增知识",
        "",
        "- 意图别名：游戏意图标题（攻势、守势、策略、击晕、沉睡、回复、懦弱……）与战斗观察标签的对应；三种“策略”按悬停说明区分。",
        "- 同义说法：阶段／幕／层、Boss／首领、辉星／星星；实验体“#C<编号>”的含义；残杀千足虫左中右。",
        f"- 招式命名：无标题与“有标题但图鉴不显示”的招式各怎么称呼 {json.dumps(r['move_naming'], ensure_ascii=False)}；战斗中看不到招式名。",
        (
        "- 遭遇生成时的随机设定（下表）：训练与题库都写明随机性与可能取值；第二批“开场编号”答案补上随机起点"
        f"（{r['answer_structure'].get('rotation_claims_fixed', 0)} 条）。"
        ),
        "- 领袖气质（未启用）、联机专属内容、异鸟宝宝／建筑师／佩尔的士兵的生命题继续排除。",
        "",
        "### 遭遇或敌人生成时的随机设定",
        "",
        "| 敌人／遭遇 | 随机的是什么 | 可能取值 | 模拟器是否实现 | 夹具建局（build_scenario_state） |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in RANDOM_TABLE]
    lines += [
        "",
        (
        "夹具建局不经过遭遇生成的随机设定（不传楼层时用遭遇表的固定参数），所以按夹具实测的“开局招式”只是起点为0的一种排列。"
        "v6 里凡写敌人开局行为的条目都按上表写明随机性；以后取敌人行为的引擎实测，建局须走会执行遭遇随机设定的路径（整局推进到该遭遇，或给夹具传楼层让它按整局路径掷骰），并用多个种子覆盖各取值。"
        ),
        "",
        "## 去掉的条目",
        "",
        "| 位置 | 原因 | 条数 |",
        "| --- | --- | ---: |",
    ]
    lines += [f"| {d['where']} | {d['reason']} | {d['count']} |" for d in r["drops"]]
    lines += [f"| 训练／题库 | 与题库、robust_v1、gold_v1 重合或重复：{json.dumps(r['filtered'], ensure_ascii=False)} | — |", ""]
    sc = r["selfcheck"]
    lines += [
        "## 自检",
        "",
        "- 术语门禁：阻断级 0、修正前数据库占位文字 0（见上表）。",
        f"- 训练与题库题面逐字重复：{sc['train_exam_verbatim']}；选择题题面＋选项重复：{sc['choice_question_options_overlap']}；“事实×局面”重叠：{json.dumps(sc['fact_situation_overlap'], ensure_ascii=False)}（核对 {json.dumps(sc['fact_situation_checked'], ensure_ascii=False)}）。",
        f"- 与 robust_v1：题面逐字重合 {json.dumps(sc['robust_verbatim_after_filter'], ensure_ascii=False)}，训练落在 robust 事实上的 {sc['robust_fact_overlap']} 条；与 gold_v1：题面或（实体名＋数字组合）重合 {json.dumps(sc['gold_overlap_after_filter'], ensure_ascii=False)}。",
        f"- 金标自评（严格／宽松）：exam {r['gold_self_eval']['exam']['strict']}/{r['gold_self_eval']['exam']['loose']}/{r['gold_self_eval']['exam']['items']}，mid {r['gold_self_eval']['mid']['strict']}/{r['gold_self_eval']['mid']['loose']}/{r['gold_self_eval']['mid']['items']}，exam_en {r['gold_self_eval']['exam_en']['strict']}/{r['gold_self_eval']['exam_en']['loose']}/{r['gold_self_eval']['exam_en']['items']}；格式不一致 {r['gold_self_eval']['exam']['format_mismatch_count']}。",
        "",
        "### 各题型的猜测基线与多数答案基线（`eval/exam_report.baselines`）",
        "",
        "| 题型 | 题数 | 猜测基线 | 多数答案基线 | 多数金标 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for k, v in r["baselines"]["by_question_type"].items():
        gs = "—" if v["guess"] is None else f"{v['guess'] * 100:.1f}%"
        lines.append(f"| {k} | {v['n']} | {gs} | {v['majority'] * 100:.1f}% | {json.dumps(v['majority_answer'], ensure_ascii=False)[:30]} |")
    lines += ["", "## 样例（各3条）", ""]
    for k, v in r["samples"].items():
        lines.append(f"- {k}")
        lines += [f"  - {s}" for s in _samples(v)]
    lines += ["", "题库新题：", ""]
    for k, v in r["exam_samples"].items():
        lines.append(f"- {k}")
        lines += [f"  - {s}" for s in _samples(v)]
    lines += [
        "",
        "## 已知不足",
        "",
        "- 冻结的上游文本按 id 改名后语句结构不变，少数问法仍是旧生成器的句式；给无标题招式起名的条目只能整条去掉，由命名规则题补回知识。",
        "- 首领手工题的答案是结论＋引擎实测数值的解释，没有逐行战斗日志；逐步结算过程目前只在结算时机配对题里有（首领专题的原生对局驱动不带战斗日志）。",
        "- 结算时机：骇人头盔、音乐盒、刺破帷幕、封印王座、免费攻击／技能／能力、钢笔尖未能在引擎日志里判定时机，没有出题；“只在打出后生效”的 48 个能力与遗物没有逐个实测。",
        "- 组合题里的“临时力量”等描述性说法保留；临时能力的组合名只在能识别来源时改成游戏显示名。",
        "- 第二批事件题有一批选项名是旧生成器按效果自拟的，对不上游戏选项的整条去掉了（见“去掉的条目”），相应选项的知识要等第二批事件生成器改为按选项 id 取名后重出；实体文档里的事件选项写法未改。",
        "- robust_v1 已冻结，其手写题的名称、前提问题只在生成器源码里改正（`robust_v1_manual.py`），冻结题库本身未重出。",
        "- 第二批起始招式之外的组成随机（史莱姆、盛碗虫、劫掠者等）只写进上表，没有逐条核对第二批组合题的敌人序列。",
        "",
    ]
    return "\n".join(lines)


def write(report: Record) -> None:
    text = render(report)
    LOG.write_text(text)
    (OUT / "DATA_CARD.md").write_text(text)
