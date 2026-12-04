"""merged_v6_1 的数据卡与报告（log/知识数据_merged_v6_1.md 与 DATA_CARD.md 同文）。"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

Record = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/knowledge/v0/merged_v6_1"
LOG = ROOT / "log/知识数据_merged_v6_1.md"
CHAR_ZH = {"Ironclad": "铁甲战士", "Silent": "静默猎手", "Defect": "故障机器人", "Regent": "储君", "Necrobinder": "亡灵契约师"}


def _j(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False)


def _cell(s: Any) -> str:
    return str(s).replace("|", "／").replace("\n", "⏎")


def _samples(rows: list[Any], k: int = 3) -> list[str]:
    out = []
    for x in rows[:k]:
        if len(x) == 2:
            out.append(f"  - 问：{_cell(x[0])}　答：{_cell(x[1])}")
        else:
            ch = f"　选项：{_j(x[1])}" if x[1] else ""
            out.append(f"  - 题：{_cell(x[0])}{ch}　金标：{_j(x[2])}")
    return out


def _moved() -> list[str]:
    p = ROOT / "data/knowledge/v0/merged_v6_1_work/boss/report.json"
    if not p.exists():
        return []
    return list(json.loads(p.read_text()).get("exam_unnatural_moved_to_train", []))


def render(r: Record) -> str:
    ex = r["exam"]
    sy = r["synergy"]
    groups = sy["groups"]
    out: list[str] = ["# 知识数据 merged_v6_1", ""]
    out += [
        ("在冻结的 merged_v6 上补齐联动题、首领手工题的逐步过程、第二批事件知识与结算时机补测，并修抽读发现的问题。"
        "数据在 `data/knowledge/v0/merged_v6_1/`（不入 Git），重建：`uv run python -m datagen.knowledge.merged_v6_1 --force`"
        "（引擎中间结果在 `data/knowledge/v0/merged_v6_1_work/`，`--reuse-work` 复用）。merged_v6 只读。"),
        "",
        "## 规模",
        "",
        f"- 训练问答 {r['qa_rows']} 条（{r['train_tokens_total'] / 1e4:.1f}万 token，单条最长 {r['max_row_tokens']}）：{_j(r['qa_by_class'])}。",
        f"- 本版新增或替换的训练条数：{_j({k: v['rows'] for k, v in r['added'].items()})}。",
        f"- 题库 {ex['items']} 题（本版新出 {_j(ex['new_by_origin'])}），中途集 {ex['mid']} 题，英文题库 {ex['exam_en']} 题；按技能 {_j(ex['by_skill'])}；按形式 {_j(ex['by_form'])}。",
        "- 清单、留出牌、中英文 A/B、标签体系沿用 merged_v6（26 份清单）。",
        "",
        "## 1. 联动题",
        "",
        ("每组写成一个原生对局（`build_scenario_state` 建局→`RunManager`→只走合法动作，战斗日志打开），框架自动写题面："
        "进阶、角色、遗物原文、敌人（名称、生命、显示的能力与层数、当前意图）、你的能量／生命／格挡／能力、手牌、牌堆，以及接下来的操作（牌面原文第一次出现时写全）。"
        "“尽量出牌”一类题只写出牌规则，不把打出了几张写进题面。"),
        "",
        ("收录标准（引擎实测）：效果A（玩家这边的遗物或牌）与效果B（敌人机制，去掉时换成无特殊能力的对照敌人；通用组为另一件遗物或牌）"
        "四种组合都跑一遍，交互项 f(A,B)−f(¬A,B)−f(A,¬B)+f(¬A,¬B)≠0，且换两组种子重建同一题面结果不变（排除依赖抽牌顺序等看不到的信息），才收。"),
        "",
        ("每组出：规则讲解2条（训练）；每个训练变体出应用题（自然语言＋数值作答）与对照题（去掉A，自然语言＋JSON 作答）；"
        "每个题库变体出应用题（算式题，附 `steps_reference`）与对照题（JSON：带A／不带A 两个值）。训练与题库的变体（自变量或进阶）不同；题库以进阶10为主。"
        "标签 `exam_skill=synergy`，带 `boss`、`card_ids`、`synergy_group`、`synergy_category`。挑战题用到的两套牌与遗物组合不出现（见自检）。"),
        "",
        f"共收 {len(groups)} 组（训练 {sy['train_rows']} 条、题库 {sy['exam_items']} 题，构建去重与泄漏过滤后题库 {ex['synergy']} 题，全部为进阶10），未收 {len(sy['rejected'])} 组。",
        "",
        "### 联动对照表",
        "",
        "| 首领／精英或角色 | 组 | 触发条件 | 改变的量 | 敌人机制或第二效果 | 效果A | 四种组合实测（AB／¬AB／A¬B／¬A¬B） | 训练 | 题库 |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |",
    ]
    for g in sorted(groups, key=lambda x: (x["boss_name"] or "~" + x["char"], x["gid"])):
        who = g["boss_name"] or f"（通用）{CHAR_ZH[g['char']]}"
        c = g["corners"]
        out.append(f"| {who} | `{g['gid']}` | {g['cat']} | {g['change']} | {g['mech']} | {g['a']} | {c['AB']}／{c['aB']}／{c['Ab']}／{c['ab']} | {g['train']} | {g['exam']} |")
    per_boss = Counter(g["boss_name"] for g in groups if g["boss_name"])
    per_char = Counter(CHAR_ZH[g["char"]] for g in groups if not g["boss_name"])
    out += ["", f"按首领／精英：{_j(dict(sorted(per_boss.items())))}；按角色（通用组）：{_j(dict(sorted(per_char.items())))}。", ""]
    if sy["rejected"]:
        out += ["未收的组（实测交互项为0、有隐藏信息或局面达不到）：" + "、".join(f"`{x['gid']}`" for x in sy["rejected"]) + "。", ""]
    b = r["boss"]
    out += [
        "## 2. 首领手工题：逐步过程与审题",
        "",
        ("首领原生驱动（`boss_observe.Run`）记录每一步合法动作；出题时把这局的动作轨迹在打开战斗日志的 `RunManager` 里重放，"
        "核对重放后的生命、格挡、敌人状态与原局面一致，再把最后一个回合（含结束回合）的日志逐行写进答案（“过程（引擎逐步记录）”），"
        "前面的回合写“略”；题库题的过程放 `steps_reference`。"),
        "",
        (f"- 训练手工题 {b['hand_train']} 条，其中带逐步过程 {b['hand_train_with_steps']} 条（其余是不需要走动作的规则题）；"
        f"题库手工题 {b['hand_exam']} 道，带过程 {b['hand_exam_with_steps']} 道，进阶10 {b['hand_exam_asc10']} 道。"),
        (f"- 审题（进阶10为主、玩家视角、无隐藏假设、关键点被考到、局面自然、不透题）逐条读过全部手工题：题库里同一局面有进阶10版本的进阶0题去掉 {b.get('exam_asc0_dropped_has_asc10', 0)} 道；"
        "题面完全相同的重复题在构建去重时去掉。"),
        ("- 自然局面：首领原生驱动为推进局面带的给能量遗物（添水、灵体外质），凡这局有回合花掉超过3点能量，题面自动按官方名与效果写进遗物列表；"
        "驱动用的大生命不写进题面，只用于“直接给出当前局面”的题；若题面叙述的是“一直只结束回合／每回合最多打N张／能不能打死”这类要靠正常生命撑不到的长期推进，"
        "这道题不进题库（训练里保留），清单如下："),
        *[f"  - {q}" for q in _moved()],
        "",
        "## 3. 第二批事件知识",
        "",
        ("选项文字按选项 id 从游戏本地化（v0.111.1）取：标题与说明代入引擎给出的变量（金额、伤害、牌名按术语表取中文名）；"
        "结果用夹具（铁甲战士初始牌组，生命40/80、金币300）在两个种子下实际选择，生命、最大生命、金币、牌组增删、遗物、药水、升级张数两次相同的写成确定值，不同的写成随机。"
        "沿用统一的9事件排除名单（`sim.env.EXCLUDED_EVENT_IDS`）。"),
        "",
        f"- {_j(r['events'])}（events＝有题的事件数，options＝出题的选项数，not_executable＝两次都没能执行到底的选项，如进入战斗）。",
        "- 题型：开局选项列表、选项效果（两种问法）、数值变化（数值作答）、按说明反查选项（选择题，训练与题库各一半）；题库标 `situation_in_train_by_design`（考记忆）。",
        "",
        "## 4. 结算时机补测",
        "",
        f"- 实测成立并出题：{_j(r['play_timing']['verified'])}；不适用：{_j(r['play_timing']['not_applicable'])}。",
        f"- 实测数据：{_j(r['play_timing']['evidence'])}。",
        "- 骇人头盔：带异蛇之眼（混乱随机耗能），全身撞击当前耗能2或3时有头盔比没有多4点伤害、耗能1时相同——格挡在打出时、全身撞击结算伤害之前到手；题面写出手里每张牌当前显示的耗能。",
        "- 封印王座：储君带天赋君权（开局3颗辉星）打出王座。需要N颗辉星的牌在只有N−1颗时不在合法动作里（费用在打出前判定，王座的1颗赶不上），与用户确认一致；刚好N颗时打出，先付N颗、王座再给1颗。两题成对，归 `exam_skill=play_timing`。",
        "- 音乐盒：手牌已满时打出本回合第一张攻击牌剑柄打击，先照常抽牌，复制品随后加入（满手进弃牌堆）——打出后生效。",
        "- 钢笔尖：第10张攻击牌本身双倍（双重打击两段都翻倍）——打出时生效。",
        f"- 训练 {r['play_timing']['train_rows']} 条、题库 {r['play_timing']['exam_items']} 道。",
        "",
        "## 5. 相近牌辨析",
        "",
        f"- 两张牌结果完全相同（差值为0）的题压到5%以内：{_j(r['similar_zero_diff'])}。",
        "",
        "## 自检",
        "",
    ]
    g = r["term_gate"]
    out += ["| 文件 | 条数 | 术语阻断级 | 占位文字 | 重复／中英混用标点 |", "| --- | ---: | ---: | --- | ---: |"]
    for k, v in g.items():
        out.append(f"| {k} | {v['records']} | {v['blocking_records']} | {_j(v['placeholders'])} | {v.get('dup_punct', 0)} |")
    sc = r["selfcheck"]
    out += [
        "",
        f"- 训练与题库题面逐字重复 {sc['train_exam_verbatim']}；选择题题面＋选项重复 {sc['choice_question_options_overlap']}；“事实×局面”重叠 {_j(sc['fact_situation_overlap'])}（核对 {_j(sc['fact_situation_checked'])}）。",
        f"- 与 robust_v1：题面逐字重合 {_j(sc['robust_verbatim_after_filter'])}，训练落在 robust 事实上 {sc['robust_fact_overlap']} 条；与 gold_v1：{_j(sc['gold_overlap_after_filter'])}。",
        ("- 挑战题组合（铁甲：精致折扇、苦无、手里剑、算盘、亮剑、妙计、放血、黑暗之拥、重振精神；静默：佩尔之血、准备背包、后空翻、侧步、华丽收场；初始遗物不计）：带永世沙漏时同套2件及以上、薄牌组（不超过15张）同套3件及以上、任何情况同套5件及以上，整条去掉。\n"
        f"- 挑战题组合：构建时去掉 {_j({k: v for k, v in r['challenge_combo_removed'].items() if k != 'examples'})}，去掉后 {_j(sc['challenge_combo_after_filter'])}。"),
        f"- 相近牌差值为0的占比：{_j(sc['similar_zero_diff_share'])}。",
        f"- 金标自评（严格／宽松）：{_j({k: f"{v['strict']}/{v['loose']}/{v['items']}，格式不一致{v['format_mismatch_count']}" for k, v in r['gold_self_eval'].items()})}。",
        f"- 过滤：{_j(r['filtered'])}。",
        "",
        "### 各题型的猜测基线与多数答案基线（`eval/exam_report.baselines`）",
        "",
        "| 题型 | 题数 | 猜测基线 | 多数答案基线 | 多数金标 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for k, v in r["baselines"]["by_question_type"].items():
        gb = v.get("guess")
        mj = v.get("majority")
        out.append(f"| {k} | {v['n']} | {'—' if gb is None else f'{gb * 100:.1f}%'} | {'—' if mj is None else f'{mj * 100:.1f}%'} | {_cell(_j(v.get("majority_answer")))} |")
    out += ["", "## 样例（各3条）", ""]
    for k, v in r["samples"].items():
        out += [f"- {k}（训练）"] + _samples(v)
    for k, v in r["exam_samples"].items():
        out += [f"- {k}（题库）"] + _samples(v)
    out += [
        "",
        "## 已知不足",
        "",
        f"- 联动组数没有达到每个首领与精英至少5组：实测成立的分布见上表（{_j(dict(sorted(per_boss.items())))}）；没有组的遭遇或不足5组的，原因是候选方向在引擎里交互项为0、依赖抽牌顺序，或局面需要很长的前置推进。",
        "- 联动题的局面为了控制手牌用了小牌组（5张左右）；需要3点以上能量的局面带添水／灵体外质，并在题面遗物列表里写明；你的生命上限不超过100。",
        ("- 联动方向里实测不成立或没做成的：呼唤×符文金字塔（结果依赖抽牌顺序，隐藏信息）；凋萎×燃烧契约×无惧疼痛（消耗凋萎与消耗别的牌给的格挡相同，交互为0）；瓦解×奥利哈钢（日志里没有瓦解的伤害行，判定不了）；"
        "瀑布巨兽爆炸×钨合金棍、衰朽×能量来源、心灵腐化×抽牌遗物（叠加只是相加，交互为0）；昏眩×出牌计数遗物、沙坑×上毒、魂缚锁链×固有／保留、帝皇蟹多段攻击（交互为0）没有出题。"),
        "- 首领手工题的逐步过程只写最后一个回合，前面的回合写“略”；没有走动作的规则题没有过程。训练里仍保留上面清单中靠异常生命推进的长期打法题（如牌组全是升级重锤的沙坑竞速）。",
        ("- 事件：先古之民（涅奥、欧洛巴斯等）与坦克斯的选项是随机赐福／随机武器，引擎不给本地化选项键、每局不同，未出题；建筑师是不在任何事件池里的剧情事件（出现条件恒为否，唯一选项“继续”无本地化键），不出题；"
        "药水的未来要求药水栏至少2瓶药水，夹具里放了火焰药水和格挡药水后已出题。进入战斗的选项、两次结果不同的量只写“随机”。夹具只用铁甲战士，角色专属结果未覆盖。"),
        "- 结算时机：刺破帷幕不适用“打出时／打出后”的问题；其余“只在打出后生效”的能力与遗物没有逐个实测。",
    ]
    return "\n".join(out) + "\n"


def write(report: Record) -> None:
    text = render(report)
    (OUT / "DATA_CARD.md").write_text(text)
    LOG.write_text(text)


__all__ = ["defaultdict", "render", "write"]
