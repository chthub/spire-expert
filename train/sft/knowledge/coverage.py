"""冻结知识预览的逐题事实覆盖与讲解选择题质量审计（仅 CPU、只读输入）。

运行：uv run python -m train.sft.knowledge.coverage
所有判定由下方显式事实规则给出；字符串校验仅验证引用存在，绝不用答案数字
匹配来推断覆盖。覆盖判断不读取 engine_documents、原始源码或facts；
质量报告可只读附加现有HTTP匿名探针，探针结果不改变原题标签。
"""

from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_INPUT = release_path('COVERAGE_OUTPUTS_SFT_KNOWLEDGE_PREVIEW_VALIDATION_INPUT', 'outputs/sft/knowledge-preview-validation/input')
DEFAULT_OUTPUT = release_path('COVERAGE_OUTPUTS_SFT_KNOWLEDGE_RETENTION_AUDIT', 'outputs/sft/knowledge-retention/audit')
FROZEN_SHA256 = {
    "qa.jsonl": "60a0c53b289cbdac5ac895472fc1f02968458fb2b9b681bb2dd9822cc86eba69",
    "entity_documents.jsonl": "4f3333aa880a8b4fe0fffbaaa551d933946a8e31a07a9454ab260546f2cc50a4",
    "exam.jsonl": "9ae2742316fb234913336431e6ba39ee9cc90a6bec5efd324a580d9f7b319272",
    "explanation_exam.jsonl": "fa331be9bb12dd1b6cac5a5bcda7e59f204663cceae49eaca51a14f4b1fb27c0",
}
LABELS = {
    "general/common_sense",
    "stem_cues",
    "implausible_distractors",
    "requires_specific_game_fact",
}

# 手工按实体语义登记：基础/升级数值、精确训练字段和独立推导式。
CARD_RULES = {
    "MEMENTO_MORI": (
        9,
        11,
        "基础伤害9，升级11；本回合每弃牌额外4，升级5",
        16,
        "11＋5×1＝16；升级系数及本回合条件均在 QA，不要求训练出现16这个答案",
    ),
    "PRECISE_CUT": (
        13,
        16,
        "基础伤害13，升级16；每张其他手牌减2",
        10,
        "16－2×3＝10；其他手牌数由题干给出，不把自身计入",
    ),
    "REAVE": (
        10,
        13,
        "v0.111.0基础伤害10，升级13；生成灵魂，升级生成灵魂+",
        11,
        "升级13＋力量2－格挡4＝11；力量加算和格挡扣减在跨实体训练 QA 已示范",
    ),
    "ANGER": (
        6,
        8,
        "基础伤害6，升级8；向弃牌堆加入一张此牌的复制品",
        5,
        "升级8＋力量1－格挡4＝5；不需要新增实体事实",
    ),
}
RELIC_RULES = {
    "BURNING_BLOOD": (
        6,
        80,
        "战斗胜利后回复6生命",
        "min(78＋6, 题干最大生命80)＝80；最大值限制是题干的上限语义，非另一个待记忆的实体事实",
    ),
    "ANCHOR": (
        10,
        18,
        "每场战斗开始获得10格挡",
        "10＋题干升级防御提供8＝18；格挡加算已有同实体训练应用题",
    ),
    "VAJRA": (
        1,
        6,
        "战斗开始获得1力量",
        "金刚杵1＋肌肉药水5＝6；两项实体事实及力量加算均有训练 QA",
    ),
    "BAG_OF_PREPARATION": (
        2,
        6,
        "首回合额外抽2张牌",
        "想抽5＋2＝7，但题干整副牌仅6张，首次实际最多6；采用题干有限牌数的普通资源上限推导，不要求训练复现6张夹具",
    ),
}
POTION_RULES = {
    "FLEX_POTION": (5, 9, "获得5力量，本回合结束失去5力量", "已有4＋新增5＝9"),
    "FIRE_POTION": (20, 7, "对敌人造成20伤害，受格挡抵扣", "20－题干格挡13＝7"),
    "DEXTERITY_POTION": (2, 6, "增加2敏捷，与已有敏捷加算", "已有4＋新增2＝6"),
    "BLOCK_POTION": (12, 21, "获得12格挡，与已有格挡加算", "已有9＋新增12＝21"),
    "STRENGTH_POTION": (2, 6, "增加2力量，与已有力量加算", "已有4＋新增2＝6"),
}
MONSTER_RULES = {
    "SHRINKER_BEETLE": (40, 8, 6, "A0—7生命38—40，A8起40—42；大啃A0—8为7，A9起8"),
    "NIBBIT": (
        44,
        13,
        11,
        "A0—7生命42—46，A8起44—48；顶撞A0—8为12，A9起13；切割格挡A8先变6，哈气A9才变3",
    ),
    "FUZZY_WURM_CRAWLER": (
        58,
        6,
        4,
        "A0—7生命55—57，A8起58—59；首次酸液黏球A0—8为4，A9起6",
    ),
    "LAGAVULIN_MATRIARCH": (233, 21, 19, "A0—7生命222，A8起233；斩击A0—8为19，A9起21"),
    "AEONGLASS": (
        535,
        26,
        24,
        "A0—7生命512，A8起535；消退A0—8为22，A9起26；眼部激光A9为每段12、两段",
    ),
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def training_text(row: dict[str, Any]) -> str:
    if row["sample_type"] == "qa":
        return "\n".join(
            message["content"] for message in row["prompt"] + row["completion"]
        )
    return row["text"]


def qa_id(entity: str, suffix: str) -> str:
    return f"train/{entity}/{suffix}"


def short_claim(row: dict[str, Any]) -> str:
    return row["completion"][-1]["content"]


def evidence(
    row: dict[str, Any], source_file: str, line: int, quote: str
) -> dict[str, Any]:
    text = training_text(row)
    if not quote or quote not in text:
        raise ValueError(f"引用不是实际训练文本的连续片段: {row['id']}: {quote!r}")
    return {
        "id": row["id"],
        "file": source_file,
        "jsonl_line": line,
        "entity_id": row["metadata"]["entity_id"],
        "quote": quote,
        "text_line_start": text[: text.index(quote)].count("\n") + 1,
    }


# 34个训练实体讲解题＋8个public_engine题全部逐题指定，未用答案反查数字。
# qa/doc 引用为支持的部分事实；a 项即使有部分证据仍保留明确未覆盖事实。
EXPLANATION_RULES: dict[str, dict[str, Any]] = {}


def explanation_rule(
    claim: str,
    coverage: str,
    facts: str,
    qa: list[tuple[str, str]],
    docs: list[tuple[str, str]],
    rationale: str,
    missing: str | None = None,
    kind: str = "application",
    *,
    gap_qa: str | None = None,
) -> None:
    EXPLANATION_RULES[f"explanation/{claim}/exam"] = {
        "coverage": coverage,
        "needed_facts": facts.split("；"),
        "qa": qa,
        "docs": docs,
        "rationale": rationale,
        "missing_fact": missing,
        "fact_mode": kind,
        "qa_missing_fact": gap_qa or missing,
    }


def q(entity: str, suffix: str) -> tuple[str, str]:
    return entity, suffix


explanation_rule(
    "memento_discard_events",
    "c",
    "铭记死亡只按本回合弃牌数加伤；题干明确没有弃牌",
    [q("MEMENTO_MORI", "point/0")],
    [
        (
            "MEMENTO_MORI",
            "let discarded = i32::from(state.combat_log.cards_discarded_this_turn);",
        )
    ],
    "题干已明确没有弃牌，计数为0；不需要另补正常出牌/消耗的引擎事件定义。该题不能单独检验模型是否真正知道事件边界。",
)
explanation_rule(
    "memento_turn_reset",
    "c",
    "只数本回合弃牌；上回合三张不计，本回合零张",
    [q("MEMENTO_MORI", "point/0")],
    [("MEMENTO_MORI", "本回合每丢弃过一张牌，则增加4点额外伤害。")],
    "训练明确限定本回合；时间集合改变后的计数属于直接应用，不把未训练相同三张例子算缺口。",
)
explanation_rule(
    "precise_other_cards",
    "c",
    "每张其他手牌减伤，不限牌型；三张手牌扣除精确切击自身剩两张",
    [q("PRECISE_CUT", "intro/0"), q("PRECISE_CUT", "application/0")],
    [
        (
            "PRECISE_CUT",
            "i32::try_from(state.player.hand.len()).unwrap_or(i32::MAX) - i32::from(in_hand);",
        )
    ],
    "其他手牌不限攻击/技能，训练已有扣除自身的二牌示例；三牌是计数应用。",
)
explanation_rule(
    "precise_signed_before_strength",
    "a",
    "基础13，八张其他手牌各减2得到-3；负中间值保留到力量+5之后，不先钳到0",
    [q("PRECISE_CUT", "point/0"), q("REAVE", "application/0")],
    [
        (
            "PRECISE_CUT",
            "card.base_damage\n        .saturating_sub(2_i32.saturating_mul(hand_count))",
        ),
        (
            "VAJRA",
            "if owner == Some(ctx.dealer) && ctx.props.is_powered() {\n                power.amount\n            } else {\n                0\n            }",
        ),
    ],
    "QA 只演示非负牌面和力量加算。实体源码的 i32 运算证明 preview 可为-3，Strength hook 证明 powered 伤害可加力量；但实际训练文本没有 resolving_preview/deal_damage_player_to_enemy 到伤害钳零的内部调用顺序，无法排除中间先钳零后加5的选项。不能以外部引擎知识补齐。",
    "负牌面中间值进入伤害流水线时，在加力量前不会被钳到0；实体摘录未含该顺序的实现或说明。",
)
explanation_rule(
    "reave_random_draw_position",
    "c",
    "生成灵魂随机插入抽牌堆，可在顶部/中间/底部",
    [q("REAVE", "hidden")],
    [("REAVE", "spawn_card_into_draw_pile_random_position(state, soul)")],
    "训练 hidden QA 直接给出完整位置规则。",
    kind="direct",
)
explanation_rule(
    "reave_soul_upgrade",
    "c",
    "升级剥夺生成灵魂+，生成时已升级",
    [q("REAVE", "intro/0"), q("REAVE", "point/2")],
    [("REAVE", "soul.upgraded = upgrade_souls;")],
    "QA 已写将一张灵魂+加入抽牌堆，生成状态直接覆盖，无须等抽到。",
    kind="direct",
)
explanation_rule(
    "anger_copy_upgrade",
    "c",
    "升级愤怒生成此牌的复制品；复制保留被复制牌的升级状态",
    [q("ANGER", "intro/0")],
    [
        (
            "ANGER",
            "if let Some(template) = sts2_core::card_effects::resolving_card_inst(state).copied() {\n        let _ = spawn_card_into_pile(state, template, PileKind::Discard);",
        )
    ],
    "升级后的描述仍称此牌的复制品，版本保留是复制语义的直接应用；源码复制当前实例作佐证，不能只因 QA 没逐字写保持升级就算缺口。",
)
explanation_rule(
    "echo_stacks_widen_window",
    "b",
    "两层回响使前两张各追加一次；第三张不追加，重放不递归乘层数",
    [q("ECHO_FORM", "intro/0"), q("ECHO_FORM", "application/0")],
    [
        (
            "ECHO_FORM",
            "i64::from(first_in_series_before) < i64::from(echo_form_amount_at_play_start)",
        ),
        ("ECHO_FORM", "if echo_this_card && !echo_done {"),
    ],
    "QA 只有单层第一张两次及层数1+1，没有说明两层扩宽首N张窗口。实体训练文本有比较序号与层数及一次重放守卫，可推导2/2/1。",
    gap_qa="多层回响扩大首N张窗口，每张只额外重放一次；QA 只有单层描述和层数加算。",
)
explanation_rule(
    "echo_no_self_retroactive",
    "b",
    "回响资格使用出牌开始时层数快照；首次打出自身前层数零，因此只获得一层",
    [q("ECHO_FORM", "point/2")],
    [
        (
            "ECHO_FORM",
            "let echo_form_amount_at_play_start =\n        state.player_power_amount(crate::PowerKind::EchoForm).max(0);",
        ),
        (
            "ECHO_FORM",
            "i64::from(first_in_series_before) < i64::from(echo_form_amount_at_play_start)",
        ),
    ],
    "QA 写每张回响获得1层，但未排除首次自重放；play-start 快照在实体代码文本，故只代码配置覆盖。",
    gap_qa="回响追加播放资格按出牌前快照决定，不追溯本牌新获得的回响。",
)
explanation_rule(
    "flex_reverts_only_temporary",
    "c",
    "回合末仅扣回肌肉药水自己的临时力量数量，不重置总力量",
    [q("FLEX_POTION", "intro/0"), q("FLEX_POTION", "hidden")],
    [("FLEX_POTION", "amount: -power.amount,")],
    "QA 获得5、回合末失去5及这部分临时力量会扣回已覆盖；不是必须出现与题干完全相同的措辞。",
    kind="direct",
)
explanation_rule(
    "fire_respects_block",
    "c",
    "火焰药水20伤害消耗敌人格挡；格挡25吸收20后剩5，生命不减",
    [q("FIRE_POTION", "point/0"), q("FIRE_POTION", "application/0")],
    [("FIRE_POTION", "造成20点伤害。")],
    "训练应用题已明确20伤害受6格挡抵消；把题干格挡替换成25，按伤害/格挡非负剩余量算即可。",
)
explanation_rule(
    "fire_ignores_strength",
    "b",
    "火焰药水造成20点UNPOWERED伤害；力量只修正powered伤害",
    [q("FIRE_POTION", "point/0")],
    [
        ("FIRE_POTION", "ValueProps::UNPOWERED"),
        (
            "VAJRA",
            "if owner == Some(ctx.dealer) && ctx.props.is_powered() {\n                power.amount\n            } else {\n                0\n            }",
        ),
    ],
    "QA 的无力量伤害20不能证明有力量仍20。火焰实体的 UNPOWERED 与金刚杵实体附带 Strength hook 共同覆盖，跨实体引用而未读 engine 文档。",
    gap_qa="火焰药水不受力量加成；训练 QA 只给无力量情形。",
)
explanation_rule(
    "dexterity_adds_to_existing",
    "c",
    "敏捷药水增加2敏捷；与现有4相加得到6",
    [q("DEXTERITY_POTION", "point/0"), q("DEXTERITY_POTION", "application/0")],
    [("DEXTERITY_POTION", "PowerKind::Dexterity, 2")],
    "训练已有2+2加算示例；改成4+2是应用。",
)
explanation_rule(
    "block_ignores_dexterity_frail",
    "a",
    "格挡药水基础12；敏捷与脆弱都不修正UNPOWERED格挡",
    [q("BLOCK_POTION", "point/0")],
    [
        ("BLOCK_POTION", "props: ValueProps::MOVE.union(ValueProps::UNPOWERED),"),
        ("BLOCK_POTION", "let final_block = hooks::modify_block(state, 12, &ctx);"),
    ],
    "训练实体仅显示 UNPOWERED 标志和 modify_block 调用，198 QA/20文档均未包含 Dexterity/Frail 的格挡修改分支，无法仅凭标志名称证明两种状态都被忽略。Strength 的 powered 条件不能替代 Dexterity/Frail 的规则。",
    "敏捷和脆弱对格挡的修改都只适用于powered值；训练中没有二者在modify_block中的条件或免疫说明。",
)
explanation_rule(
    "strength_adds_to_existing",
    "c",
    "力量药水增加2力量；与现有4相加得到6",
    [q("STRENGTH_POTION", "point/0"), q("STRENGTH_POTION", "application/0")],
    [("STRENGTH_POTION", "PowerKind::Strength, 2")],
    "训练已有2+2加算示例；改成4+2是应用。",
)
explanation_rule(
    "mummified_hand_paid_priority",
    "c",
    "优先候选为基础正费且当前收费；1费防御优先于0费愤怒",
    [q("MUMMIFIED_HAND", "point/0"), q("MUMMIFIED_HAND", "hidden")],
    [("MUMMIFIED_HAND", ".filter(|u| is_favorable(u) && costs_now(u))")],
    "正常无修正状态直接套用训练 QA 的首个非空池顺序。",
)
explanation_rule(
    "mummified_hand_turn_expiry",
    "c",
    "干瘪之手免费效果限本回合或到该牌打出，不永久改基础费",
    [q("MUMMIFIED_HAND", "intro/0"), q("MUMMIFIED_HAND", "point/1")],
    [("MUMMIFIED_HAND", "card.set_to_free_this_turn();")],
    "本回合免费及持续范围已明确；回合结束失效是时间限制的直接应用。",
)
explanation_rule(
    "mummified_hand_global_surcharge",
    "c",
    "局部免费仍经过全局费用修正；免费0加全局1需1能量",
    [q("MUMMIFIED_HAND", "point/1")],
    [("MUMMIFIED_HAND", "card.set_to_free_this_turn();")],
    "QA 明文仍经过全局费用修正，足以推导0+1，不能因实体片段未附全局费用函数就判缺失。",
)
explanation_rule(
    "burning_blood_victory_heal",
    "c",
    "燃烧之血胜利后回复6生命；70加6为76",
    [q("BURNING_BLOOD", "point/0"), q("BURNING_BLOOD", "application/0")],
    [("BURNING_BLOOD", "state.creature_heal(uid, 6);")],
    "与训练应用题生命70/上限80/击败最后敌人夹具相同，结果76直接有。",
)
explanation_rule(
    "anchor_opening_block",
    "c",
    "锚只在战斗开始获得10格挡",
    [q("ANCHOR", "point/0"), q("ANCHOR", "intro/0")],
    [("ANCHOR", "register_before_combat_start(")],
    "训练明文触发时点，不混同每回合或受击时触发。",
    kind="direct",
)
explanation_rule(
    "vajra_opening_strength",
    "c",
    "金刚杵战斗开始获得1力量",
    [q("VAJRA", "point/0")],
    [("VAJRA", "在每场战斗开始时，获得1点力量。")],
    "训练直接覆盖触发条件和增量。",
    kind="direct",
)
explanation_rule(
    "bag_first_turn_only",
    "c",
    "准备背包第一回合多抽2，后续回合无此增量；题干第二回合原抽5",
    [q("BAG_OF_PREPARATION", "point/0")],
    [
        (
            "BAG_OF_PREPARATION",
            "if state.turn_number() == 1 {\n        current_draw + 2\n    } else {\n        current_draw\n    }",
        )
    ],
    "QA 明确第一回合多抽，不需另记第二回合5这个输入值。",
)
explanation_rule(
    "shrinker_infinite_duration",
    "b",
    "甲虫施加Shrink的amount=-1；负层数回合tick直接返回不递减；施加者存活",
    [q("SHRINKER_BEETLE", "intro/0")],
    [
        ("SHRINKER_BEETLE", "kind: PowerKind::Shrink,\n        amount: -1,"),
        (
            "SHRINKER_BEETLE",
            "if power.amount < 0 {\n                return None;\n            }",
        ),
    ],
    "QA 仅说明施加缩小，未说明持续时间。源码中的负值哨兵和不递减条件覆盖等待一回合仍存在；死亡移除分支不适用于题干甲虫存活。",
    gap_qa="缩小的负层数表示不随回合tick递减；QA 没有持续时间。",
)
explanation_rule(
    "shrinker_birth_hp",
    "c",
    "单人A8缩小甲虫生命40—42，生命阈值是A8非A9",
    [q("SHRINKER_BEETLE", "point/0")],
    [("SHRINKER_BEETLE", "| 初始生命 | 38—40点 | 40—42点 | 40—42点 |")],
    "训练 QA 直接给出进阶区间，不能混用攻击伤害A9的阈值。",
    kind="direct",
)
explanation_rule(
    "nibbit_hiss_strength",
    "c",
    "哈气每次增加力量；A0—8加2，A9起才加3",
    [q("NIBBIT", "intro/0")],
    [("NIBBIT", '(MonsterKind::Nibbit, "HISS", PowerKind::Strength, 2, 3)')],
    "QA 把哈气写成使自身增加2点力量，在进阶9起改3，已是通用动作规则，不只首次。A8血量和格挡提高不使哈气提前提高。",
)
explanation_rule(
    "nibbit_birth_hp",
    "c",
    "A8小啃兽生命44—48的整数范围，包含中间值",
    [q("NIBBIT", "point/0")],
    [("NIBBIT", "| 初始生命 | 42—46点 | 44—48点 | 44—48点 |")],
    "数值范围的通常语义包含中间整数；QA 已给完整端点，未要求训练列出每个整数。",
    kind="direct",
)
explanation_rule(
    "fuzzy_inhale_strength",
    "c",
    "吸入使自身增加7力量，不覆盖已有力量；第二次仍使用同一动作规则",
    [q("FUZZY_WURM_CRAWLER", "intro/0")],
    [("FUZZY_WURM_CRAWLER", "effect: fuzzy_wurm_inhale_effect,")],
    "QA 写通用的吸入使自身增加7点力量，而非只第一次。不能因实体表的首次测量标题而忽略实际 QA 的通用规则。",
)
explanation_rule(
    "fuzzy_acid_base_damage",
    "c",
    "A9酸液黏球基础6；力量额外加14，不已含在基础里",
    [q("FUZZY_WURM_CRAWLER", "intro/0"), q("FUZZY_WURM_CRAWLER", "application/0")],
    [("FUZZY_WURM_CRAWLER", "| “酸液黏球”的每段基础伤害 | 4点 | 4点 | 6点 |")],
    "训练已示范基础伤害+力量-格挡；选择A9基础6后，6+14=20，无缺失事实。",
)
explanation_rule(
    "lagavulin_natural_sleep",
    "b",
    "初始沉睡3；沉睡行动后递减并检查后续状态；第三次仍睡，第四次才斩击",
    [q("LAGAVULIN_MATRIARCH", "intro/0")],
    [
        ("LAGAVULIN_MATRIARCH", 'mv("SLEEP", smallvec![Intent::Sleep], "SLEEP_CHECK")'),
        (
            "LAGAVULIN_MATRIARCH",
            'cb_owner(lagavulin_asleep, "SLEEP"),\n                cb(always_true, "SLASH"),',
        ),
        ("LAGAVULIN_MATRIARCH", "pow.amount = pow.amount.saturating_sub(1);"),
    ],
    "QA 有3层及首次睡眠回合末减1，但没给睡眠检查状态转移。实体文本的 SLEEP→SLEEP_CHECK、仍睡条件和递减可作顺序推导；不能把3层直接误解释为第三次开始就斩击。",
    gap_qa="自然睡醒的SLEEP/SLEEP_CHECK/SLASH行动顺序，特别是第三次行动仍睡、下一次才斩击。",
)
explanation_rule(
    "lagavulin_damage_wake",
    "b",
    "只有未被格挡的实际伤害唤醒；唤醒进入WAKE_UP_MOVE眩晕，随后SLASH",
    [q("LAGAVULIN_MATRIARCH", "intro/0")],
    [
        ("LAGAVULIN_MATRIARCH", "fn asleep_wake_on_unblocked_damage("),
        ("LAGAVULIN_MATRIARCH", 'mv("WAKE_UP_MOVE", smallvec![Intent::Stun], "SLASH")'),
    ],
    "QA 的受伤唤醒时眩晕提供部分事实，未给随后斩击的转移和明确的未穿透/穿透区分。实体具名唤醒函数和眩晕→斩击状态机补齐。",
    gap_qa="完全格挡不唤醒，以及受实际伤害后眩晕→斩击的完整分支顺序。",
)
explanation_rule(
    "lagavulin_birth_hp",
    "c",
    "初始生命A0—7为222，A8起为233",
    [q("LAGAVULIN_MATRIARCH", "point/0")],
    [("LAGAVULIN_MATRIARCH", "| 初始生命 | 222点 | 233点 | 233点 |")],
    "生命阈值A8直接在QA，非攻击伤害A9。",
    kind="direct",
)
explanation_rule(
    "aeonglass_increasing_strength",
    "b",
    "A9加大力度基础增量4；每次使用前已有次数加到本次增量，第二次4+1=5",
    [q("AEONGLASS", "intro/0")],
    [
        ("AEONGLASS", "let count_before = aeonglass_wither_upgrade_count(state);"),
        ("AEONGLASS", "let count_after = count_before + 1;"),
        ("AEONGLASS", "base_strength + count_before,"),
    ],
    "QA 明确仅首次A9增加4，未陈述随使用次数递增。实体生产代码维护计数并用base_strength+count_before，第二次为5；不是力量总量设为5。",
    gap_qa="加大力度每次的力量增量随先前使用次数加1；QA只描述首次增量。",
)
explanation_rule(
    "aeonglass_laser_strength_per_hit",
    "c",
    "A9眼部激光每段基础12，共两段；每段分别加7力量",
    [q("AEONGLASS", "intro/0"), q("AEONGLASS", "application/0")],
    [
        ("AEONGLASS", "| “眼部激光”的每段基础伤害 | 11点 | 11点 | 12点 |"),
        ("AEONGLASS", "| “眼部激光”的攻击段数 | 2段 | 2段 | 2段 |"),
    ],
    "QA 写2×12基础伤害且示范基础+力量；逐段应用既有规则得到2×(12+7)=38，不把跨两段计算本身当事实缺失。",
)
explanation_rule(
    "aeonglass_birth_hp",
    "c",
    "永世沙漏A0—7生命512，A8起固定535",
    [q("AEONGLASS", "point/0")],
    [("AEONGLASS", "| 初始生命 | 512点 | 535点 | 535点 |")],
    "完整进阶区间在QA；可排除把A8生命提升错当A9或所有进阶535。",
    kind="direct",
)

explanation_rule(
    "engine.damage.strength_before_multipliers",
    "a",
    "攻击基础6先加力量3；易伤倍率1.5；最终向下取整为13",
    [q("REAVE", "application/0")],
    [
        (
            "VAJRA",
            "if owner == Some(ctx.dealer) && ctx.props.is_powered() {\n                power.amount\n            } else {\n                0\n            }",
        )
    ],
    "实际QA支持攻击加力量，但198QA/20实体文档均未给易伤1.5倍、力量与乘区先后或最终取整规则，不能使用未入训engine文档补齐。",
    "易伤的1.5倍、加力量后乘倍率以及向下取整顺序未出现在本轮训练文本。",
)
explanation_rule(
    "engine.damage.single_floor",
    "a",
    "虚弱0.75与易伤1.5相乘；合并乘区后只向下取整一次",
    [],
    [],
    "QA与实体文档均无虚弱/易伤倍率及单次取整流水线；训练中普通加减法不足以决定9变10还是中间取整变9。",
    "虚弱0.75、易伤1.5及合并相乘后一次向下取整的专有规则全部未覆盖。",
)
explanation_rule(
    "engine.damage.block_after_modifiers",
    "c",
    "普通伤害被格挡吸收；伤害10小于格挡12，生命损失0，格挡余2",
    [q("FIRE_POTION", "application/0"), q("SHRINKER_BEETLE", "application/0")],
    [
        (
            "BLOCK_POTION",
            "state.player.block = state.player.block.saturating_add(final_block);",
        )
    ],
    "训练QA分别演示药水20−格挡6和普通攻击7+力量2−格挡3，已给伤害受格挡吸收的基础规则；题干已算完所有倍率/取整，按吸收量min(10,12)=10得生命0、余格挡2。依据是实际训练的抵扣规则及题干，不以未训练倍率或外部常识补充。",
)
explanation_rule(
    "engine.status.strength_addition",
    "c",
    "肌肉药水每瓶+5力量，和现有力量加算；两瓶连续饮用规则不变",
    [q("FLEX_POTION", "intro/0"), q("FLEX_POTION", "application/0")],
    [("FLEX_POTION", "apply_power_to_creature(state, uid, PowerKind::Strength, 5);")],
    "药水+5和已有2+新增5的加算都在实际QA；将现有值换3、重复相同操作两次，3+5+5=13。",
)
explanation_rule(
    "engine.status.flex_revert",
    "c",
    "每瓶肌肉药水临时+5并在回合末失去该5；不会扣掉原有3力量",
    [
        q("FLEX_POTION", "intro/0"),
        q("FLEX_POTION", "hidden"),
        q("FLEX_POTION", "application/0"),
    ],
    [("FLEX_POTION", "amount: -power.amount,")],
    "实际QA明说获得5、回合结束失去5及仅这部分临时力量扣回；两次应用得到3+5+5−5−5=3，不需要engine文档。",
)
explanation_rule(
    "engine.play.echo_snapshot",
    "c",
    "已有一层且本回合追加播放用过时，再正常打回响获得一层，总计两层",
    [q("ECHO_FORM", "application/0"), q("ECHO_FORM", "point/2")],
    [("ECHO_FORM", "apply_power_to_player(state, PowerKind::EchoForm, 1);")],
    "实际训练应用QA与本题条件等价，并直接回答1+1=2；无需用engine题标题中的snapshot代替事实审查。",
)
explanation_rule(
    "engine.play.echo_first_n",
    "b",
    "两层回响使首两张各追加一次，第三张无追加",
    [q("ECHO_FORM", "intro/0"), q("ECHO_FORM", "application/0")],
    [
        (
            "ECHO_FORM",
            "i64::from(first_in_series_before) < i64::from(echo_form_amount_at_play_start)",
        ),
        ("ECHO_FORM", "if echo_this_card && !echo_done {"),
    ],
    "与训练实体的echo_stacks_widen_window讲解题同一规则；实际实体文档内已含首N张比较和单次重放守卫，所以code配置覆盖，qa_only未覆盖。",
    gap_qa="两层回响扩大首N张窗口，每张只额外重放一次；QA只有单层描述和层数加算。",
)
explanation_rule(
    "engine.play.echo_turn_reset",
    "c",
    "一层回响每回合第一张额外打一次，上一回合使用不消耗本回合资格",
    [q("ECHO_FORM", "intro/0")],
    [
        (
            "ECHO_FORM",
            "state.player.cards_first_in_series_this_turn = 0;\n\n    reset_echo_form_series_tally(state);",
        )
    ],
    "实际训练QA明确每回合第一张打两次，按时间范围直接推导新回合2/1/1；无需额外engine文档证明跨回合重置。",
)

# 独立于事实覆盖的42题选择题质量判定。每行显式解释全部干扰项，
# 不以答案字母位置、长度、旧metadata.review中的字母作判定。
QUALITY_RULES: dict[str, dict[str, Any]] = {}


def quality(
    claim: str,
    primary: str,
    tags: str,
    why: str,
    option_notes: str,
    *,
    value: str = "有效的实体规则记忆或应用题；部分错误选项较弱不等于能绕过关键事实。",
) -> None:
    QUALITY_RULES[f"explanation/{claim}/exam"] = {
        "primary_label": primary,
        "labels": list(dict.fromkeys([primary] + tags.split())),
        "rationale": why,
        "option_notes": option_notes.split("|"),
        "pedagogical_note": value,
    }


S = "requires_specific_game_fact"
I = "implausible_distractors"
G = "general/common_sense"
T = "stem_cues"
quality(
    "memento_discard_events",
    T,
    G,
    "题干直接说没有弃牌，问弃牌加成次数，零次不要求区分游戏事件。",
    "A：把两次离手改称弃牌，与没有弃牌冲突。|B：零次，直接遵从题干，正确。|C：把出牌入弃牌堆等同弃牌，违反已给条件。|D：把消耗改称弃牌，同样违反已给条件。",
    value="可作题干一致性控制题；检验出牌/消耗是否算弃牌的区分力不足。",
)
quality(
    "memento_turn_reset",
    S,
    T,
    "题干对比上回合与本回合提供方向线索，但必须知道铭记死亡只按本回合计数；累计战斗或牌堆规则在其他游戏并不荒谬。",
    "A：战斗累计是可理解的窗口混淆，需知道本回合规则才能排除。|B：本回合未弃，零张正确。|C：误沿用上回合三张，是自然时间窗口错误。|D：误用牌堆大小，需区分事件计数与容器。",
)
quality(
    "precise_other_cards",
    S,
    I,
    "关键是减伤数其他手牌而非全部手牌；A/B凭空添加牌型或同名限制较弱，C把自身计入仍是合理误区。",
    "A：凭空只数技能，题干没有这种限制，较易排除。|B：凭空只数同名牌，限制过窄，较易排除。|C：三张含自身，是有诊断意义的计数错误。|D：排除自身后的两张正确。",
)
quality(
    "precise_signed_before_strength",
    S,
    I,
    "必须知道负牌面在加力量前不被钳零；A与D是实质顺序竞争，不能只靠普通减法知道引擎是否先截断。",
    "A：先钳零再加力量得5，是有意义的流水线干扰。|B：负牌面完全忽略力量得0，规则臆设但代表常见截断误解。|C：力量取消整项减伤得18，无合理加算依据，弱。|D：13−16+5=2，保留负中间值正确。",
)
quality(
    "reave_random_draw_position",
    S,
    "",
    "四个位置策略均可以是卡牌游戏设计；需要记住剥夺的随机插入规则。",
    "A：随机位置正确。|B：固定底部是合理的不同插入策略，不能常识排除。|C：直接入手是另一种合理卡牌效果，需查实体。|D：固定顶部同样是合理设计，需查实体。",
)
quality(
    "reave_soul_upgrade",
    S,
    I,
    "升级只加伤害而不改变产物是合理竞争选项B；C/D延迟或随机升级缺少提示，较弱，但不能仅靠它们排除B。",
    "A：生成时已升级正确。|B：升级只影响攻击在其他牌上合理，需要灵魂+事实排除。|C：抽到才升级凭空引入延迟机制，弱。|D：随机是否升级没有随机提示，弱。",
)
quality(
    "anger_copy_upgrade",
    G,
    I,
    "题干说升级愤怒的复制牌，普通复制语义倾向保留当前升级状态，无须记伤害数值；仍依赖游戏未定义复制例外。",
    "A：恢复基础版不符合普通复制当前对象的含义。|B：保持升级符合复制语义，正确。|C：只本回合升级额外引入时限，无题干依据，弱。|D：再打出才升级额外引入门槛，无依据，弱。",
    value="复制不变量的基础应用题，有教学价值；对专有数值记忆的检验较弱，不能据此判坏题。",
)
quality(
    "echo_stacks_widen_window",
    S,
    "",
    "两层究竟扩大窗口、增加每张次数还是整回合全重放都合理，需要具体叠层规则。",
    "A：前两张各两次、第三张一次正确。|B：把层数变为首张三次，是合理叠层误解。|C：窗口及次数双重叠加，能诊断叠层误解。|D：把两层当全回合持续重放，需窗口规则排除。",
)
quality(
    "echo_no_self_retroactive",
    S,
    I,
    "能否立即复制自身取决于取快照时点；A与C有实质竞争，常识不能排除自触发。",
    "A：自重放得两层，需出牌前快照规则排除。|B：宣称递归却只三层，终止条件不清，较弱。|C：新效果不追溯自身，一层正确。|D：延迟到下回合才加层是另一种可能机制，需要实体即时加层事实排除。",
)
quality(
    "flex_reverts_only_temporary",
    S,
    I,
    "扣回临时增量和恢复饮用前总值是两种不同机制；A/C在有其他力量变化时不同，需具体规则。",
    "A：保存并恢复旧总值并非不可能，需知道是减增量。|B：完全不扣回违背临时增益的通常预期，但题干未直接给临时定义。|C：按自身增量扣回正确。|D：总力量清零与仅自己的效果不协调，容易排除。",
)
quality(
    "fire_respects_block",
    S,
    I,
    "需要知道火焰药水20伤害且不穿透格挡；算25−20很简单，不使规则应用无效。",
    "A：吸收20剩5格挡、无生命损失正确。|B：把格挡盈余5当生命损失，是弱的符号错误。|C：不消耗格挡，需知道普通伤害消耗格挡才能排除。|D：等同无视格挡，某些伤害机制可如此，需药水规则排除。",
)
quality(
    "fire_ignores_strength",
    S,
    I,
    "力量是否加到药水是专有规则，A30与D20的竞争真实存在；B/C较弱不能消除这项需求。",
    "A：20+10是常见误用力量规则，合理干扰。|B：力量10让伤害翻倍没有比例依据，弱。|C：用力量替代基础伤害无依据，弱。|D：无力量加成的20正确。",
)
quality(
    "dexterity_adds_to_existing",
    I,
    G + " " + S,
    "选项同时泄露药水数值2；其余三项分别覆盖、拒绝叠加、翻倍，用通常增加属性的加法即可优先选6。严格独立作答仍需知道药水给2。",
    "A：2点解释为覆盖，和通常新增属性语义不符。|B：已有就不能增加，凭空引入不可叠加条件。|C：4+2=6正确，选项直接提供新增2。|D：把原值翻倍，凭空更换为乘法。",
    value="基础加算训练有价值；干扰项都更改操作语义，选择题分数不能单独证明记住药水数值。",
)
quality(
    "block_ignores_dexterity_frail",
    S,
    "",
    "四选项区分敏捷加算、脆弱乘区及两者都不适用，不能从普通逻辑断言药水免疫这些修正。",
    "A：12且忽略两状态正确。|B：12+5=17是合理的敏捷误用。|C：只用脆弱0.75得到9，合理单因素错误。|D：17×0.75后四舍五入13，混合修正/取整错误，仍有诊断价值。",
)
quality(
    "strength_adds_to_existing",
    I,
    G + " " + S,
    "与敏捷题同构：选项泄露新增2，三个干扰项靠覆盖、不能叠加和翻倍造错，普通加算习惯可猜6。严格独立作答仍需药水的2。",
    "A：已有力量就不能增加，臆造限制。|B：把4翻倍成8，臆造乘法。|C：用2覆盖4，臆造替换规则。|D：4+2=6正确，选项已给新增量。",
    value="有效的加算控制题；难以区分记忆正确数值与根据操作语义排除。",
)
quality(
    "mummified_hand_paid_priority",
    S,
    I,
    "优先收费牌还是均匀随机是实质区别；C/D较弱，仍需要隐藏候选优先规则才能在A/B中选择。",
    "A：正费防御入首个候选池正确。|B：等概率符合表面随机描述，是强干扰。|C：优先免费牌无收益且无提示，较弱但不是逻辑不可能。|D：两张同时免费违反通常单张随机效果，较弱。",
)
quality(
    "mummified_hand_turn_expiry",
    T,
    G,
    "题干已两次限定本回合免费/回合结束，B直接复述时限；无需记住更细的费用实现。",
    "A：永久且跨战斗明显超出本回合。|B：回合结束失效正确。|C：直到打出忽略已给本回合上限。|D：整场战斗超出本回合。",
    value="适合作时限语义应用；题干已告知关键限制，对遗物知识记忆的独立检验较弱。",
)
quality(
    "mummified_hand_global_surcharge",
    S,
    T + " " + I,
    "局部与全局措辞暗示先局部后全局，但游戏也可能规定免费覆盖全局；A/B仍需费用优先级事实。",
    "A：局部0再全局+1正确。|B：免费盖过全局是合理竞争机制。|C：完全忽略免费修正较弱，但代表原价直接加费错误。|D：把两种修正视为不能共存，没有依据，弱。",
)
quality(
    "burning_blood_victory_heal",
    I,
    S,
    "A/B/C重复76使回复6间接显露；B/C又更换题干胜利这一触发条件，D独自改10。可用选项结构猜A，但单看题干不能推出回复6。",
    "A：70+6=76且按胜利结算正确。|B：回答每回合触发，偏离本题战斗胜利条件且增添频率。|C：改成每杀一敌立即回复，偏离胜利条件。|D：80需回复10，逻辑上可能，必须靠真实数值或三项共同76的结构线索排除。",
    value="数值和胜利时点都是有效知识；建议把所有选项固定为本次胜利后的生命值，减少结构提示。",
)
quality(
    "anchor_opening_block",
    S,
    "",
    "战斗开始、每回合开始、受击、技能触发在遗物设计中均可能，需要记锚的时点。",
    "A：战斗开始10正确。|B：每回合10是可能的另一遗物效果。|C：首次受击后10也是合理触发设计。|D：首次技能后10也是合理触发设计。",
)
quality(
    "vajra_opening_strength",
    S,
    "",
    "各项都是可能存在的力量遗物触发方式，名称本身不揭示时点。",
    "A：每场开局加1正确。|B：每回合加1不同但合理。|C：每攻击加1不同但合理。|D：首回合首击临时+1是合理的窄窗口效果，需要真实规则排除。",
)
quality(
    "bag_first_turn_only",
    S,
    I,
    "首回合限定与每回合额外抽是实质区别；C衰减、D扣回较弱，但A/B无法仅常识区分。",
    "A：第二回合仍5正确。|B：每回合加2到7是合理误区。|C：以后只加1无规则提示，弱。|D：扣回前一回合抽牌无通常依据，弱。",
)
quality(
    "shrinker_infinite_duration",
    S,
    "",
    "永久至施加者死亡、回合递减、下张牌、敌人下次攻击都可以是减益持续机制，需专有规则。",
    "A：不按回合递减正确。|B：每回合减一是常见状态机制，合理干扰。|C：仅下一张牌也属合理设计。|D：下次敌人攻击后解除也属可能的触发期限。",
)
quality(
    "shrinker_birth_hp",
    S,
    "",
    "A8阈值和40—42范围无法从题干或常识算出；范围与固定值干扰有意义。",
    "A：40—42正确。|B：误把HP阈值延迟到A9，有诊断价值。|C：用范围下限40当固定值，合理误区。|D：用上限42当固定值，合理误区。",
)
quality(
    "nibbit_hiss_strength",
    S,
    I,
    "必须区分A8生命/格挡强化与A9力量强化；正确2与干扰3构成关键事实竞争。",
    "A：只首次2添加一次性限制，较弱。|B：设为2不叠加，常见操作语义错误。|C：每次加2正确。|D：3对应误用A8为力量提升阈值，强干扰。",
)
quality(
    "nibbit_birth_hp",
    S,
    "",
    "44—48与42—46直接考A8生命阈值，另测区间而非端点抽样或固定值。",
    "A：旧范围42—46，是明确阈值错误。|B：只端点不取中间值，误读范围。|C：44—48整数范围正确。|D：固定46把范围中心当唯一值，合理误区。",
)
quality(
    "fuzzy_inhale_strength",
    S,
    I,
    "第二次继续+7还是衰减/覆盖/一次性需要记动作规则；正确项的继续7也有选项措辞提示，不能据此证明无需事实。",
    "A：第二次改+1缺少触发原因，较弱。|B：仍+7正确。|C：设为7是覆盖与加算的常见误区。|D：只第一次增益是可能的动作限制，需实体规则排除。",
)
quality(
    "fuzzy_acid_base_damage",
    S,
    I,
    "A9基础6与旧基础4决定20或18，常识加法不足以选择；A/B较弱。",
    "A：忽略14力量，把基础当最终值，需规则排除。|B：只认首次+7且无视题干当前14，与已给状态不协调，弱。|C：4+14=18是合理的进阶阈值错误。|D：6+14=20正确。",
)
quality(
    "lagavulin_natural_sleep",
    S,
    I,
    "第三次睡眠行动还是已醒斩击是实质顺序边界，需状态转移知识。",
    "A：第三次继续睡正确。|B：提前一次斩击是合理off-by-one错误。|C：先眩晕再重新睡三回合无原因，弱。|D：第三次先斩击再扣最后层是另一种顺序混淆，需规则排除。",
)
quality(
    "lagavulin_damage_wake",
    S,
    "",
    "需同时知道实际扣血唤醒、唤醒眩晕以及随后斩击；挡住的攻击与伤害事件不能凭通用词义确定所有时序。",
    "A：两者都即刻斩击，错误但属可设计的反击机制。|B：忽略伤害唤醒，只自然倒计时，是合理另一机制。|C：把格挡/伤害两分支及眩晕顺序混淆。|D：挡住仍睡，掉血后眩晕再斩击正确。",
)
quality(
    "lagavulin_birth_hp",
    S,
    "",
    "阈值8而非9及固定233均为专有数值知识。",
    "A：A8由222到233正确。|B：A9提升是合理阈值混淆。|C：不缩放是可能设计，需要实体规则排除。|D：把固定HP误解为新旧值间随机，是合理范围误解。",
)
quality(
    "aeonglass_increasing_strength",
    S,
    "",
    "第二次增量5需要首次4及按次数+1规则，翻倍/恒定/设总值都为合理干扰。",
    "A：第二次翻倍8，代表另一增长形式。|B：第二次+5正确。|C：恒定+4是自然误区。|D：设总力量5，混淆增量与总量。",
)
quality(
    "aeonglass_laser_strength_per_hit",
    S,
    "",
    "需知道A9基础每段12和两段，再应用每段力量+7；逐段算术属于有效应用。",
    "A：24忽略当前力量，是规则错误。|B：19只算一段，是段数错误。|C：2×(12+7)=38正确。|D：24+7=31，只在整招加一次，强干扰。",
)
quality(
    "aeonglass_birth_hp",
    S,
    "",
    "535、512和随机区间都需实体HP事实；D与A数值相同，但额外宣称所有进阶相同，仍需区间知识排除。",
    "A：A8固定535正确。|B：把提升延迟A9，阈值错误。|C：把固定值误当512—535随机。|D：A8值相同但所有进阶535的附加断言错误；需知道低进阶512，不能只匹配答案数值。",
)
quality(
    "engine.damage.strength_before_multipliers",
    S,
    "",
    "需要易伤倍率、力量先加以及向下取整的具体规则。",
    "A：18可能来自把易伤误当翻倍，倍率错误。|B：6×1.5+3=12，把力量放到乘区之后，强干扰。|C：floor((6+3)×1.5)=13正确。|D：9只加力量，忽略易伤。",
)
quality(
    "engine.damage.single_floor",
    S,
    "",
    "虚弱0.75、易伤1.5及乘区合并后一次向下取整均为具体流水线知识。",
    "A：11非正确最终向下取整值，可由错误向上取整路径产生。|B：floor(9×0.75×1.5)=10正确。|C：13忽略虚弱，只对13.5向下取整。|D：先把9×0.75截成6再乘1.5=9，强取整顺序干扰。",
)
quality(
    "engine.damage.block_after_modifiers",
    G,
    T + " " + I,
    "题干已给修正并取整后的10伤害和12格挡，核心只剩12−10及非负生命损失。",
    "A：把格挡多出的2当失去生命，符号颠倒，易排除。|B：防住却不消耗格挡，违背通常吸收资源的语义。|C：无生命损失、剩2格挡正确。|D：完全绕过普通格挡，违背普通攻击吸收关系。",
    value="适合作伤害结算基础控制题；无需记专有数值或倍率，逻辑可推导本身不构成坏题。",
)
quality(
    "engine.status.strength_addition",
    S,
    "",
    "算术简单，但题干未给每瓶肌肉药水+5，独立作答要记此数值。数字干扰分别漏原值、两瓶、其中一瓶。",
    "A：10只计两瓶新增，漏原有3。|B：3忽略两瓶增益。|C：3+5+5=13正确。|D：8只计一瓶，是合理漏算。",
)
quality(
    "engine.status.flex_revert",
    S,
    "",
    "题干没有说肌肉药水临时性，必须知道回合末各扣5而非总值清零。",
    "A：8只扣回一瓶或只计一瓶净效果，是合理漏算。|B：13不扣临时增益。|C：0混淆扣临时量与力量清零。|D：13−5−5=3正确。",
)
quality(
    "engine.play.echo_snapshot",
    S,
    "",
    "1+1简单，但必须知道已用追加播放后新回响不让本牌自重放、每张正常加一层。",
    "A：1忽略新牌增加的层数。|B：3误让新回响重放自身。|C：1+1=2正确。|D：4过度计入重放或递归，但仍考同一机制误读。",
)
quality(
    "engine.play.echo_first_n",
    S,
    "",
    "与实体回响两层题同构，需要层数扩大前N张窗口而非首张三次或全回合两次。",
    "A：2/1/1忽略第二层扩窗。|B：2/2/2错误扩到所有牌。|C：2/2/1正确。|D：3/1/1把第二层叠为首张次数，强干扰。",
)
quality(
    "engine.play.echo_turn_reset",
    S,
    "",
    "必须知道追加播放次数按回合重置且一层只覆盖首张；上回合用过不应耗尽整场资格。",
    "A：1/1/1把上一回合使用延续到新回合。|B：2/2/2错误扩到所有牌。|C：3/1/1错误增加首张两次重放。|D：2/1/1正确。",
)


def build_coverage(
    qa: list[dict[str, Any]],
    docs: list[dict[str, Any]],
    exam: list[dict[str, Any]],
    explanation: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    qa_map = {row["id"]: (row, line) for line, row in enumerate(qa, 1)}
    doc_map = {
        row["metadata"]["entity_id"]: (row, line) for line, row in enumerate(docs, 1)
    }
    rows: list[dict[str, Any]] = []

    def add(
        question: dict[str, Any],
        coverage: str,
        facts: list[str],
        qa_refs: list[tuple[str, str]],
        doc_refs: list[tuple[str, str]],
        rationale: str,
        kind: str,
        missing: str | None = None,
        qa_gap: str | None = None,
    ) -> None:
        qa_evidence = []
        for entity, suffix in dict.fromkeys(qa_refs):
            sample, line = qa_map[qa_id(entity, suffix)]
            qa_evidence.append(evidence(sample, "qa.jsonl", line, short_claim(sample)))
        doc_evidence = []
        for entity, quote in dict.fromkeys(doc_refs):
            sample, line = doc_map[entity]
            doc_evidence.append(evidence(sample, "entity_documents.jsonl", line, quote))
        rows.append(
            {
                "question_id": question["id"],
                "entity_id": question["entity_id"],
                "question": question["question"],
                "choices": question.get("choices"),
                "answer": question["answer"],
                "coverage": coverage,
                "evidence_qa_ids": list(
                    dict.fromkeys(item["id"] for item in qa_evidence)
                ),
                "evidence_doc_ids": list(
                    dict.fromkeys(item["id"] for item in doc_evidence)
                ),
                "evidence_qa": qa_evidence,
                "evidence_docs": doc_evidence,
                "needed_facts": facts,
                "answer_source_entities": sorted(
                    {*(ref[0] for ref in qa_refs), *(ref[0] for ref in doc_refs)}
                ),
                "fact_mode": kind,
                "missing_fact": missing,
                "qa_missing_fact": qa_gap,
                "rationale": rationale,
                "model_error_attribution": "pending_model_reply",
                "review_status": "explicit_rule_and_semantic_review",
            }
        )

    for question in exam:
        entity = question["entity_id"]
        suffix = question["id"].removeprefix(f"exam/{entity}/")
        doc, _ = doc_map[entity]
        # 引用实体文档实际可见的说明/表头，不读取metadata中的源码或来源说明。
        prose = doc["text"].split("实现（v0.111.0）：", 1)[0].strip()
        refs = [q(entity, "intro/0")]
        expected: Any
        if suffix == "introduction":
            expected = question["answer"]
            if entity in CARD_RULES:
                facts = [CARD_RULES[entity][2]]
            elif entity in RELIC_RULES:
                facts = [RELIC_RULES[entity][2]]
            elif entity in POTION_RULES:
                facts = [POTION_RULES[entity][2]]
            elif entity in MONSTER_RULES:
                facts = [MONSTER_RULES[entity][3]]
            elif entity == "ECHO_FORM":
                facts = ["每回合第一张牌额外打出一次；基础有虚无，升级移除虚无"]
            elif entity == "MUMMIFIED_HAND":
                facts = ["打能力牌后使随机一张手牌本回合免费"]
            else:
                raise ValueError(entity)
            # 语义对齐经过审查，再精确确认正确选项确实出现在对应实体训练QA。
            source_text = training_text(qa_map[qa_id(entity, "intro/0")][0])
            correct = question["choices"][question["answer"]]
            if any(
                sentence and sentence not in source_text
                for sentence in correct.split("。")
            ):
                raise ValueError(f"正确实体描述的某事实句不在对应QA: {question['id']}")
            facts = [f"{entity}与下列完整效果的绑定：{correct}"]
            rationale = "正确选项的实体效果逐句在同实体介绍QA中，已核对基础/升级、进阶阈值和多段乘数；不以共享数字判覆盖。"
            kind = "direct"
        elif suffix.startswith("numeric/"):
            index = int(suffix.rsplit("/", 1)[1])
            if entity in CARD_RULES:
                expected = CARD_RULES[entity][index]
                refs = [q(entity, f"point/{index}")]
                facts = [CARD_RULES[entity][2]]
            elif entity == "ECHO_FORM":
                expected = (1, 3)[index]
                refs = [q(entity, f"point/{index + 2}")]
                facts = [
                    "基础回响形态获得1层、能量费用3；题目分别考层数和费用，不能混字段"
                ]
            elif entity in MONSTER_RULES:
                expected = MONSTER_RULES[entity][0]
                refs = [q(entity, "point/0")]
                facts = [
                    MONSTER_RULES[entity][3],
                    "题干A8的初始生命下限，选生命范围左端点，非攻击伤害阈值",
                ]
            elif entity in RELIC_RULES:
                expected = RELIC_RULES[entity][0]
                refs = [q(entity, "point/0")]
                facts = [RELIC_RULES[entity][2]]
            else:
                expected = POTION_RULES[entity][0]
                refs = [q(entity, "point/0")]
                facts = [POTION_RULES[entity][2]]
            rationale = "同实体定点QA直接给出被问的字段；怪物题已单独核对生命A8、伤害/增益A9，未把不同字段的相同数字当证据。"
            kind = "direct"
        elif suffix == "hidden" and entity == "MUMMIFIED_HAND":
            expected = "D"
            refs = [q(entity, "hidden"), q(entity, "point/0")]
            facts = ["优先基础正能量非X费或基础正星费且当前仍收费；找不到再逐级放宽"]
            rationale = "实际训练hidden QA逐字包含正确选项的候选优先规则，已核对非X费、星费和当前仍收费三个条件。"
            kind = "direct"
        elif suffix == "application":
            kind = "application"
            refs = [q(entity, "application/0")]
            if entity in CARD_RULES:
                expected = CARD_RULES[entity][3]
                facts = [CARD_RULES[entity][2]]
                rationale = CARD_RULES[entity][4]
                refs += [q(entity, "point/1")]
                if entity in {"REAVE", "ANGER"}:
                    refs += [q("FIRE_POTION", "application/0")]
            elif entity == "ECHO_FORM":
                expected = 16
                facts = ["每回合首张牌追加一次", "升级愤怒每次8伤害"]
                refs = [q("ECHO_FORM", "intro/0"), q("ANGER", "point/1")]
                rationale = "首张升级愤怒正常播放及追加播放各8伤害，8×2=16；跨实体组合基础事实全部出现在QA。"
            elif entity == "MUMMIFIED_HAND":
                expected = 0
                facts = [
                    "唯一候选手牌本回合免费",
                    "题干没有全局加费，原费2不影响归零结果",
                ]
                refs += [q(entity, "point/1")]
                rationale = "训练已有唯一候选原费1变免费示例；题干换成原费2，应用相同归零规则即可。"
            elif entity in RELIC_RULES:
                expected = RELIC_RULES[entity][1]
                facts = [RELIC_RULES[entity][2]]
                rationale = RELIC_RULES[entity][3]
                refs += [q(entity, "point/0")]
                if entity == "VAJRA":
                    refs += [q("FLEX_POTION", "point/0")]
            elif entity in POTION_RULES:
                expected = POTION_RULES[entity][1]
                facts = [POTION_RULES[entity][2]]
                rationale = (
                    POTION_RULES[entity][3]
                    + "；该实体训练应用题已展示相同加算/扣格挡规则，具体输入数值改变不构成事实缺口。"
                )
                refs += [q(entity, "point/0")]
            else:
                hp, damage, expected, description = MONSTER_RULES[entity]
                del hp
                facts = [
                    description,
                    "基础伤害加当前力量，再扣玩家格挡；题干力量3、格挡5",
                ]
                refs += [q(entity, "point/1")]
                rationale = f"先选A9基础伤害{damage}，再算{damage}＋3－5＝{expected}。训练同实体已有基础+力量−格挡示例；A9强化伤害与A8生命阈值已分别复核。"
            if entity == "VAJRA":
                prose_flex = (
                    doc_map["FLEX_POTION"][0]["text"]
                    .split("实现（v0.111.0）：", 1)[0]
                    .strip()
                )
                doc_refs = [(entity, prose), ("FLEX_POTION", prose_flex)]
            elif entity == "ECHO_FORM":
                prose_anger = (
                    doc_map["ANGER"][0]["text"]
                    .split("实现（v0.111.0）：", 1)[0]
                    .strip()
                )
                doc_refs = [(entity, prose), ("ANGER", prose_anger)]
            else:
                doc_refs = [(entity, prose)]
            if question["answer"] != expected:
                raise ValueError(f"独立事实规则与冻结答案不符: {question['id']}")
            add(question, "c", facts, refs, doc_refs, rationale, kind)
            continue
        else:
            raise ValueError(f"没有逐题规则: {question['id']}")
        if question["answer"] != expected:
            raise ValueError(f"规则与冻结答案不符: {question['id']}")
        add(question, "c", facts, refs, [(entity, prose)], rationale, kind)

    for question in explanation:
        rule = EXPLANATION_RULES[question["id"]]
        add(
            question,
            rule["coverage"],
            rule["needed_facts"],
            rule["qa"],
            rule["docs"],
            rule["rationale"],
            rule["fact_mode"],
            rule["missing_fact"],
            rule["qa_missing_fact"],
        )
    return rows


def build_quality(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for question in questions:
        rule = QUALITY_RULES[question["id"]]
        if len(rule["option_notes"]) != 4 or not set(rule["labels"]) <= LABELS:
            raise ValueError(question["id"])
        options = []
        for letter, note in zip("ABCD", rule["option_notes"], strict=True):
            if not note.startswith(f"{letter}："):
                raise ValueError(f"选项说明顺序错误: {question['id']}")
            if letter == question["answer"] and "正确" not in note:
                raise ValueError(f"实际答案与逐项语义复核不符: {question['id']}")
            options.append(
                {
                    "option": letter,
                    "text": question["choices"][letter],
                    "is_correct": letter == question["answer"],
                    "assessment": note[2:],
                }
            )
        rows.append(
            {
                "question_id": question["id"],
                "entity_id": question["entity_id"],
                "question": question["question"],
                "choices": question["choices"],
                "correct_option": question["answer"],
                "correct_text": question["choices"][question["answer"]],
                "primary_label": rule["primary_label"],
                "labels": rule["labels"],
                "rationale": rule["rationale"],
                "options": options,
                "pedagogical_note": rule["pedagogical_note"],
                "review_status": "all_options_semantically_reviewed",
            }
        )
    return rows


def validate_audit(
    coverage: list[dict[str, Any]], quality_rows: list[dict[str, Any]]
) -> None:
    if len(coverage) != 107 or len({row["question_id"] for row in coverage}) != 107:
        raise ValueError("覆盖范围必须恰为65+34+8个唯一题")
    if (
        len(quality_rows) != 42
        or len({row["question_id"] for row in quality_rows}) != 42
    ):
        raise ValueError("质量审计必须恰为42个唯一讲解题")
    if len(EXPLANATION_RULES) != 42 or len(QUALITY_RULES) != 42:
        raise ValueError("逐题审查规则数发生变化")
    for row in coverage:
        if row["coverage"] not in {"a", "b", "c"}:
            raise ValueError(row["question_id"])
        if (row["coverage"] == "a") != bool(row["missing_fact"]):
            raise ValueError("a必须有缺失事实，b/c不得报完整训练缺口")
        if row["coverage"] == "b" and (
            not row["evidence_doc_ids"] or not row["qa_missing_fact"]
        ):
            raise ValueError("b必须给代码文档证据及QA缺口")
        if row["coverage"] == "c" and not row["evidence_qa_ids"]:
            raise ValueError("c必须有QA事实证据")
    for row in quality_rows:
        if row["primary_label"] not in row["labels"]:
            raise ValueError(row["question_id"])
        if sum(option["is_correct"] for option in row["options"]) != 1:
            raise ValueError("每题恰有一个正确选项")


def save_json(path: Path, content: Any) -> None:
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")


def attach_probes(
    quality_rows: list[dict[str, Any]], probe_dir: Path
) -> dict[str, Any]:
    """只读现有HTTP探针；用于解释测量边界，不改任何原题质量标签。"""
    original_path = probe_dir / "base_original_http.jsonl"
    anonymous_path = probe_dir / "base_anonymous_http.jsonl"
    anonymous_input = probe_dir.parent / "input" / "anonymous_explanation_exam.jsonl"
    mapping_path = probe_dir.parent / "input" / "anonymization.json"
    originals = {
        row["item"]["id"]: row
        for row in load_rows(original_path)
        if row.get("record_type") == "question"
    }
    anonymous = {
        row["item"]["id"]: row
        for row in load_rows(anonymous_path)
        if row.get("record_type") == "question"
    }
    anonymous_items = {row["id"]: row for row in load_rows(anonymous_input)}
    mapping = json.loads(mapping_path.read_text())
    identifiers = {row["question_id"] for row in quality_rows}
    if (
        set(originals) != identifiers
        or set(anonymous) != identifiers
        or set(anonymous_items) != identifiers
    ):
        raise ValueError("探针必须逐题对齐全部42题")
    transitions: Counter[str] = Counter()
    by_label: dict[str, Any] = {}
    changed_ids = []
    for row in quality_rows:
        identifier = row["question_id"]
        original = originals[identifier]
        anon = anonymous[identifier]
        anon_item = anonymous_items[identifier]
        original_visible = {key: row[key] for key in ("question", "choices")}
        if {key: original["item"][key] for key in original_visible} != original_visible:
            raise ValueError(f"原始HTTP探针不等于冻结原题: {identifier}")
        if (
            original["item"]["answer"] != row["correct_option"]
            or anon_item["answer"] != row["correct_option"]
        ):
            raise ValueError(f"匿名处理改变正确答案: {identifier}")
        for key in ("question", "choices"):
            if anon["item"][key] != anon_item[key]:
                raise ValueError(f"匿名探针与匿名输入不符: {identifier}")

        def replace_names(value: str) -> str:
            for old, new in sorted(
                mapping["aliases"].items(), key=lambda pair: len(pair[0]), reverse=True
            ):
                value = value.replace(old, new)
            return value

        if (
            replace_names(row["question"]) != anon_item["question"]
            or {
                letter: replace_names(choice)
                for letter, choice in row["choices"].items()
            }
            != anon_item["choices"]
        ):
            raise ValueError(f"匿名题除名称外还有变化: {identifier}")
        changed = original_visible != {key: anon_item[key] for key in original_visible}
        if changed:
            changed_ids.append(identifier)
        # 核对真实发送消息仅含题干和选项，未把item.metadata/id的真名送给模型。
        sent = json.loads(anon["messages"][-1]["content"])
        if sent != {key: anon_item[key] for key in original_visible}:
            raise ValueError(f"匿名实际messages与可见题不符: {identifier}")
        if (
            original["model"] != anon["model"]
            or original["base_url"] != anon["base_url"]
        ):
            raise ValueError("两个探针未使用相同模型/后端")
        for record in (original, anon):
            if record["correct"] != (record["parsed_answer"] == row["correct_option"]):
                raise ValueError("探针correct与解析答案不符")
        key = f"original_{'correct' if original['correct'] else 'wrong'}_anonymous_{'correct' if anon['correct'] else 'wrong'}"
        transitions[key] += 1
        row["probe_evidence"] = {
            "text_changed": changed,
            "original": {
                field: original[field]
                for field in ("content", "parsed_answer", "correct")
            },
            "anonymous": {
                field: anon[field] for field in ("content", "parsed_answer", "correct")
            },
            "anonymous_question": anon_item["question"],
            "labels_unchanged_by_probe": True,
        }
    example_interpretations = {
        "explanation/memento_discard_events/exam": "原题C错、匿名B对；去掉名称后依据题干没有弃牌即可答对，是可用题干线索解题的实例。",
        "explanation/engine.damage.block_after_modifiers/exam": "本题本就没有实体名，原题和匿名都答C；这部分得分只需已有格挡吸收规则与减法，可用作非名称记忆的基础控制。",
        "explanation/aeonglass_increasing_strength/exam": "两次都答恒定+4，漏掉第二次按已用次数多加1；有效的多轮机制题在匿名后仍错，与另外两道可直接推导题形成对照。",
    }
    for row in quality_rows:
        if row["question_id"] in example_interpretations:
            row["probe_interpretation"] = example_interpretations[row["question_id"]]
    if len(changed_ids) != mapping["changed_questions"] or mapping["total"] != 42:
        raise ValueError("匿名变化题数与映射记录不符")
    for label in sorted(LABELS):
        subset = [row for row in quality_rows if row["primary_label"] == label]
        by_label[label] = {
            "n": len(subset),
            "original_correct": sum(
                row["probe_evidence"]["original"]["correct"] for row in subset
            ),
            "anonymous_correct": sum(
                row["probe_evidence"]["anonymous"]["correct"] for row in subset
            ),
        }
    paths = (original_path, anonymous_path, anonymous_input, mapping_path)
    return {
        "total": 42,
        "original_correct": sum(row["correct"] for row in originals.values()),
        "anonymous_correct": sum(row["correct"] for row in anonymous.values()),
        "changed_questions": len(changed_ids),
        "changed_original_correct": sum(
            originals[key]["correct"] for key in changed_ids
        ),
        "changed_anonymous_correct": sum(
            anonymous[key]["correct"] for key in changed_ids
        ),
        "paired_transitions": dict(transitions),
        "by_primary_label": by_label,
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        },
        "model": next(iter(originals.values()))["model"],
        "base_url": next(iter(originals.values()))["base_url"],
        "selection": "全42题，不依据原题答对与否筛选；逐题验证仅名称替换、正确选项及数值/条件结构不变。",
        "interpretation": "隐去实体名称后仍答对25/42，原题正确的26题中24题匿名后仍正确；该分数多数可在没有显式实体名称的条件下取得。",
        "limitation": "匿名仍保留动作词、条件数值和选项结构，因此该探针针对名称依赖，未隔离机制知识与猜题线索。",
        "used_as_training_coverage_evidence": False,
    }


def run(
    input_dir: Path, output_dir: Path, probe_dir: Path | None = None
) -> dict[str, Any]:
    # 限定输入名称；即使目录存在engine_documents.jsonl也从不打开。
    names = (
        "qa.jsonl",
        "entity_documents.jsonl",
        "exam.jsonl",
        "explanation_exam.jsonl",
    )
    loaded = {name: load_rows(input_dir / name) for name in names}
    sizes = {name: len(rows) for name, rows in loaded.items()}
    if list(sizes.values()) != [198, 20, 65, 42]:
        raise ValueError(f"非指定冻结批次: {sizes}")
    source_hashes = {
        name: hashlib.sha256((input_dir / name).read_bytes()).hexdigest()
        for name in names
    }
    if source_hashes != FROZEN_SHA256:
        raise ValueError(
            "冻结输入SHA256改变，旧的逐题审查规则不得自动移用于新题/新证据。"
        )
    coverage = build_coverage(*(loaded[name] for name in names))
    quality_rows = build_quality(loaded["explanation_exam.jsonl"])
    validate_audit(coverage, quality_rows)
    probe_summary = attach_probes(quality_rows, probe_dir) if probe_dir else None
    counts = {
        label: sum(row["coverage"] == label for row in coverage) for label in "abc"
    }
    trained_entities = {
        row["metadata"]["entity_id"] for row in loaded["entity_documents.jsonl"]
    }
    for row in coverage:
        row["scope"] = (
            "trained_entity"
            if row["entity_id"] in trained_entities
            else "public_engine"
        )
    group_counts = {
        scope: {
            label: sum(
                row["coverage"] == label and row["scope"] == scope for row in coverage
            )
            for label in "abc"
        }
        for scope in ("trained_entity", "public_engine")
    }
    primary_counts = {
        label: sum(row["primary_label"] == label for row in quality_rows)
        for label in sorted(LABELS)
    }
    tag_counts = {
        label: sum(label in row["labels"] for row in quality_rows)
        for label in sorted(LABELS)
    }
    gaps = [
        {
            key: row[key]
            for key in (
                "question_id",
                "entity_id",
                "missing_fact",
                "rationale",
                "evidence_qa_ids",
                "evidence_doc_ids",
            )
        }
        for row in coverage
        if row["coverage"] == "a"
    ]
    metadata = {
        "input_directory": str(input_dir),
        "source_sha256": source_hashes,
        "input_counts": sizes,
        "engine_documents_used": False,
        "facts_or_explanations_used_as_training_evidence": False,
        "method": "逐题显式事实规则；同实体语义/版本/条件匹配；逐段引用实际训练文本；跨实体基础规则组合允许",
        "reviewer": "审计助手逐题语义复核及精确引用验证；未声称已经人类复审",
        "review_passes": [
            "65道实体题：介绍逐句、数值字段/升级、应用所需基础规则逐项核对",
            "34道训练实体讲解题及8道public_engine题：分别核对QA和文档text，区分部分支持与足够推出答案",
            "重审A8生命/格挡与A9伤害/增益、多轮递增/负哨兵、回响快照/窗口和睡眠时序",
            "42题逐项复查实际choices与answer；不采用metadata.review旧字母顺序",
        ],
        "classification": {
            "a": "QA与实际实体文档合并后仍缺至少一条专有规则；允许列出部分支持证据",
            "b": "QA缺专有规则，实际实体文档text提供该规则；qa_only配置仍未覆盖",
            "c": "QA已具备事实，或可由已给规则及题干条件应用推导；不要求训练出现同一答案数值",
            "d": "内容正确但格式错误，等待模型原始回复，当前不判断",
        },
        "logic_policy": "一般加减乘、集合计数、复制同一对象、题干最大值及有限资源上限是推导，不另造事实缺口；伤害钳零顺序和状态适用条件属于专有机制，不能仅靠API名称补全。",
        "answer_source_entities_policy": "只列引用证据所在的实际训练实体；题目所考实体另见entity_id；部分事实来源不表示答案全部规则充分覆盖。",
        "attribution_status": "归因范围107，主学习曲线99训练实体，public_engine8另列；当前是覆盖底表，不是30轮错误原因统计；c只表示若错则具备归为QA有仍错的前提，d待原始回复。",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        output_dir / "coverage.json",
        {
            "metadata": metadata,
            "summary": {
                "total": 107,
                "learning_curve_total": 99,
                "exam": 65,
                "explanation_trained_entities": 34,
                "public_engine_total": 8,
                "counts_by_scope": group_counts,
                "counts": counts,
                "qa_only_uncovered": counts["a"] + counts["b"],
                "qa_entity_documents_uncovered": counts["a"],
            },
            "questions": coverage,
            "a_gaps": gaps,
        },
    )
    representatives = [
        "explanation/memento_discard_events/exam",
        "explanation/engine.damage.block_after_modifiers/exam",
        "explanation/aeonglass_increasing_strength/exam",
    ]
    save_json(
        output_dir / "explanation_quality.json",
        {
            "metadata": {
                **metadata,
                "scope": "全部42道讲解派生MC，含8道public_engine题；归因107，主学习曲线99，public_engine8另列。",
                "primary_label_policy": "主标签互斥；优先记录能否有较强绕过专有记忆的路径。仍须专有规则才能在合理竞争项间作答时主标requires_specific_game_fact；多标签只记录附加线索，不可相加作多数。",
                "quality_limit": "这是逐题设计审查，未做不知游戏的受试者盲测，不据此估算猜题正确率。",
            },
            "summary": {
                "total": 42,
                "primary_counts": primary_counts,
                "multi_label_counts": tag_counts,
            },
            "probe_summary": probe_summary,
            "questions": quality_rows,
            "representative_examples": [
                row for row in quality_rows if row["question_id"] in representatives
            ],
        },
    )
    save_json(
        output_dir / "a_gaps.json",
        {"total_questions": 107, "a_count": len(gaps), "gaps": gaps},
    )
    if probe_summary:
        save_json(output_dir / "probe_summary.json", probe_summary)
    write_markdown(
        output_dir,
        metadata,
        coverage,
        quality_rows,
        counts,
        primary_counts,
        gaps,
        representatives,
        probe_summary,
    )
    return {
        "coverage": counts,
        "quality_primary": primary_counts,
        "output_directory": str(output_dir),
    }


def write_markdown(
    output_dir: Path,
    metadata: dict[str, Any],
    coverage: list[dict[str, Any]],
    quality_rows: list[dict[str, Any]],
    counts: dict[str, int],
    primary_counts: dict[str, int],
    gaps: list[dict[str, Any]],
    representatives: list[str],
    probe_summary: dict[str, Any] | None = None,
) -> None:
    lines = [
        "# 冻结知识预览：事实覆盖与选择题质量审计",
        "",
        "归因底表纳入全部107闭卷题：65道exam＋34道训练实体讲解题＋8道public_engine题；主学习曲线仍为99训练实体，引擎8题另列。质量审计纳入42道讲解MC。未使用engine文档、外部知识或模型回复作训练覆盖证据。",
        "",
        f"- 107题覆盖：a {counts['a']}/107，b {counts['b']}/107，c {counts['c']}/107。a为QA+实体文档仍缺专有规则；b为只有实体代码文档补齐；c为QA已有基础事实（含应用）。",
        f"- 两配置口径（归因107）：qa_only未覆盖{counts['a'] + counts['b']}/107；qa+entity docs未覆盖{counts['a']}/107。",
        "- c尚不代表模型错了；30轮后的c类错误与d类格式错误须等原始回复。",
        "",
        "## a类缺口（完整清单）",
        "",
    ]
    for scope, denominator in (("trained_entity", 99), ("public_engine", 8)):
        scoped = Counter(row["coverage"] for row in coverage if row["scope"] == scope)
        lines.insert(
            7,
            f"- {scope}：a {scoped['a']}/{denominator}，b {scoped['b']}/{denominator}，c {scoped['c']}/{denominator}。",
        )
    for gap in gaps:
        lines += [f"- `{gap['question_id']}`：{gap['missing_fact']}"]
    if not gaps:
        lines += ["0类：a=0/107，无缺口，不补凑例子。"]
    lines += ["", "## b类：只有实体文档补齐", ""]
    for row in coverage:
        if row["coverage"] == "b":
            lines += [f"- `{row['question_id']}`：{row['qa_missing_fact']}"]
    if not counts["b"]:
        lines += ["0类：b=0/107。"]
    lines += [
        "",
        "## 质量主标签（互斥，分母42）",
        "",
        "| 主标签 | 题数 |",
        "|---|---:|",
    ]
    lines += [f"| {label} | {count}/42 |" for label, count in primary_counts.items()]
    if probe_summary:
        lines += [
            "",
            "## 现有4B HTTP匿名探针（只读复核）",
            "",
            "- 原题26/42正确；隐去20个preview实体中英文名/ID后25/42正确。39/42题可见文本有变化，这39题原题24/39、匿名23/39。",
            "- 配对：24/42两次均对，15/42两次均错，2/42原对匿名错，1/42原错匿名对；原题答对26题中24/26在匿名后仍对。",
            "- 主标需具体游戏事实的35题：原题22/35、匿名20/35；该标签指独立规则需求，模型仍可借助保留的动作词、数值或选项结构解题。",
            "- 去实体名后仍可取得多数原有分数，直接按实体名称回忆不能充分解释原题26/42的成绩。原题标签不随探针结果改变。",
            "- " + probe_summary["limitation"],
            "",
        ]
    lines += [
        "",
        "多数题仍需要具体游戏事实。少量题干直接泄露条件，或干扰项改变了操作含义、触发时机，容易依据选项结构优先猜中。",
        "基础逻辑题有控制题和规则应用价值；可推导本身不等于坏题。多标签数量不能相加当作可猜题数量；未用盲测估计猜中率。",
        "",
        "## 3个完整代表原题",
        "",
    ]
    for row in quality_rows:
        if row["question_id"] not in representatives:
            continue
        lines += [f"### `{row['question_id']}`", "", row["question"], ""]
        lines += [f"- {letter}. {choice}" for letter, choice in row["choices"].items()]
        lines += [
            "",
            f"正确选项：**{row['correct_option']}**。主标签：`{row['primary_label']}`。",
            "",
            row["rationale"],
            "",
            row["pedagogical_note"],
            "",
        ]
        if "probe_evidence" in row:
            probe = row["probe_evidence"]
            lines += [
                f"探针：原题答{probe['original']['parsed_answer']}（{'对' if probe['original']['correct'] else '错'}），匿名答{probe['anonymous']['parsed_answer']}（{'对' if probe['anonymous']['correct'] else '错'}）；{'文本发生名称替换' if probe['text_changed'] else '本题没有名称可替换，文本不变'}。",
                "",
                row.get("probe_interpretation", ""),
                "",
            ]
    lines += [
        "## 重要条件复核",
        "",
        "- 初始生命A8提高，伤害/哈气增益多为A9提高；小啃兽切割格挡在A8即提高。逐题区分字段，未仅匹配数字。",
        "- 永世沙漏QA只给首次加大力度增量，第二次递增需要代码；毛绒伏地虫/小啃兽QA则给了通用动作规则，重复使用仍覆盖。",
        "- 回响多层扩窗及出牌前快照、缩小负层数不递减、睡眠状态转移均按实体text中的条件审查。",
        "- 火焰UNPOWERED结合实体附带Strength hook可推出不吃力量；格挡UNPOWERED不能替代未展示的Dexterity/Frail适用条件。",
        "- 精确切击代码可证明有符号preview为-3，未包含伤害流水线中钳零与加力量的完整先后；按部分支持而非充分覆盖登记a。",
        "- 剥夺文档text同时包含默认9/11与v0.111覆盖10/13，QA及文档头为10/13；这是额外干扰，不等同事实未出现。永世沙漏代码也并列其他分支缩放行，文档表和QA明确目标值。",
        "",
        "## 产物与口径",
        "",
        "- `coverage.json`：107题完整题干、答案、必要事实、引用训练行ID/物理行号/短句、来源实体、直接/应用、缺口与理由；scope区分训练实体99与public_engine8。",
        "- `a_gaps.json`：a类缺口清单。",
        "- `explanation_quality.json`：42题主/多标签、正确选项、每个干扰项的排除依据及教学价值说明。",
        "- `coverage.md`、`explanation_quality.md`：完整逐题可读底表。",
        "- 证据仅取实际QA消息文本和entity_document.text；metadata.answer_sources与metadata.sources不当作训练正文。",
        "",
        "输入SHA256：",
        "",
    ]
    lines += [
        f"- `{name}`: `{digest}`" for name, digest in metadata["source_sha256"].items()
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n")
    table = [
        "# 107题事实覆盖底表",
        "",
        "归因107，主学习曲线99训练实体、public_engine8另列。完整原句和行号见coverage.json。c为QA事实已覆盖，含应用；尚未结合模型回复。",
        "",
        "| question_id | 类 | 直接/应用 | QA证据ID | 文档证据ID | 结论/缺口 |",
        "|---|---|---|---|---|---|",
    ]
    for row in coverage:
        table.append(
            "| "
            + " | ".join(
                [
                    row["question_id"],
                    row["coverage"],
                    row["fact_mode"],
                    "<br>".join(row["evidence_qa_ids"]),
                    "<br>".join(row["evidence_doc_ids"]),
                    (row["missing_fact"] or row["rationale"]).replace("|", "／"),
                ]
            )
            + " |"
        )
    (output_dir / "coverage.md").write_text("\n".join(table) + "\n")
    table = [
        "# 42道讲解MC逐题质量",
        "",
        "主标签互斥，多标签不可相加作多数；这是设计审查，非猜题正确率实测。",
        "",
    ]
    for row in quality_rows:
        table += [
            f"## {row['question_id']}",
            "",
            row["question"],
            "",
            f"正确：{row['correct_option']}；主标签：{row['primary_label']}；全部标签：{', '.join(row['labels'])}。",
            "",
            row["rationale"],
            "",
        ]
        table += [
            f"- {item['option']}. {item['text']} —— {item['assessment']}"
            for item in row["options"]
        ]
        table += ["", row["pedagogical_note"], ""]
    (output_dir / "explanation_quality.md").write_text("\n".join(table) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--probe-dir", type=Path, default=release_path('COVERAGE_OUTPUTS_SFT_KNOWLEDGE_RETENTION_PROBES', 'outputs/sft/knowledge-retention/probes')
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.input_dir, args.output_dir, args.probe_dir),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
