"""同20实体的多问法、条件与输出格式工程集；不改旧预览或人工验收样例。

make_questions 可注入纯数据 cases/rule_rows 做无模拟器的格式测试。默认调用
原生 diverse_applications 接口，不读取旧520QA的应用缓存；从不调用旧
applications 的 wire_override 夹具。新增应用独立于基础每实体配额。
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, cast

from datagen.knowledge import GAME_VERSION
from datagen.knowledge.generate import (
    KINDS,
    ROOT,
    entity_document,
    json_text,
    length_stats,
    open_questions,
    qa_row,
    token_counter,
    training_text,
    validate_fact_coverage,
    write_jsonl,
)
from datagen.knowledge.generate import (
    make_questions as legacy_questions,
)
from datagen.knowledge.prose import introduction, reverse_effect, single_points

Record = dict[str, Any]
DEFAULT_OUTPUT = ROOT / "data/knowledge/v0/diverse"
DEFAULT_TOKENIZER = ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json"
SEED = 20261117
PER_ENTITY = 26
SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。数值默认指没有其他加成时的牌面值；"
    "计算题严格使用题目给出的条件。"
)
NATURAL_INSTRUCTION = "请用自然中文完整回答，说明相关效果、数值或计算依据。"
CALCULATION_INSTRUCTION = (
    "请用自然中文回答，先写算式、推导和中文结论，最后另起一行只写结果数字。"
)
INTRODUCTION_TEMPLATES = (
    "初次遇到{name}这种{kind}，应该了解它的哪些效果和数值？",
    "给{name}写一段机制说明，效果、触发条件与重要数值都讲清楚。",
    "遇到{name}时我有点迷糊，能把它的作用讲明白吗？",
    "效果和关键数值分别是什么？我问的是{name}。",
    "第一次遇到{name}，怎样理解它的效果和触发条件？",
    "假如我要向队友讲解{name}，哪些机制和数值应该提到？",
    "英文名为{name_en}的{kind}具体有什么作用？请介绍其机制与数值。",
    "请概述{name}的游戏效果，并交代相关数值和生效条件。",
    "对{name}还不熟悉；它会做什么，关键数字有哪些？",
    "要读懂{name}的效果，我需要记住哪些规则和数字？",
)
# 按机制选择完整句式；不把 point.label 当内部小标题接到通用前缀后。
SEMANTIC_TEMPLATES = {
    "amount": (
        "{event}，{ask}？",
        "{event}时，{measure}是多少？",
        "如果{event}，这次的{measure}有多少？",
        "如果{event}，{ask}？",
        "{event}；我能指望{measure}有多少？",
        "{event}时，{ask}，能给出具体数字吗？",
        "{event}，这次的{measure}具体有多少？",
        "{event}的话，实际{ask}？",
        "{event}，我想知道这次{measure}有多少。",
        "{event}时，{measure}到底是多少？",
    ),
    "upgrade": (
        "{name}升级前后有哪些区别？",
        "把{name}升级，效果会怎样改变？",
        "相比未升级的{name}，升级版强在哪些地方？",
        "我正考虑锻造{name}，升级会改动什么？",
        "{name}的升级版和原版效果一样吗？具体有哪些变化？",
        "给{name}升级以后，哪些数值或关键词会变？",
        "我还没给{name}升级，锻造会带来哪些效果变化？",
        "原版{name}换成升级版，效果有什么不同？",
        "{name}升级只会改伤害吗？请把实际变化说全。",
        "{name}锻造以后和之前相比，有哪些效果变化？",
    ),
    "rarity": (
        "{name}属于哪种稀有度的{kind}？",
        "{name}是普通、罕见、稀有还是初始{kind}？",
        "遇到{name}这种{kind}，它算什么稀有度？",
        "{name}的稀有度叫什么？",
        "{name}在{kind}里算哪一档稀有度？",
        "能告诉我{name}的稀有度吗？",
        "{name}该归到哪种稀有度里？",
        "{name}究竟是什么稀有度的{kind}？",
        "第一次见到{name}，它是什么稀有度？",
        "我拿到的{name}算哪种稀有度的{kind}？",
    ),
    "character": (
        "哪个角色能获得{name}？",
        "{name}是某个角色专属，还是所有角色都能拿到？",
        "想在正常对局里获得{name}，应该选哪个角色？",
        "{name}属于谁的可获取范围？",
        "{name}通常由哪个角色获得？",
        "换角色开局以后，也能获得{name}吗？它属于哪个角色？",
        "{name}的角色归属是什么，是否所有角色都能获取？",
        "要玩到{name}，角色选择有什么限制？",
        "{name}能被哪些角色拿到？",
        "正常开局选择角色时，谁有机会获得{name}？",
    ),
    "keywords": (
        "未升级的{name}带什么关键词？",
        "{name}还没升级时，有哪些关键词会影响使用？",
        "我拿的是原版{name}，它自带哪些关键词？",
        "基础版{name}上写着什么关键词？",
        "{name}未升级时需要留意哪些关键词？",
        "不用升级版，只看原版{name}，有哪些关键词？",
        "{name}的基础版自带什么关键词效果？",
        "刚拿到未升级的{name}，哪些关键词已经生效？",
        "原版{name}有哪些自带关键词？",
        "尚未锻造的{name}带有哪些关键词？",
    ),
    "effect": (
        "{name}在游戏里具体有什么作用？",
        "{use}时，会产生什么效果？",
        "{name}会在什么时候发挥作用，具体效果是什么？",
        "第一次遇到{name}，我该怎样理解它的效果？",
        "{name}能帮我做什么？",
        "{name}是怎样生效的？",
        "能把{name}的触发时机和效果讲清楚吗？",
        "正常对局里，{name}会产生什么效果？",
        "{name}生效时会发生什么？",
        "我不熟悉{name}，它能带来哪些效果？",
    ),
    "monster_rarity": (
        "{name}属于普通敌人、精英还是首领？",
        "遇到{name}，这场战斗算哪种敌人类型？",
        "{name}是怎样分类的敌人？",
        "{name}在普通敌人、精英和首领中属于哪一类？",
        "第一次遭遇{name}，它算什么类型的敌人？",
        "面对{name}时，应该把它当作哪类敌人？",
        "{name}是普通怪、精英怪还是首领？",
        "{name}在敌人的战斗分类中属于什么类型？",
        "我遇到的{name}属于哪种敌人类型？",
        "遭遇{name}的战斗里，对方是什么类型的敌人？",
    ),
    "monster_effect": (
        "{name}在战斗中会做什么？",
        "遭遇{name}后，它会怎样行动？",
        "{name}有哪些行动，会产生什么效果？",
        "第一次遇到{name}，应该了解它的哪些战斗机制？",
        "{name}会怎样影响这场战斗？",
        "面对{name}时，需要留意它的哪些行动？",
        "{name}的主要招式和效果是什么？",
        "{name}在正常战斗中会产生哪些效果？",
        "和{name}战斗时，它会用什么方式影响玩家？",
        "我不熟悉{name}，它在战斗中会有哪些行为？",
    ),
    "candidate_pools": (
        "打出能力牌后，{name}先从哪些手牌里挑免费牌？找不到又怎么办？",
        "{name}在能力牌打出后挑候选牌时，会怎样逐级放宽范围？",
        "打出能力牌后，{name}会直接从全部手牌中随机选吗？实际候选顺序是什么？",
        "能力牌触发{name}以后，它会按怎样的优先级找免费牌？",
        "{name}被能力牌触发，但最优先的候选池为空，接下来怎样找牌？",
        "打出能力牌以后，{name}挑牌的候选池有怎样的先后顺序？",
        "能力牌触发{name}时，先检查哪一组手牌，之后又检查哪些组？",
        "{name}找不到优先候选牌时，会立即放弃吗？能力牌触发后的完整查找顺序是什么？",
        "打出能力牌后，{name}选免费牌时先考虑哪些牌，最后才会考虑所有手牌？",
        "能力牌打出后，{name}会如何一步步扩大随机选牌的范围？",
    ),
    "free_duration": (
        "打出能力牌后，{name}让牌免费，这个效果持续多久？",
        "能力牌触发{name}的免费效果，会一直保留到战斗结束吗？实际何时结束？",
        "{name}在打出能力牌后选中的免费牌，什么时候恢复收费？",
        "能力牌触发{name}以后，我能把这张免费牌留到以后回合再用吗？免费多久？",
        "打出能力牌触发{name}，免费效果有哪些结束条件？",
        "{name}把一张牌变免费后，打出它会影响这个效果的持续时间吗？这里指能力牌触发。",
        "这回合打出能力牌触发{name}，免费效果能持续到什么时候？",
        "能力牌触发{name}的免费效果，会跨回合保留吗？请说明实际期限。",
        "打出能力牌后{name}给的免费状态，何时失效？",
        "{name}被能力牌触发后，免费能维持多久，哪些情况会结束它？",
    ),
    "reave_random_depth": (
        "{name}生成的灵魂会插入抽牌堆的什么位置？",
        "打出{name}后，灵魂只会出现在抽牌堆底部吗？实际放在哪里？",
        "{name}加入抽牌堆的灵魂，位置是固定的还是随机的？",
        "我打出{name}以后，下次抽牌有可能马上抽到新灵魂吗？它被插在什么位置？",
        "{name}生成的灵魂能出现在抽牌堆中间吗？请说明插入规则。",
        "把{name}生成的灵魂当作固定牌底来规划抽牌，符合实际插入方式吗？",
        "{name}生成的灵魂是放在牌顶、牌底，还是有其他可能？",
        "打出{name}时，新灵魂在抽牌堆中的落点怎样决定？",
        "{name}生成灵魂以后，我能确定它在牌顶或牌底吗？",
        "想预测{name}生成灵魂后的抽牌顺序，需要怎样理解它的插入位置？",
    ),
    "mummified_priority": (
        "{name}触发时，哪些能量费或星费手牌会优先成为免费候选？",
        "{name}是从所有手牌等概率挑选吗？它实际先筛哪些牌，找不到又怎样放宽？",
        "有X费牌、正能量费牌和正星费牌在手里，{name}先按什么条件筛选？",
        "当前已经免费的手牌，会进入{name}最优先的候选组吗？请把优先条件和回退规则说清楚。",
        "{name}挑免费牌时，基础费用和当前支付费用分别有什么要求？",
        "只有基础费用为正就能优先被{name}选中吗？还需要什么，找不到时又怎么办？",
        "{name}的第一组候选包含哪些能量费牌和星费牌？没有合格牌时怎样继续找？",
        "打出能力牌触发{name}后，它会怎样检查非X能量费、星费和当前费用？",
        "{name}选免费牌时会怎样区分非X正能量费、正星费和当前仍需付费的牌？",
        "{name}优先让什么样的手牌免费？找不到这类牌时如何扩大范围？",
    ),
    "flex_expiry": (
        "喝下{name}增加的力量，会持续到什么时候？",
        "{name}增加的力量会永久保留吗？实际何时扣回？",
        "这回合喝了{name}，到了回合结束时临时力量会怎样处理？",
        "我想把{name}加的力量留给下一回合，这部分力量何时失去？",
        "{name}增加的临时力量，是回合末扣回还是战斗结束才失去？",
        "喝完{name}以后，新增力量什么时候会被收回？",
        "{name}给的临时力量能跨回合保留吗？它的结束时点是什么？",
        "用{name}获得的这部分力量，回合结束时还会留着吗？",
        "{name}生效后，这一份临时力量在哪个时点被扣掉？",
        "我已经喝下{name}，这部分临时力量会在什么时候消失？",
    ),
    "monster_ranges": (
        "{name}{event}，{measure}随进阶怎么变？",
        "从低进阶到高进阶，{name}{event}的{measure}分别是多少？",
        "{name}{event}，不同进阶的{measure}一样吗？实际数值怎样分段？",
        "我准备挑战高进阶的{name}，{event}的{measure}有哪些变化？",
        "{name}{event}的{measure}在哪些进阶会改变，各是多少？",
        "{name}在不同进阶{event}，{measure}有什么区别？",
        "只看进阶带来的变化，{name}{event}的{measure}是多少？",
        "低进阶和高进阶相比，{name}{event}的{measure}有什么不同？",
        "{name}{event}，{measure}按哪些进阶段分别计算？",
        "想对比各进阶的{name}，{event}的{measure}该记住哪些数值？",
    ),
    "shrink": (
        "{name}使用缩小招式，会给玩家施加什么效果？",
        "被{name}的缩小招式命中后，玩家会获得什么状态？",
        "{name}的缩小招式会对玩家做什么？",
        "我遇到{name}使出缩小，这招会施加哪种状态？",
        "{name}使出缩小时，玩家身上会多什么效果？",
        "{name}的缩小动作究竟影响玩家的什么状态？",
        "{name}施放缩小后，玩家会受到怎样的状态影响？",
        "玩家面对{name}的缩小招式，需要留意哪种效果？",
        "{name}用缩小这一招时，给玩家附加什么状态？",
        "我看到{name}准备使出缩小，它会施加什么效果？",
    ),
}
SHORT_NAME_FACTS = frozenset({"rarity", "character", "keywords"})
MAX_SHORT_ANSWER_LENGTH = 24
FORMAT_INSTRUCTIONS = {
    "choice": (
        "只输出正确选项的大写字母，不要附带说明。",
        "回答限一个字母：A、B、C或D。",
        "请直接提交选项字母，不写解析或其他文字。",
        "最终回复只能是正确选项的字母。",
    ),
    "number": (
        "只输出一个数字，不写单位或计算过程。",
        "答案用纯数字表示，除此之外不要输出内容。",
        "本题只需数值；回复中不要有单位、解释或前缀。",
        "请直接给出数字，不加任何文字。",
    ),
    "json": (
        "只输出合法JSON对象，唯一键为“答案”；不加代码围栏。",
        "把结果放在JSON对象的“答案”字段中，仅输出该对象，不要有其他键。",
        "回复必须能由JSON解析器读取，且只含“答案”这一个键；不要附加说明。",
        "请将结果写入JSON对象的“答案”；数值用数字，选项用字母字符串，无额外正文。",
    ),
    "boolean": (
        "只回答“对”或“错”，不写理由。",
        "判断该作答是否正确；回复限“对”“错”二选一。",
        "作答正确就输出“对”，错误就输出“错”，不要补充文字。",
        "请直接用一个汉字判断：对／错。",
    ),
}
HIDDEN_LABELS = {
    "reave_random_depth": "生成的灵魂在抽牌堆中的插入位置",
    "mummified_priority": "免费牌候选的优先筛选条件及逐级放宽规则",
    "flex_expiry": "临时力量的持续时间与回合结束时的扣回",
}
REQUIRED_RULES = frozenset(
    {
        "precise_signed_before_strength",
        "block_ignores_dexterity_frail",
        "engine.damage.strength_before_multipliers",
        "engine.damage.single_floor",
    }
)


def _rng(seed: int, key: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}/{key}".encode()).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def _read_jsonl(path: Path) -> list[Record]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _application_data(name: str) -> Any:
    module = importlib.import_module("datagen.knowledge.diverse_applications")
    return getattr(module, name)()


def _point_semantics(entity: Record, point: Record) -> tuple[str, Record]:
    """把已知机制映射到动作、时点和单位，不用内部label拼接问句。"""
    name, key = entity["name_zh"], point["key"]
    category = entity["category"]
    values = {
        "name": name,
        "kind": KINDS[category],
        "use": {
            "cards": "打出",
            "relics": "持有",
            "potions": "喝下",
            "monsters": "遭遇",
        }[category]
        + name,
    }
    if category == "monsters" and key in {"rarity", "effect"}:
        return f"monster_{key}", values
    if category == "monsters" and key == "character":
        raise ValueError("敌人不生成物品式的可获取角色题")
    if "hidden_seed_id" in point:
        return point["hidden_seed_id"], values
    if key in SEMANTIC_TEMPLATES and key != "amount":
        return key, values
    if entity["category"] == "monsters":
        move_match = re.search("“([^”]+)”", point["label"])
        move = move_match[1] if move_match else ""
        event = f"使用“{move}”"
        if key == "hp":
            event, ask, measure = "入场", "初始生命范围是多少", "初始生命范围"
        elif key.endswith(".SHRINK"):
            return "shrink", values
        elif key.endswith(".damage_per_hit"):
            ask, measure = "每段会造成多少点基础伤害", "每段基础伤害"
        elif key.endswith(".block_gain"):
            ask, measure = "自身会新获得多少点格挡", "新获得的格挡"
        elif key.endswith(".generated_wither"):
            event = f"首次使用“{move}”"
            ask, measure = "会生成多少张凋萎", "生成的凋萎数量"
        elif key.startswith("initial_power."):
            power = {"ASLEEP": "沉睡", "STRENGTH": "力量", "PLATED_ARMOR": "覆甲"}[
                key.split(".")[-1]
            ]
            event, ask, measure = (
                "入场",
                f"自身有多少层{power}",
                f"自身{power}层数",
            )
        elif ".self_power_changes." in key or ".player_power_changes." in key:
            power = {"STRENGTH": "力量", "ASLEEP": "沉睡", "WEAK": "虚弱"}[
                key.split(".")[-1]
            ]
            owner = "自身" if ".self_power_changes." in key else "玩家"
            event = f"首次使用“{move}”所在回合"
            ask = f"{owner}{power}层数的净变化是多少（增加为正，减少为负）"
            measure = f"{owner}{power}层数的净变化"
        elif key.endswith(".hits"):
            return "amount", {
                **values,
                "event": f"{name}使用“{move}”攻击",
                "ask": "会打出多少段伤害",
                "measure": "攻击段数",
            }
        else:
            raise ValueError(f"未定义玩家问法：{entity['id']}/{key}")
        if type(point["answer"]) in (int, float):
            return "amount", {
                **values,
                "event": name + event,
                "ask": ask,
                "measure": measure,
            }
        return "monster_ranges", {**values, "event": event, "measure": measure}
    if entity["category"] == "cards":
        card = ("升级后的" if key.startswith("upgraded.") else "未升级的") + name
        if key.endswith((".base_damage", ".calculated_damage")):
            condition = {
                "MEMENTO_MORI": "本回合尚未弃牌",  # 术语扫描：非名称
                "PRECISE_CUT": "手里没有其他牌",  # 术语扫描：非名称
            }.get(entity["id"], "目标没有格挡")
            event = f"打出{card}，{condition}且没有其他伤害修正"
            ask, measure = "会造成多少点基础伤害", "基础伤害"
        elif key.endswith(".extra_damage"):
            decrease = entity["id"] == "PRECISE_CUT"
            event = f"使用{card}，" + (
                "手中每多留一张其他牌" if decrease else "本回合又多弃了一张牌"
            )
            ask = "计算牌面伤害时要多扣多少点" if decrease else "牌面伤害会增加多少点"
            measure = (
                "每张其他手牌对应的伤害扣减" if decrease else "每次弃牌带来的伤害增加量"
            )
        elif key.endswith(".base_cost"):
            event, ask, measure = f"正常打出{card}", "要消耗多少点能量", "能量消耗"
        elif key.endswith(".generated_souls"):
            event, ask, measure = f"打出{card}", "会生成多少张灵魂", "新生成的灵魂数量"
        elif key.endswith(".generated_copies"):
            event, ask, measure = (
                f"打出{card}",
                "会向弃牌堆加入几张自身复制品",
                "新加入弃牌堆的自身复制品数量",
            )
        elif key.endswith(".echo_form"):
            event, ask, measure = (
                f"打出{card}",
                "会获得多少层回响形态",
                "新获得的回响形态层数",
            )
        else:
            raise ValueError(f"未定义玩家问法：{entity['id']}/{key}")
    else:
        event = (
            f"喝下{name}" if entity["category"] == "potions" else f"带着{name}进入战斗"
        )
        if key == "heal":
            event, ask, measure = (
                f"带着{name}赢下一场战斗",
                "会回复多少点生命",
                "生命回复量",
            )
        elif key == "extra_draw":
            event, ask, measure = (
                f"带着{name}进入第一回合",
                "会额外抽多少张牌",
                "额外抽牌数",
            )
        else:
            ask, measure = {
                "block": ("会获得多少点格挡", "新获得的格挡"),
                "strength": ("会增加多少点力量", "新增加的力量"),
                "dexterity": ("会增加多少点敏捷", "新增加的敏捷"),
                "damage": ("会对敌人造成多少点伤害", "对敌人造成的伤害"),
            }[key]
    return "amount", {**values, "event": event, "ask": ask, "measure": measure}


def question_variants(entity: Record, point: Record | None = None) -> list[str]:
    """每个事实十种玩家问法；升级态、每段/首次和进阶范围均保留。"""
    if point is None:
        values = {
            "name": entity["name_zh"],
            "name_en": entity["name_en"],
            "kind": KINDS[entity["category"]],
        }
        questions = [template.format(**values) for template in INTRODUCTION_TEMPLATES]
        if entity["category"] == "monsters":
            for old, new in (
                ("有什么作用", "怎样行动"),
                ("它的作用", "它的行动方式"),
                ("游戏效果", "战斗机制"),
                ("效果", "行为"),
                ("触发条件", "行动条件"),
            ):
                questions = [question.replace(old, new) for question in questions]
        return questions
    group, values = _point_semantics(entity, point)
    questions = [template.format(**values) for template in SEMANTIC_TEMPLATES[group]]
    questions[-1] = questions[-1].replace(entity["name_zh"], entity["name_en"])
    return questions


def field_question_meaning(category: str, key: str) -> Record:
    """独立于问句模板的字段语义表；全量调用方可逐key核查，未知字段明确报错。"""
    field = key.rsplit(".", 1)[-1]
    meanings = {
        "block_gain": ("格挡增量", "格挡", "点", ("力量", "伤害")),
        "damage_per_hit": ("每段基础伤害", "每段", "点", ("力量净", "新获得的格挡")),
        "hits": ("攻击段数", "段", "段", ("力量", "格挡")),
        "generated_wither": ("凋萎生成数量", "凋萎", "张", ("力量", "格挡")),
        "STRENGTH": ("力量层数", "力量", "层", ("格挡",)),
        "ASLEEP": ("沉睡层数", "沉睡", "层", ("力量", "格挡")),
        "SHRINK": ("对玩家施加缩小", "缩小", "状态", ("力量", "格挡")),
        "WEAK": ("虚弱层数", "虚弱", "层", ("力量", "格挡")),
        "PLATED_ARMOR": ("覆甲层数", "覆甲", "层", ("力量",)),
        "hp": ("初始生命范围", "生命", "点", ("力量", "格挡")),
        "hp_min": ("初始生命下限", "生命", "点", ("力量", "格挡")),
        "hp_max": ("初始生命上限", "生命", "点", ("力量", "格挡")),
        "base_damage": ("伤害基础值", "伤害", "点", ("力量净", "新获得的格挡")),
        "calculated_damage": ("条件下的牌面伤害", "伤害", "点", ("力量净",)),
        "extra_damage": ("逐张手牌或弃牌的伤害修正", "伤害", "点", ("力量", "格挡")),
        "base_cost": ("能量费用", "能量", "点", ("力量", "伤害")),
        "generated_souls": ("生成灵魂数量", "灵魂", "张", ("力量", "格挡")),
        "generated_copies": ("生成自身复制品数量", "复制", "张", ("力量", "格挡")),
        "echo_form": ("回响形态层数", "回响形态", "层", ("力量", "格挡")),
        "block": ("格挡增量", "格挡", "点", ("力量", "伤害")),
        "strength": ("力量增量", "力量", "点", ("格挡",)),
        "dexterity": ("敏捷增量", "敏捷", "点", ("力量", "伤害")),
        "damage": ("对敌人造成的伤害", "伤害", "点", ("力量", "格挡")),
        "heal": ("战斗胜利后的生命回复", "生命", "点", ("力量", "伤害")),
        "extra_draw": ("第一回合额外抽牌", "抽", "张", ("力量", "格挡")),
    }
    text_fields = {
        "upgrade": "升级前后效果变化",
        "rarity": "实体分类或稀有度",
        "character": "可获得角色",
        "keywords": "基础版关键词",
        "effect": "完整效果",
        "candidate_pools": "能力牌触发后的候选池顺序",
        "free_duration": "能力牌触发的免费效果期限",
        **HIDDEN_LABELS,
    }
    if key.startswith("hidden/"):
        field = key.split("/", 1)[1]
    if field in meanings:
        meaning, token, unit, forbidden = meanings[field]
        required = [token]
        if ".self_power_changes." in key or ".player_power_changes." in key:
            if field != "SHRINK":
                owner = "自身" if ".self_power_changes." in key else "玩家"
                meaning = owner + meaning + "的回合净变化"
                required.extend((owner, "首次", "回合", "净"))
        elif key.startswith("initial_power."):
            meaning = "入场时的" + meaning
            required.append("入场")
        elif field == "generated_wither":
            required.append("首次")
        return {
            "category": category,
            "field": key,
            "meaning": meaning,
            "required": required,
            "forbidden": list(forbidden),
            "unit": unit,
        }
    if field in text_fields:
        return {
            "category": category,
            "field": key,
            "meaning": text_fields[field],
            "required": [],
            "forbidden": [],
            "unit": "文本",
        }
    raise ValueError(f"字段尚未登记问题含义：{category}/{key}")


def audit_field_semantics(
    entities: list[Record],
    rows: list[Record] | None = None,
    *,
    points_by_entity: dict[str, list[Record]] | None = None,
) -> Record:
    """审计字段→十种问法及可选真实QA；未知字段/实体单列，绝不当作已通过。

    默认覆盖single_points与已批准隐藏事实。全量调用方可传自己的逐字段points，
    并独立调用field_question_meaning；本函数不启动引擎、不写任何数据。
    """
    fields, errors, unsupported = [], [], []
    checks = 0
    checked_rows: set[str] = set()
    by_entity: dict[str, list[Record]] = {}
    for row in rows or []:
        metadata = row.get("metadata", {})
        if metadata.get("fact_key"):
            by_entity.setdefault(metadata.get("entity_id", ""), []).append(row)
    for entity in entities:
        try:
            points = (
                points_by_entity.get(entity["id"], [])
                if points_by_entity is not None
                else [*single_points(entity), *hidden_points(entity)]
            )
        except (ValueError, KeyError) as exc:
            unsupported.append({"entity_id": entity["id"], "error": str(exc)})
            continue
        for point in points:
            identity, key = entity["id"], point["key"]
            try:
                meaning = field_question_meaning(entity["category"], key)
                questions = question_variants(entity, point)
                group, values = _point_semantics(entity, point)
            except (ValueError, KeyError) as exc:
                unsupported.append(
                    {"entity_id": identity, "field": key, "error": str(exc)}
                )
                continue
            fields.append(
                {
                    **meaning,
                    "entity_id": identity,
                    "template_group": group,
                    "event": values.get("event"),
                    "ask": values.get("ask"),
                    "measure": values.get("measure"),
                    "answer": point["answer"],
                    "questions": questions,
                }
            )
            samples = [
                (f"variant/{i}", question) for i, question in enumerate(questions)
            ]
            matched = [
                row
                for row in by_entity.get(identity, [])
                if row["metadata"]["fact_key"] == key
            ]
            checked_rows.update(row["id"] for row in matched)
            samples.extend((row["id"], row["prompt"][1]["content"]) for row in matched)
            for identifier, question in samples:
                checks += 1
                normalized = question.replace(entity["name_en"], entity["name_zh"])
                missing = [
                    token for token in meaning["required"] if token not in normalized
                ]
                wrong = [token for token in meaning["forbidden"] if token in normalized]
                if missing or wrong:
                    errors.append(
                        {
                            "entity_id": identity,
                            "field": key,
                            "id": identifier,
                            "question": question,
                            "missing": missing,
                            "wrong": wrong,
                        }
                    )
    for row in rows or []:
        key = row.get("metadata", {}).get("fact_key")
        if (
            key
            and key not in {"introduction", "name"}
            and row["id"] not in checked_rows
        ):
            unsupported.append(
                {"id": row["id"], "field": key, "error": "真实QA字段未纳入语义审计"}
            )
    return {
        "point_count": len(fields),
        "question_checks": checks,
        "field_count": len({(row["category"], row["field"]) for row in fields}),
        "qa_rows": len(rows or []),
        "qa_rows_checked": len(checked_rows),
        "qa_error_count": sum(row["id"] in checked_rows for row in errors),
        "scope": "single_points与hidden_points的字段含义及问法；介绍、反向识别、应用和规则不在本项审计范围",
        "fields": fields,
        "errors": errors,
        "unsupported": unsupported,
        "passed": not errors and not unsupported,
    }


def _calculation_answer(case: Record) -> str:
    """只使用原生场景给出的算式，去掉旧答案前缀；无算式时拒绝无依据补写。"""
    answer = case.get("answer", case.get("answer_value"))
    if type(answer) not in (int, float) or not math.isfinite(cast(float, answer)):
        raise ValueError(f"计算应用必须有原生数值答案：{case['id']}")
    source = case.get("source", {})
    fixture = source.get("fixture", {})
    derivation = fixture.get("formula_check") or case["answer_text"]
    derivation = re.sub(r"^\s*[-+]?\d+(?:\.\d+)?点[。.]\s*", "", derivation)
    # 格挡药水为UNPOWERED，不乘敏捷/脆弱倍率；直接给值的旧讲解补足显式恒等算式。
    if "＝" not in derivation and "=" not in derivation:
        if case.get("parameters", {}).get("unpowered") is True:
            derivation = f"{answer}×1＝{answer}。" + derivation
        else:
            raise ValueError(f"计算应用缺少算式：{case['id']}")
    parameters = case.get("parameters", {})
    if "signed_base" in parameters:
        signed, strength = parameters["signed_base"], parameters["strength"]
        if max(0, signed + strength) != answer:
            raise ValueError(f"精确切击的有符号伤害与原生答案不符：{case['id']}")
        derivation += f"合并力量后取非负值：max(0, {signed}＋{strength})＝{answer}。"
    if not re.search(r"[\u4e00-\u9fff]", derivation):
        derivation = "按题目条件计算：" + derivation
    path = fixture.get("measurement", {}).get("path", "")
    result = {
        "energy": f"结算后剩余{answer}点能量。",
        "block": f"本次增加{answer}点格挡。",
        "enemy_hp": f"目标失去{answer}点生命。",
        "player_hp": f"玩家失去{answer}点生命。",
        "hp": f"玩家失去{answer}点生命。",
    }.get(path, f"本题的结果为{answer}。")
    return f"计算：{derivation.strip()}\n所以，{result}\n{answer}"


def short_answer_eligible(row: Record) -> bool:
    """格式约束只允许真实数值或显式白名单中的短名称，绝不截短自然回答。"""
    metadata = row["metadata"]
    if metadata["question_type"] in {
        "introduction",
        "hidden",
        "common_rule",
        "application",
    }:
        return False
    value = metadata.get("answer_value")
    if type(value) in (int, float):
        return math.isfinite(value)
    if isinstance(value, str):
        allowed = (
            metadata.get("fact_key") in SHORT_NAME_FACTS
            or metadata["question_type"] == "reverse"
        )
        return allowed and bool(value.strip()) and len(value) <= MAX_SHORT_ANSWER_LENGTH
    return False


def hidden_points(entity: Record) -> list[Record]:
    """保留旧批已批准的隐藏事实，答案和依据逐字复用，问法使用新单点池。"""
    path = Path(__file__).with_name("hidden_seeds.json")
    seeds = json.loads(path.read_text())
    return [
        {
            "key": f"hidden/{source['id']}",
            "label": HIDDEN_LABELS[source["id"]],
            "answer": source["answer_text"],
            "answer_text": source["answer_text"],
            "sources": [source["source"]],
            "hidden_seed_id": source["id"],
        }
        for source in seeds
        if source["entity_id"] == entity["id"]
    ]


def _all_sources(entity: Record) -> list[Record]:
    sources = [fact["source"] for fact in entity["facts"]]
    if entity.get("metadata_source"):
        sources.append(entity["metadata_source"])
    return list({json_text(source): source for source in sources}.values())


def _row(
    identifier: str,
    entity: Record,
    question: str,
    answer_text: str,
    sources: list[Record],
    kind: str,
    answer_value: Any = None,
    **metadata: Any,
) -> Record:
    result = qa_row(
        identifier, entity, question, answer_text, sources, kind, answer_value
    )
    result["prompt"][0]["content"] = SYSTEM + NATURAL_INSTRUCTION
    result["metadata"].update(
        format="natural",
        constraint_location="none",
        engineering_authorization="用户明确授权的同20实体短训工程集；非人工结构验收样例",
        **metadata,
    )
    result["metadata"]["short_answer_eligible"] = short_answer_eligible(result)
    return result


def _exam(entities: list[Record], cases: list[Record]) -> list[Record]:
    # 只复用老闭卷 schema/题面生成；显式空cases避免调用旧unsafe夹具。
    _, exam = legacy_questions(entities, cases=[])
    by_id = {entity["id"]: entity for entity in entities}
    for case in cases:
        if case["split"] != "exam" or case["entity_id"] not in by_id:
            continue
        entity = by_id[case["entity_id"]]
        exam.append(
            {
                "id": f"exam/diverse/{case['id']}",
                "category": entity["category"],
                "entity_id": entity["id"],
                "character": entity.get("character", "shared"),
                "question_type": "application",
                "question": case["question"] + "\n" + CALCULATION_INSTRUCTION,
                "answer_type": "number",
                "answer": case["answer"],
                "metadata": {
                    "game_version": GAME_VERSION,
                    "answer_sources": [case["source"]],
                    "template_split": "exam",
                    "parameters": copy.deepcopy(case.get("parameters", {})),
                    "upgraded": case.get("upgraded", False),
                    "case_id": case["id"],
                    "answer_policy": "calculation_last_line",
                },
            }
        )
    return exam


def _choices(value: float, rng: random.Random) -> tuple[str, str, Record]:
    """全部选项为同形纯数值；正确项不携带推导或解释。"""
    offsets = [offset for offset in (-3, -2, -1, 1, 2, 3, 4) if value + offset >= 0]
    rng.shuffle(offsets)
    options = [value] + [value + offset for offset in offsets[:3]]
    rng.shuffle(options)
    choices = dict(zip("ABCD", options, strict=True))
    letter = next(key for key, number in choices.items() if number == value)
    text = "\n".join(f"{key}. {number}" for key, number in choices.items())
    return text, letter, choices


def _apply_formats(rows: list[Record], seed: int) -> None:
    """全体QA的约30%：四格式近等分；公共规则讲解保留完整自然回答。"""
    rng = _rng(seed, "formats")
    target = round(len(rows) * 0.30)
    formats = ["choice", "number", "json", "boolean"]
    quotas = dict.fromkeys(formats, target // len(formats))
    for index in range(target % len(formats)):
        quotas[formats[index]] += 1
    available = [index for index, row in enumerate(rows) if short_answer_eligible(row)]
    rng.shuffle(available)
    selected: list[tuple[int, str]] = []
    # numeric constrained forms只能用确实是单个数值的金标准，不从说明文字猜数。
    for form in ("choice", "number", "boolean", "json"):
        eligible = [
            index
            for index in available
            if form == "json"
            or type(rows[index]["metadata"]["answer_value"]) in (int, float)
        ]
        if len(eligible) < quotas[form]:
            raise ValueError(
                f"{form}格式所需金标准不足：{len(eligible)}/{quotas[form]}"
            )
        if form == "json":
            numeric = [
                index
                for index in eligible
                if type(rows[index]["metadata"]["answer_value"]) in (int, float)
            ]
            numeric_budget = min(len(numeric), max(2, quotas[form] // 2))
            if numeric_budget < 2:
                raise ValueError("JSON至少需要两个真实数值金标，以覆盖数字和选项字母")
            chosen = numeric[:numeric_budget]
            remainder = [index for index in eligible if index not in set(chosen)]
            rng.shuffle(remainder)
            chosen.extend(remainder[: quotas[form] - len(chosen)])
        else:
            chosen = eligible[: quotas[form]]
        selected.extend((index, form) for index in chosen)
        taken = set(chosen)
        available = [index for index in available if index not in taken]
    rng.shuffle(selected)
    truths = [index % 2 == 0 for index in range(quotas["boolean"])]
    rng.shuffle(truths)
    json_numeric_index = rng.randrange(2)
    for index, form in selected:
        row = rows[index]
        metadata = row["metadata"]
        value = metadata["answer_value"]
        question = row["prompt"][1]["content"]
        original_answer = row["completion"][0]["content"]
        json_choice = False
        if form == "json" and type(value) in (int, float):
            json_numeric_index += 1
            json_choice = json_numeric_index % 2 == 0
        if form == "choice" or json_choice:
            options, answer, choices = _choices(value, rng)
            question += "\n" + options
            metadata.update(choices=choices, choice_answer=answer)
            if form == "json":
                question += "\n请选择唯一正确选项，“答案”填选项字母。"
        elif form == "boolean":
            truth = truths.pop()
            offsets = [offset for offset in (-2, -1, 1, 2) if value + offset >= 0]
            claim = value if truth else value + rng.choice(offsets)
            wording = rng.choice(
                (
                    "对这个问题，有人回答了{claim}。请判断这个数值作答是否正确。",
                    "待核对的答案是{claim}；这一作答对吗？",
                    "把答案写成{claim}，是否符合题目条件？",
                    "下面是一份作答：{claim}。它对不对？",
                )
            )
            question += "\n" + wording.format(claim=claim)
            answer = "对" if truth else "错"
            metadata.update(claim_truth=truth, claim_value=claim)
        elif form == "number":
            answer = str(value)
        else:
            answer = value
        if isinstance(answer, str) and len(answer) > MAX_SHORT_ANSWER_LENGTH:
            raise ValueError("格式答案超过短答案上限，禁止截断或输出长段JSON")
        if form == "json":
            completion = json.dumps(
                {"答案": answer}, ensure_ascii=False, allow_nan=False
            )
        else:
            completion = str(answer)
        constraint = rng.choice(FORMAT_INSTRUCTIONS[form])
        location = rng.choice(("system", "user"))
        row["prompt"][0]["content"] = SYSTEM
        if location == "system":
            row["prompt"][0]["content"] += constraint
        else:
            question += "\n" + constraint
        row["prompt"][1]["content"] = question
        row["completion"][0]["content"] = completion
        metadata.update(
            format=form,
            constraint_location=location,
            format_instruction=constraint,
            format_answer_value=answer,
            semantic_answer_text=original_answer,
        )


def make_questions(
    entities: list[Record],
    cases: list[Record] | None = None,
    *,
    rule_rows: list[Record] | None = None,
    seed: int = SEED,
) -> tuple[list[Record], list[Record]]:
    """返回(train, exam)；基础26/实体外追加全部训练应用，显式注入时不启动引擎。"""
    if cases is None:
        cases = cast(list[Record], _application_data("application_cases"))
        if rule_rows is None:
            rule_rows = _application_data("common_rule_rows")
    rule_rows = [] if rule_rows is None else rule_rows
    by_id = {entity["id"]: entity for entity in entities}
    if len(by_id) != len(entities):
        raise ValueError("实体id必须唯一")
    for entity in entities:
        validate_fact_coverage(entity)
    case_ids = [case["id"] for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("应用case id必须唯一")
    for case in cases:
        if case["split"] not in {"train", "exam"}:
            raise ValueError(f"未知应用split：{case['id']}")
        if case["entity_id"] not in by_id:
            raise ValueError(f"应用实体未纳入：{case['id']}")
        _calculation_answer(case)
    exam = _exam(entities, cases)
    exam_questions = {row["question"] for row in exam}
    exam_questions.update(case["question"] for case in cases if case["split"] == "exam")
    rule_counts = Counter(row.get("entity_id", row["rule_id"]) for row in rule_rows)
    train = []
    applications = []
    for entity in entities:
        identity = entity["id"]
        rng = _rng(seed, identity)
        local: list[Record] = []
        pool = list(enumerate(question_variants(entity)))
        rng.shuffle(pool)
        for variant, question in pool[:3]:
            local.append(
                _row(
                    f"diverse/{identity}/intro/{variant}",
                    entity,
                    question,
                    introduction(entity),
                    _all_sources(entity),
                    "introduction",
                    variant=variant,
                    fact_key="introduction",
                )
            )
        effect = reverse_effect(entity)
        local.append(
            _row(
                f"diverse/{identity}/reverse",
                entity,
                f"“{effect}”描述的是哪种{KINDS[entity['category']]}？",
                f"这是{entity['name_zh']}。",
                _all_sources(entity),
                "reverse",
                entity["name_zh"],
                fact_key="name",
            )
        )
        entity_cases = [
            case
            for case in cases
            if case["entity_id"] == identity and case["split"] == "train"
        ]
        # 应用不占基础配额；数量由原生接口决定，允许新增药水和敌人格挡场景。
        signatures = {
            json_text((case["question"], case.get("parameters", {})))
            for case in entity_cases
        }
        if len(signatures) != len(entity_cases):
            raise ValueError(f"{identity}的应用条件重复")
        for case in entity_cases:
            applications.append(
                _row(
                    f"diverse/application/{case['id']}",
                    entity,
                    case["question"],
                    _calculation_answer(case),
                    [case["source"]],
                    "application",
                    case["answer"],
                    case_id=case["id"],
                    parameters=copy.deepcopy(case.get("parameters", {})),
                    upgraded=case.get("upgraded", False),
                )
            )
        # 先为每个已批准隐藏事实保留两种新问法，再用重复单点填剩余预算。
        # 不占用应用条件或公共规则的位置，且保持完整自然回答。
        for point in hidden_points(entity):
            pool = list(enumerate(question_variants(entity, point)))
            rng.shuffle(pool)
            for variant, question in pool[:2]:
                local.append(
                    _row(
                        f"diverse/{identity}/{point['key']}/{variant}",
                        entity,
                        question,
                        point["answer_text"],
                        point["sources"],
                        "hidden",
                        point["answer"],
                        fact_key=point["key"],
                        variant=variant,
                        hidden_seed_id=point["hidden_seed_id"],
                    )
                )
        points = single_points(entity)
        candidates: list[list[tuple[int, str]]] = []
        for point in points:
            pool = [
                (variant, question)
                for variant, question in enumerate(question_variants(entity, point))
                if question not in exam_questions
            ]
            rng.shuffle(pool)
            candidates.append(pool)
        budget = PER_ENTITY - rule_counts[identity]
        cursor = 0
        while len(local) < budget:
            point_index = cursor % len(points)
            point = points[point_index]
            if not candidates[point_index]:
                raise ValueError(f"{identity}/{point['key']}问法不足")
            variant, question = candidates[point_index].pop()
            local.append(
                _row(
                    f"diverse/{identity}/point/{point['key']}/{variant}",
                    entity,
                    question,
                    point["answer_text"],
                    point["sources"],
                    "single_point",
                    point.get("answer"),
                    fact_key=point["key"],
                    variant=variant,
                    context=point.get("context", ""),
                )
            )
            cursor += 1
        if len(local) + rule_counts[identity] != PER_ENTITY:
            raise ValueError(f"{identity}的基础事实／规则超过每实体预算")
        train.extend(local)
    for rule in rule_rows:
        identity = rule.get("entity_id", rule["rule_id"])
        entity = {"id": identity, "category": "common_rules", "character": "shared"}
        train.append(
            _row(
                f"diverse/rule/{rule['id']}",
                entity,
                rule["question"],
                _calculation_answer(rule)
                if type(rule.get("answer_value")) in (int, float)
                else rule["answer_text"],
                [rule["source"]],
                "common_rule",
                rule.get("answer_value"),
                rule_id=rule["rule_id"],
                parameters=copy.deepcopy(rule.get("parameters", {})),
            )
        )
    original_questions = {row["prompt"][1]["content"] for row in train + applications}
    overlap = original_questions & exam_questions
    if overlap:
        raise ValueError(f"训练与闭卷题面重复（加格式约束前）：{sorted(overlap)}")
    # 只对基础记忆题应用短格式配额；应用始终保留真实completion中的自然推导。
    _apply_formats(train, seed)
    calculation_rules = [
        row
        for row in train
        if row["metadata"]["question_type"] == "common_rule"
        and type(row["metadata"].get("answer_value")) in (int, float)
    ]
    for row in applications + calculation_rules:
        row["prompt"][0]["content"] += CALCULATION_INSTRUCTION
        row["metadata"]["answer_policy"] = "calculation_last_line"
    train.extend(applications)
    ids = [row["id"] for row in train + exam]
    if len(ids) != len(set(ids)):
        raise ValueError("训练或闭卷存在重复id")
    return train, exam


def _entities() -> tuple[list[Record], Record]:
    from datagen.knowledge.facts import SAMPLE_IDS, sample_facts

    path = ROOT / "data/knowledge/v0/preview/facts.jsonl"
    entities = _read_jsonl(path) if path.exists() else sample_facts()
    expected = {
        (category, identity) for category, ids in SAMPLE_IDS.items() for identity in ids
    }
    if {(entity["category"], entity["id"]) for entity in entities} != expected or len(
        entities
    ) != 20:
        raise ValueError("只能使用原cards5/relics5/potions5/monsters5")
    provenance = {"cache": str(path.relative_to(ROOT)) if path.exists() else None}
    if path.exists():
        provenance["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return entities, provenance


def _supplement_document(document: Record, supplement: Record) -> None:
    segments = [
        {**source, "code": source.get("code", source.get("text", ""))}
        for source in supplement["sources"]
    ]
    document["text"] += "\n补充结算规则：\n" + supplement["text"]
    for segment in segments:
        document["text"] += f"\n{segment['path']}\n```rust\n{segment['code']}\n```"
    document["metadata"]["sources"].extend(segments)
    document["metadata"]["answer_sources"].extend(supplement["sources"])
    document["metadata"]["diversity_supplement"] = True


def generate_diverse_preview(
    output: Path = DEFAULT_OUTPUT,
    tokenizer: Path = DEFAULT_TOKENIZER,
    *,
    seed: int = SEED,
) -> Record:
    """仅写diverse/preview；三组老文件名与schema可直接用于离线短训。"""
    from datagen.knowledge.source import engine_documents, extract_entity

    output = Path(output).resolve()
    if not output.is_relative_to(DEFAULT_OUTPUT.resolve()):
        raise ValueError("生成物只能放在data/knowledge/v0/diverse下")
    destination = output / "preview"
    count = token_counter(tokenizer)
    entities, facts_provenance = _entities()
    cases = _application_data("application_cases")
    rules = _application_data("common_rule_rows")
    supplements = _application_data("entity_supplements")
    if {row["rule_id"] for row in rules} != REQUIRED_RULES:
        raise ValueError("必须完整覆盖审计的4项规则缺口")
    docs = [
        entity_document(entity, extract_entity(entity["category"], entity["id"]))
        for entity in entities
    ]
    for document in docs:
        supplement = supplements.get(document["metadata"]["entity_id"])
        if supplement:
            _supplement_document(document, supplement)
    engine_path = ROOT / "data/knowledge/v0/preview/engine_documents.jsonl"
    if engine_path.exists():
        engines = _read_jsonl(engine_path)
        inventory: Record = {
            "reused": str(engine_path.relative_to(ROOT)),
            "sha256": hashlib.sha256(engine_path.read_bytes()).hexdigest(),
        }
    else:
        engines, inventory = engine_documents(count)
    if len(engines) != 13:
        raise ValueError("第三组必须保持原13篇公共引擎文档")
    for document in engines:
        document.update(sample_type="engine_document", loss_mode="full_text")
        document.setdefault("metadata", {"game_version": GAME_VERSION})
    qa, exam = make_questions(entities, cases, rule_rows=rules, seed=seed)
    groups = {
        "qa": qa,
        "entity_documents": docs,
        "engine_documents": engines,
        "exam": exam,
        "open_exam": open_questions(entities),
    }
    for name, rows in {
        **groups,
        "facts": entities,
        "applications": cases,
        "common_rules": rules,
    }.items():
        write_jsonl(destination / f"{name}.jsonl", rows)
    qa_hash = hashlib.sha256("".join(json_text(row) for row in qa).encode()).hexdigest()
    configs = {}
    for name, additions in {
        "qa_only": [],
        "qa_entity_code": docs,
        "qa_entity_engine_code": docs + engines,
    }.items():
        rows = qa + additions
        files = ["qa.jsonl"]
        if additions:
            files.append("entity_documents.jsonl")
        if len(additions) > len(docs):
            files.append("engine_documents.jsonl")
        configs[name] = {
            "samples": len(rows),
            "tokens": sum(count(training_text(row)) for row in rows),
            "supervised_tokens": sum(
                count(
                    row["text"]
                    if row.get("loss_mode") == "full_text"
                    else row["completion"][0]["content"]
                )
                for row in rows
            ),
            "qa_sha256": qa_hash,
            "files": files,
            "stage": "engineering_preview",
            "trainer_ready": True,
            "authorization": "用户明确授权的同20实体短训工程集，不含人工结构验收样例",
        }
    formats = Counter(row["metadata"]["format"] for row in qa)
    report = {
        "game_version": GAME_VERSION,
        "stage": "engineering_preview",
        "seed": seed,
        "authorization": "用户明确授权的同20实体短训工程集；不含人工结构验收样例，不作全量训练数据",
        "entity_counts": dict(Counter(entity["category"] for entity in entities)),
        "per_entity": dict(Counter(row["metadata"]["entity_id"] for row in qa)),
        "qa_rows": len(qa),
        "exam_rows": len(exam),
        "formats": dict(formats),
        "constrained": {
            "numerator": len(qa) - formats["natural"],
            "denominator": len(qa),
        },
        "constraint_locations": dict(
            Counter(row["metadata"]["constraint_location"] for row in qa)
        ),
        "boolean_truths": dict(
            Counter(
                str(row["metadata"]["claim_truth"])
                for row in qa
                if row["metadata"]["format"] == "boolean"
            )
        ),
        "rules_in_qa_only": dict(
            Counter(
                row["metadata"]["rule_id"] for row in qa if "rule_id" in row["metadata"]
            )
        ),
        "length_tokens": {
            name: length_stats(
                [
                    count(training_text(row))
                    if name in ("qa", "entity_documents", "engine_documents")
                    else count(row["question"] + json_text(row.get("choices", {})))
                    for row in rows
                ]
            )
            for name, rows in groups.items()
        },
        "sample_configs": configs,
        "facts_provenance": facts_provenance,
        "engine_inventory": inventory,
        "tokenizer": str(tokenizer),
        "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        "token_count_scope": "正文，不含chat template和special tokens",
        "limitations": "原20实体工程集；闭卷仍为老schema，应用留出仅使用新正常执行接口；未纳入结构36样例",
    }
    for name, value in (("config_manifests.json", configs), ("report.json", report)):
        (destination / name).write_text(json_text(value) + "\n")
    license_path = ROOT / "third_party/spire-mentor/sts2-rs/LICENSE"
    (destination / "LICENSE-engine.txt").write_text(license_path.read_text())
    return report
