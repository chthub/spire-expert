"""冻结知识数据的定点修订表；键为原记录 ID。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

Record = dict[str, Any]
U32 = "docs/U32事件资格核对.md"
U33 = "docs/战后自选奖励.md"
U38 = "docs/默认随机变化核对.md"
CHOIR = "至少149金币，且玩家遗物袋至少有一件当前可用的遗物。"
GROVE = "至少100金币，且牌组至少有两张可变化的牌；永恒牌不计。"
BRIDGE = "已通过楼层数大于6，且牌组至少有一张可移除的牌。"
HOLES = "牌组至少有一张能接受完美契合的牌：可打出、未附魔，且不是状态、诅咒或任务牌。符合这些条件的X费牌也可以。"
ENTROPY = "回合开始、抽牌后，熵从当前手牌变化等同于层数的牌。手牌多于层数时由玩家选足层数，不能跳过；手牌数不超过层数时自动全选，空手不变化。按选中顺序为每张牌随机抽取一个合格结果，替换其战斗副本，不改主牌组。战斗已结束或正在结束时不触发。"
SWIPE = "偷窃草蜢成功偷走一张牌后增加一层顺走，从抽牌堆或弃牌堆移走合格牌。击杀持牌者后，战后可取回原牌或放弃；取回才加回主牌组，放弃或让它携牌逃跑会永久失去那张牌。"


@dataclass(frozen=True)
class QA:
    issue: str
    answer: str | bool
    question: str | None = None


QUESTIONS: dict[str, QA] = {}
for entity, edits in {
    "LUMINOUS_CHOIR": {
        "12": QA("U32", CHOIR),
        "13": QA("U32", CHOIR + "进贡用的是进入事件后显示的本次报价。"),
        "14#protocol": QA(
            "U32",
            False,
            "正好有149金币，但玩家遗物袋已经没有当前可用的遗物，冷光合唱团还能通过自身入池检查吗？",
        ),
        "15": QA("U32", CHOIR),
        "16": QA("U32", CHOIR),
        "17": QA("U32", CHOIR),
    },
    "MORPHIC_GROVE": {
        "6": QA("U32", GROVE),
        "7": QA(
            "U32",
            "达不到。" + GROVE,
            "变形灵林谷的金币门槛已经达标，但只有一张牌能变化，这样符合入池条件吗？",
        ),
        "8#protocol": QA(
            "U32", True, "变形灵林谷的入池门槛是至少100金币和至少两张可变化的牌，对吗？"
        ),
        "9": QA("U32", GROVE),
        "10": QA("U32", GROVE),
        "11": QA("U32", GROVE),
    },
    "SLIPPERY_BRIDGE": {
        "6": QA("U32", BRIDGE),
        "7": QA("U32", "不一样。" + BRIDGE),
        "9": QA("U32", BRIDGE),
        "10": QA("U32", BRIDGE),
        "11": QA("U32", BRIDGE),
    },
    "FIELD_OF_MAN_SIZED_HOLES": {
        "6": QA("U32", HOLES),
        "7": QA("U32", HOLES),
        "9": QA("U32", HOLES, "想遇到人形洞穴之地时，该怎样筛出能接受完美契合的牌？"),
        "10": QA("U32", HOLES),
        "11": QA("U32", HOLES),
    },
}.items():
    QUESTIONS.update(
        {f"batch2/qa/events/{entity}/{num}": edit for num, edit in edits.items()}
    )

QUESTIONS.update(
    {
        "batch2/qa/events/FIELD_OF_MAN_SIZED_HOLES/12": QA(
            "U32目标", "从可移除的牌中选最多两张移除，再加入凡庸。"
        ),
        "batch2/qa/events/FIELD_OF_MAN_SIZED_HOLES/13#protocol": QA(
            "U32目标", "抵抗诱惑"
        ),
        "batch2/qa/events/FIELD_OF_MAN_SIZED_HOLES/14": QA(
            "U32目标",
            "抵抗诱惑移除最多两张可移除牌，再加入凡庸；进入你的洞给一张合格牌施加完美契合。",
        ),
        "batch2/qa/events/FIELD_OF_MAN_SIZED_HOLES/16": QA(
            "U32目标", "移除最多两张可移除牌，再在牌组加入凡庸。"
        ),
        "batch2/qa/events/FIELD_OF_MAN_SIZED_HOLES/17#protocol": QA("U32目标", "A"),
        "batch2/qa/events/FIELD_OF_MAN_SIZED_HOLES/20": QA(
            "U32目标",
            "进入你的洞给一张合格牌施加完美契合；抵抗诱惑移除最多两张可移除牌，再加入凡庸。",
        ),
        "batch2/qa/events/FIELD_OF_MAN_SIZED_HOLES/v2_target_choice/0#protocol": QA(
            "U32目标", "可移除牌多于两张时由你选两张；不超过两张时自动全选。"
        ),
        "batch2/qa/events/FIELD_OF_MAN_SIZED_HOLES/v2_target_choice/1#protocol": QA(
            "U32目标",
            "抵抗诱惑只选可移除牌；进入你的洞只选能接受完美契合的牌：可打出、未附魔、非状态、诅咒或任务牌，X费本身不限制。",
        ),
        "batch2/qa/events/FIELD_OF_MAN_SIZED_HOLES/v2_target_choice/2#protocol": QA(
            "U32目标",
            "不能主动少选或跳过。可移除牌多于两张时须选两张；不足时只移除实际可移除的牌。",
        ),
        "batch2/qa/events/LUMINOUS_CHOIR/19#protocol": QA("U32目标", "探入菌肉"),
        "batch2/qa/events/LUMINOUS_CHOIR/v2_target_choice/0#protocol": QA(
            "U32目标", "可移除牌多于两张时由你选择两张；不超过两张时自动全选。"
        ),
        "batch2/qa/events/LUMINOUS_CHOIR/v2_target_choice/2#protocol": QA(
            "U32目标", "不能主动跳过或少选；有足够目标时移除两张，目标不足时全部移除。"
        ),
        "batch2/qa/events/MORPHIC_GROVE/v2_target_choice/0#protocol": QA(
            "U32目标",
            "由玩家从合格的原牌中选两张；候选不多于两张时自动全选。任务牌与第一次变化生成的牌都不在候选中，替代牌由效果随机产生。",
        ),
        "batch2/qa/powers/ENTROPY/1": QA(
            "U38",
            "由玩家从当前手牌选足层数。手牌数不超过层数时自动全选。",
            "熵的变化对象由谁选？",
        ),
        "batch2/qa/powers/ENTROPY/3": QA(
            "U38",
            "可以。全部当前手牌都是候选。",
            "有两层熵、手里超过两张牌时，能把末尾那张作为第一张变化目标吗？",
        ),
        "batch2/qa/powers/ENTROPY/4": QA(
            "U38",
            "玩家确认的选择顺序；自动全选时按手牌顺序。",
            "多张手牌被熵选中后，按哪个顺序抽取变化结果？",
        ),
        "mechanism/cards/ENTROPY/1/qa/0": QA(
            "U38", "可以。两层熵要选两张，你可以选愤怒和打击。"
        ),
        "mechanism/cards/ENTROPY/1/qa/2": QA(
            "U38",
            "两种顺序都可以选防御；牌在手里的位置不限制选择。",
            "熵有1层，手牌先后为防御、愤怒，或为愤怒、防御。两种情况下都能指定防御为变化目标吗？",
        ),
        "mechanism/cards/ENTROPY/1/qa/3": QA(
            "U38",
            "不能少选，也不能跳过。当前手牌多于层数，必须选足2张。",
            "熵有2层、手里有3张牌，能只变化一张或放弃变化吗？",
        ),
        "mechanism/cards/ENTROPY/1/qa/4": QA(
            "U38", "不需要。空手时没有目标，直接继续回合。"
        ),
        "merged_v6/mechanism_causal/cards/ENTROPY/1/why": QA(
            "U38",
            "规则：熵变化的数量取层数与现有手牌数的较小值。\n应用：空手时数量为0，不弹出选牌。\n结论：无需确认。",
            "为什么手牌为空时，熵不用确认就继续结算？",
        ),
        "merged_v6/mechanism_causal/cards/ENTROPY/1/contrast": QA(
            "U38",
            "第一种由玩家从三张手牌中选两张；第二种只有一张可以变，直接变化那张。手牌数不超过层数时自动全选。",
            "比较熵的选牌：2层且抽牌后有3张手牌，与3层且抽牌后有1张手牌，分别怎么选？",
        ),
        "merged_v6/mechanism_causal/cards/ENTROPY/1/correct": QA(
            "U38",
            "这个说法不成立。熵可选任意两张当前手牌，也包括最后两张；只有手牌数不超过层数时才自动全选。",
            "有人说两层熵在三张手牌中只能变化前两张。这个说法成立吗？",
        ),
    }
)

DOCS = {
    "batch2/document/events/LUMINOUS_CHOIR": (
        "U32",
        f"# 冷光合唱团\n出现：第一幕的密林。{CHOIR}备用队列计入，额外兜底遗物不计。\n探入菌肉：从可移除的牌中选最多两张移除，再加入孢子心灵。\n供奉：可支付本次显示的报价时，花费100至149金币并获得一件随机遗物。",
    ),
    "batch2/document/events/MORPHIC_GROVE": (
        "U32",
        f"# 变形灵林谷\n出现：第一幕的密林。{GROVE}\n大群变形灵：失去全部金币，选择两张原牌进行默认随机变化；选牌还排除任务牌，第一次的产物不能充当第二次的原牌。\n落单变形灵：增加5点生命上限，同时回复5点生命。",
    ),
    "batch2/document/events/SLIPPERY_BRIDGE": (
        "U32",
        f"# 滑脚木桥\n出现：密林、暗港、巢穴、荣耀。{BRIDGE}\n跨越：永久移除当前展示的牌。\n再撑一会：首次失去3点生命，以后每次多失去1点，并重选待丢失牌。首次优先选择可移除的非基础牌；重选时优先选择不同牌种且此前未展示过的可移除牌，找不到优先目标时从可移除牌中选择。",
    ),
    "batch2/document/events/FIELD_OF_MAN_SIZED_HOLES": (
        "U32",
        f"# 人形洞穴之地\n出现：第二幕的巢穴。{HOLES}\n抵抗诱惑：选择可移除牌，移除最多两张后加入凡庸。\n进入你的洞：按同一资格选择一张牌施加完美契合。",
    ),
    "batch2/document/powers/ENTROPY": (
        "U38",
        f"# 熵\n{ENTROPY}\n全部当前手牌都可选，包括不可打出、状态、诅咒和永恒牌。",
    ),
    "batch2/document/powers/SWIPE": (
        "U33",
        f"# 顺走\n{SWIPE}\n取回保留原牌的升级和附魔，不占普通卡牌奖励，也不会回到本场手牌。金币独立结算。",
    ),
}


def mark(row: Record, issue: str, path: str) -> None:
    meta = row["metadata"]
    meta["v7_revision"] = issue
    for key in (
        "answer_sources",
        "question_evidence",
        "template_similarity",
        "review",
        "basis_fact_text",
    ):
        meta.pop(key, None)
    meta["answer_sources"] = [{"kind": "rule_reference", "path": path}]


OLD_REMOVE = "移除2张牌，之后获得1张凡庸诅咒。"
NEW_REMOVE = "移除最多两张可移除牌，之后加入凡庸。"


def revise_qa(row: Record, edit: QA) -> None:
    if row["id"] == "batch2/qa/events/FIELD_OF_MAN_SIZED_HOLES/17#protocol":
        user = row["prompt"][1]
        payload = json.loads(user["content"])
        if payload["choices"][edit.answer] != OLD_REMOVE:
            raise ValueError("抵抗诱惑的选项与修订表不一致")
        payload["choices"][edit.answer] = NEW_REMOVE
        user["content"] = json.dumps(payload, ensure_ascii=False)
        if "choices" in row["metadata"]:
            row["metadata"]["choices"] = payload["choices"]
    if edit.question is not None:
        user = row["prompt"][1]
        if user["content"].startswith("{"):
            payload = json.loads(user["content"])
            payload["question"] = edit.question
            user["content"] = json.dumps(payload, ensure_ascii=False)
        else:
            user["content"] = edit.question
    meta = row["metadata"]
    if isinstance(edit.answer, bool):
        if meta["answer_format"] != "yes_no":
            raise ValueError(f"判断题格式不匹配：{row['id']}")
        meta["answer_value"] = edit.answer
        answer = json.dumps({"答案": edit.answer}, ensure_ascii=False)
    else:
        answer = edit.answer
        if row["completion"][0]["content"].startswith('{"答案":'):
            answer = json.dumps({"答案": edit.answer}, ensure_ascii=False)
        elif meta.get("answer_format", "natural") != "natural":
            raise ValueError(f"自然问答格式不匹配：{row['id']}")
        if "answer_value" in meta:
            meta["answer_value"] = edit.answer
    row["completion"][0]["content"] = answer
    mark(row, edit.issue, U32 if edit.issue.startswith("U32") else U38)


HOLES_OPTIONS = (
    "batch2/exam/events/FIELD_OF_MAN_SIZED_HOLES/0",
    "batch2/exam/events/FIELD_OF_MAN_SIZED_HOLES/1",
)
EXAM_IDS = (
    "merged_v3/exam/powers/ENTROPY/supplement/0",
    "batch2/exam/powers/SWIPE/0",
    *HOLES_OPTIONS,
)


def revise_exam(row: Record) -> None:
    if row["id"] == "merged_v3/exam/powers/ENTROPY/supplement/0":
        row["question"] = (
            "判断下面关于“熵”的说法是否成立：回合开始抽牌后，如果手牌超过熵的层数，玩家必须选满该层数对应的张数，再随机变化这些目标。"
        )
        mark(row, "U38", U38)
    elif row["id"] == "batch2/exam/powers/SWIPE/0":
        row["choices"][row["answer"]] = SWIPE.replace("一层顺走", "一层该状态")
        mark(row, "U33", U33)
    elif row["id"] in HOLES_OPTIONS:
        letter = row["answer"]
        old, new = (
            (OLD_REMOVE, NEW_REMOVE)
            if row["id"] == HOLES_OPTIONS[0]
            else (
                "选择1张合格牌，施加1层完美契合附魔。",
                "选择一张能接受完美契合的牌，对它施加完美契合；符合资格的X费牌也可以选。",
            )
        )
        if row["choices"][letter] != old:
            raise ValueError(f"人形洞穴之地的选项与修订表不一致：{row['id']}")
        row["choices"][letter] = new
        mark(row, "U32目标", U32)


# 同一文档中的其他代码块照旧保留；用正式路径的规则说明替换冲突的片段。
ENGINE_RULES = {
    "engine_content_events_mod_1": (
        "U32",
        U32,
        {
            "fn:deck_has_basic_card": "木雕要求牌组至少有一张可移除的基础牌。",
            "fn:any_enchantable_deck_card": "人形洞穴之地："
            + HOLES
            + "螺旋漩涡要求至少有一张可接受涡旋的基础打击或防御。",
            "fn:slippery_bridge_allowed": "滑脚木桥：" + BRIDGE,
            "fn:luminous_choir_allowed": "冷光合唱团：" + CHOIR,
            "fn:morphic_grove_allowed": "变形灵林谷：" + GROVE,
        },
    ),
    "engine_core_combat_loop_2": (
        "U37–U39",
        U38,
        {
            "fn:run_after_player_turn_start_cluster": ENTROPY
            + "默认变化按所属牌池，不按显示颜色或状态稀有度选池。伤口、晕眩在战斗外也走状态牌池；心灵腐化属于衍生池，在战斗中排除同池不能生成的牌。",
        },
    ),
    "engine_core_card_rewards_1": (
        "U28–U30",
        "docs/模拟器问题追踪.md",
        {
            "fn:roll@647": "进阶0开局药水基础掉率为40%，精英在当次额外加12.5个百分点；普通命中后基础值减10个百分点，落空后加10。白兽雕像强制掉落时不抽掉率、不改基础值。战斗牌奖与角色商店牌在判定稀有度没有候选时，按普通、罕见、稀有的环形顺序找下一档；战斗保底按原判定更新，升级和商店定价按实际稀有度。商店遗物袋逐档向上仍无合格商品时，上架售价1金币的头环。",
        },
    ),
    "engine_core_lib_11": (
        "U42",
        "docs/药水与宝箱选择.md",
        {
            "fn:legal_actions": "单体敌人目标药水逐个列出可命中的存活敌人；冻结协议沿用空目标的兼容动作。群体和自身目标不按敌人数展开。",
        },
    ),
    "engine_core_run_manager_1": (
        "U42–U45",
        "docs/药水与宝箱选择.md",
        {
            "fn:get_available_actions": "可操作的战斗中，单体敌人目标药水可以指定任一可命中的存活敌人；还可主动弃瓶。合法的战斗外页面可用随时型药水或弃瓶。可选动作受页面、目标和药水类型限制。",
        },
    ),
    "engine_core_run_manager_3": (
        "U44",
        U33,
        {
            "fn:advance_after_card_reward": "固定奖励流程处理完卡牌奖励后继续推进；开启自选奖励时，处理完一项先回原奖励页，未处理的其他奖品保留，也可离开并放弃它们。",
        },
    ),
    "engine_core_run_manager_2": (
        "U33、U44、U45",
        U33,
        {
            "fn:resolve_treasure_room": "标准宝箱开箱结算金币和藏宝图奖励后，有遗物时可拿取或放弃；只有拿取会触发拾取效果，空箱不询问。",
            "fn:exit_combat_and_transition": "战后金币自动入账。开启自选奖励时，各奖品可任意顺序领取或逐项放弃，也可直接离开；单独领取遗物触发的选择先处理完，再返回原奖页。",
            "fn:offer_combat_room_rewards": "满栏时不能直接领取奖励药水，但奖品仍保留，可以先丢弃一瓶再领取。击杀持牌的偷窃草蜢后，取回原牌与正常牌奖彼此独立；跳过取回永久失去原牌。",
        },
    ),
}


def revise_engine(row: Record) -> None:
    issue, path, rules = ENGINE_RULES[row["id"]]
    remaining = []
    found = set()
    for src in row["metadata"]["sources"]:
        symbol = src["symbol"]
        precise = f"{symbol}@{src['start_line']}"
        if precise in rules:
            symbol = precise
        if symbol not in rules:
            remaining.append(src)
            continue
        excerpt = f"```rust\n{src['code']}\n```"
        if row["text"].count(excerpt) != 1:
            raise ValueError(f"引擎片段未唯一匹配：{row['id']}／{symbol}")
        row["text"] = row["text"].replace(excerpt, rules[symbol], 1)
        found.add(symbol)
    if found != rules.keys():
        raise ValueError(f"引擎片段不完整：{row['id']}／{rules.keys() - found}")
    row["metadata"]["sources"] = remaining
    mark(row, issue, path)


# 复查新语料时拦截有确切含义的旧措辞；正误题中的明确反例由 ID 修订确认。
OBSOLETE = re.compile(
    r"按熵的层数从当前手牌最前方|熵的目标按手牌顺序自动确定|熵不让玩家选牌|偷窃者死亡时，将其偷走的牌标记为已经追回|可打出、费用固定、未附魔|牌组至少2张牌。|已通过楼层数大于6，牌组至少1张牌"
)
