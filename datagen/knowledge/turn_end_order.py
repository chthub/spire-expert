"""回合结束结算顺序题（引擎实证，归入机制讲解类）。

依据 v0.111.0 回合结束流程（上游 ``sts2-core/src/combat_loop.rs``：before_turn_end 后执行充能球被动
``orbs::passive_tick``；回合末被动已击杀最后一个敌人时跳过 after_turn_end 的能力；``hooks.rs`` 注明玩家侧
灾厄在 after_turn_end 结算）：闪电球、冰霜球的回合结束被动先于手牌中灼伤的回合末伤害与玩家身上的灾厄结算（冰霜球先给的格挡能吸收灼伤伤害，但不影响灾厄）。
因此“灾厄足以致死”或“灼伤足以致死”时，只要闪电球被动能打死最后一个敌人，结束回合后是玩家获胜。

每个局面都用夹具（v0.111.0）实际结束回合，读引擎的胜负与生命；只有引擎结果与上述顺序预测一致才出题，
不一致的局面记入报告。题库局面（参数组合）不出现在训练里。
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from datagen.knowledge.engine_verify.harness import FixtureError, Fx

Record = dict[str, Any]
ORB = {
    "Lightning": {
        "evoke": 8,
        "name": "LIGHTNING_ORB.title",
        "passive": 3,
        "type": "Lightning",
    },
    "Frost": {"evoke": 5, "name": "FROST_ORB.title", "passive": 2, "type": "Frost"},
    "Dark": {"evoke": 6, "name": "DARK_ORB.title", "passive": 6, "type": "Dark"},
}
ORB_ZH = {"Lightning": "闪电球", "Frost": "冰霜球", "Dark": "黑暗球"}
TRAIN_SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答。"
    "数值默认指没有其他加成时的牌面值；计算题按题目给出的条件回答。"
)
CHOICE_SYSTEM = (
    "回答《杀戮尖塔2》v0.111.0 的闭卷题。未另行说明时没有其他实体的额外效果。"
    '只输出完整 JSON：{"答案":"选项字母"}，不要写解释。'
)
OUTCOME_ZH = {
    "Victory": "玩家获胜",
    "Defeat": "玩家死亡",
    "Continue": "战斗继续，双方都存活",
}


def _rng(*key: object) -> random.Random:
    return random.Random(
        int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16)
    )


def measure(p: Record) -> Record | None:
    """按参数建局并结束回合：返回胜负、玩家生命、敌人生命。"""
    orbs = p["orbs"]

    def edit(d: Record) -> None:
        d["player"]["orbs"] = [dict(ORB[t], index=i) for i, t in enumerate(orbs)]

    powers = {}
    if p["doom"]:
        powers["DOOM"] = p["doom"]
    if p["focus"]:
        powers["FOCUS"] = p["focus"]
    hand = ["BURN"] * p["burn"] + ["DEFEND_DEFECT"]
    try:
        f = Fx.new(
            "Defect",
            hand=hand,
            draw=["DEFEND_DEFECT"] * 10,
            monsters=["BigDummy"],
            enemy_hp=[p["enemy"]],
            hp=p["hp"],
            max_hp=80,
            energy=3,
            player_powers=powers,
            edit=edit,
        )
        if f.w.get("game_version") != "v0.111.0":
            raise FixtureError("夹具版本不是 v0.111.0")
        f.end_turn()
    except FixtureError:
        return None
    w = f.w
    phase = w["phase"]
    outcome = phase if phase in ("Victory", "Defeat") else "Continue"
    return {
        "outcome": outcome,
        "hp": w["player"]["hp"],
        "enemy": w["encounter"][0]["hp"],
    }


def predict(p: Record) -> Record:
    dmg = sum(3 + p["focus"] for t in p["orbs"] if t == "Lightning")
    if p["enemy"] <= dmg:
        return {"outcome": "Victory", "hp": p["hp"], "enemy": 0}
    block = sum(2 + p["focus"] for t in p["orbs"] if t == "Frost")
    burn = max(2 * p["burn"] - block, 0)
    if burn >= p["hp"]:
        return {"outcome": "Defeat", "hp": 0, "enemy": p["enemy"] - dmg}
    if p["doom"] and p["doom"] >= p["hp"] - burn:
        return {"outcome": "Defeat", "hp": 0, "enemy": p["enemy"] - dmg}
    return {"outcome": "Continue", "hp": p["hp"] - burn, "enemy": p["enemy"] - dmg}


def describe(p: Record) -> str:
    parts = [f"你是故障机器人，生命{p['hp']}"]
    if p["orbs"]:
        counts: dict[str, int] = {}
        for t in p["orbs"]:
            counts[t] = counts.get(t, 0) + 1
        parts.append(
            "充能球栏里有" + "、".join(f"{n}个{ORB_ZH[t]}" for t, n in counts.items())
        )
    else:
        parts.append("没有充能球")
    if p["focus"]:
        parts.append(f"{p['focus']}点集中")
    if p["doom"]:
        parts.append(f"身上有{p['doom']}层灾厄")
    if p["burn"]:
        parts.append(f"手里有{p['burn']}张灼伤")
    parts.append(f"唯一的敌人剩{p['enemy']}点生命且没有格挡")
    return "，".join(parts)


def explain(p: Record, r: Record) -> str:
    dmg = sum(3 + p["focus"] for t in p["orbs"] if t == "Lightning")
    lightning = sum(1 for t in p["orbs"] if t == "Lightning")
    head = OUTCOME_ZH[r["outcome"]]
    if lightning:
        each = f"3＋{p['focus']}＝{3 + p['focus']}点"
        orb = (
            f"回合结束时先结算充能球被动：闪电球造成{each}"
            if lightning == 1
            else f"回合结束时先结算充能球被动：{lightning}个闪电球各造成{each}，共{dmg}点"
        )
    elif "Frost" in p["orbs"]:
        block = sum(2 + p["focus"] for t in p["orbs"] if t == "Frost")
        orb = f"回合结束时先结算充能球被动：冰霜球不造成伤害，但先给你{block}点格挡" + (
            f"，随后灼伤的{2 * p['burn']}点伤害先被格挡吸收" if p["burn"] else ""
        )
    elif p["orbs"]:
        orb = "回合结束时先结算充能球被动，但黑暗球的被动只增长自身、不造成伤害"
    else:
        orb = "没有充能球被动可以先结算"
    if r["outcome"] == "Victory":
        tail = (
            "敌人在被动结算时就死了，战斗立即胜利，之后的"
            + ("灼伤伤害、" if p["burn"] else "")
            + ("灾厄" if p["doom"] else "回合末效果")
            + "不再结算"
        )
    elif r["outcome"] == "Defeat":
        killers = []
        if p["burn"]:
            killers.append(f"手里的灼伤造成{2 * p['burn']}点伤害")
        if p["doom"]:
            killers.append(f"随后灾厄{p['doom']}层不低于剩余生命而致死")
        tail = f"敌人还剩{p['enemy'] - dmg}点生命；" + "，".join(killers)
    else:
        tail = f"敌人还剩{r['enemy']}点生命；玩家结算后剩{r['hp']}点生命" + (
            "，灾厄低于生命不致死" if p["doom"] else ""
        )
    return f"{head}。{orb}；{tail}。"


def grid() -> list[Record]:
    out = []
    for orbs in (
        ["Lightning"],
        ["Lightning", "Lightning"],
        ["Lightning", "Lightning", "Lightning"],
        ["Frost"],
        ["Dark"],
        [],
    ):
        for focus in (0, 1, 2):
            if focus and not orbs:
                continue
            dmg = sum(3 + focus for t in orbs if t == "Lightning")
            for enemy in sorted({max(1, dmg), dmg + 1, 3, 5}):
                for hp, doom, burn in (
                    (10, 12, 0),
                    (10, 10, 0),
                    (10, 6, 0),
                    (2, 0, 1),
                    (4, 0, 1),
                    (6, 5, 1),
                ):
                    out.append(
                        {
                            "orbs": orbs,
                            "focus": focus,
                            "enemy": enemy,
                            "hp": hp,
                            "doom": doom,
                            "burn": burn,
                        }
                    )
    rng = random.Random(20261125)
    rng.shuffle(out)
    return out[:60]


def facts() -> tuple[list[Record], list[Record]]:
    good, bad = [], []
    for p in grid():
        r = measure(p)
        if r is None:
            continue
        exp = predict(p)
        (good if r == exp else bad).append({"params": p, "engine": r, "predicted": exp})
    return good, bad


def split(good: list[Record]) -> tuple[list[Record], list[Record]]:
    train, exam = [], []
    for f in good:
        key = json.dumps(f["params"], sort_keys=True)
        (exam if _rng("teo", key).random() < 0.25 else train).append(f)
    return train, exam


QUESTIONS = (
    "{s}。现在结束回合，没有其他效果，会发生什么？",
    "{s}。直接结束回合后，战斗结果如何？请说明结算先后。",
)


def train_rows(train: list[Record]) -> list[Record]:
    rows = []
    for f in train:
        p, r = f["params"], f["engine"]
        key = json.dumps(p, sort_keys=True)
        h = hashlib.sha256(key.encode()).hexdigest()[:12]
        for i, tmpl in enumerate(QUESTIONS):
            rows.append(
                {
                    "id": f"merged_v4/turn_end_order/{h}/{i}",
                    "sample_type": "qa",
                    "loss_mode": "completion_only",
                    "prompt": [
                        {"role": "system", "content": TRAIN_SYSTEM},
                        {"role": "user", "content": tmpl.format(s=describe(p))},
                    ],
                    "completion": [{"role": "assistant", "content": explain(p, r)}],
                    "metadata": {
                        "game_version": "v0.111.0",
                        "template_split": "train",
                        "source_class": "mechanism",
                        "origin": "merged_v4/turn_end_order",
                        "category": "rules",
                        "entity_id": "TURN_END_ORDER",
                        "question_type": "turn_end_order",
                        "parameters": p,
                        "answer_value": r,
                        "source": "engine_execution",
                    },
                }
            )
    return rows


def exam_items(exam: list[Record]) -> list[Record]:
    items = []
    for f in exam:
        p, r = f["params"], f["engine"]
        key = json.dumps(p, sort_keys=True)
        h = hashlib.sha256(key.encode()).hexdigest()[:12]
        opts = list(OUTCOME_ZH.values())
        _rng("teo-opt", key).shuffle(opts)
        choices = dict(zip("ABC", opts, strict=True))
        items.append(
            {
                "id": f"merged_v4/exam/turn_end_order/{h}",
                "category": "rules",
                "question_type": "turn_end_order",
                "character": "defect",
                "entity_id": "TURN_END_ORDER",
                "question": describe(p)
                + "。玩家在本回合不再行动，直接结束回合；结算完回合结束阶段后，结果是哪一项？",
                "choices": choices,
                "answer": next(
                    k for k, v in choices.items() if v == OUTCOME_ZH[r["outcome"]]
                ),
                "system_prompt": CHOICE_SYSTEM,
                "metadata": {
                    "game_version": "v0.111.0",
                    "template_split": "exam",
                    "source_class": "mechanism",
                    "origin": "merged_v4/turn_end_order",
                    "exam_skill": "consequence",
                    "template_seen": "unseen",
                    "parameters": p,
                    "source": "engine_execution",
                },
            }
        )
    return items
