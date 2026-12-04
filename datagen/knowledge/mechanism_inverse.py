"""机制讲解反推问答：给出结果，问对应的前提或场景。

来源只用已入训、已引擎实证或源码复核的机制讲解正向问答（``source_class=mechanism``），不新写事实：
- 反推问答：给出某条正向问答的结论，问它对应哪种情况；答案复述原题情境并点明结论。
- 反推四选一：同一实体的四个正向情境作选项，选出结论为给定结果的那个；干扰项的结论与目标不同。
每条断言最多各1条。答案（数值与行为）与原正向问答一致，因而与引擎实证一致。
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from typing import Any

Record = dict[str, Any]
TRAIN_SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答。"
    "数值默认指没有其他加成时的牌面值；计算题按题目给出的条件回答。"
)
CHOICE_SYSTEM = (
    "回答《杀戮尖塔2》v0.111.0 的闭卷题。未另行说明时没有其他实体的额外效果，目标有足够生命承受伤害。"
    '只输出完整 JSON：{"答案":"选项字母"}，不要写解释。'
)
SHORT = re.compile(r"^(是|否|会|不会|能|不能|可以|不可以|对|错)[。！]?$")
NATURAL_TEMPLATES = (
    "关于{n}：已知结论是“{a}”。这是在什么情况下得到的？",
    "{n}的某次结算结果为“{a}”。请说出对应的情境。",
    "已知{n}的结论“{a}”，反推一下当时是什么条件？",
)
CHOICE_TEMPLATES = (
    "关于{n}，下面哪种情境的结论是“{a}”？",
    "{n}的结算结果是“{a}”。它对应下面哪一种情况？",
    "已知结论“{a}”，下列关于{n}的情境中哪一个与之相符？",
)


def _rng(*key: object) -> random.Random:
    return random.Random(
        int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:16], 16)
    )


def _informative(row: Record) -> bool:
    answer = row["completion"][0]["content"].strip()
    return not SHORT.match(answer) and 4 <= len(answer) <= 90 and "\n" not in answer


def _situation(question: str) -> str:
    return question.split("\n")[0].strip()


def inverse_rows(
    qa: list[Record], forbidden_pairs: set[tuple[str, frozenset[str]]], normalized: Any
) -> list[Record]:
    mech = [
        r
        for r in qa
        if r["metadata"].get("source_class") == "mechanism"
        and r["metadata"].get("template_split") == "train"
    ]
    by_claim: dict[tuple[str, str], list[Record]] = defaultdict(list)
    by_entity: dict[str, list[Record]] = defaultdict(list)
    for r in mech:
        m = r["metadata"]
        by_claim[(m["entity_id"], str(m["claim_id"]))].append(r)
        by_entity[m["entity_id"]].append(r)
    out: list[Record] = []
    for (entity, claim), rows in sorted(by_claim.items()):
        cands = sorted(
            (r for r in rows if _informative(r)),
            key=lambda r: (-len(r["completion"][0]["content"]), r["id"]),
        )
        if not cands:
            continue
        rng = _rng("mi", entity, claim)
        target = cands[0]
        meta0 = target["metadata"]
        name = meta0.get("name_zh") or entity
        answer = target["completion"][0]["content"].strip().rstrip("。")
        situation = _situation(target["prompt"][1]["content"])
        base_meta = {
            "game_version": meta0.get("game_version", "v0.111.0"),
            "template_split": "train",
            "source_class": "mechanism",
            "origin": "merged_v4/mechanism_inverse",
            "category": meta0.get("category"),
            "entity_id": entity,
            "claim_id": claim,
            "name_zh": name,
            "forward_id": target["id"],
            "verification": meta0.get("verification"),
            "engine_verification": meta0.get("engine_verification"),
        }
        q = rng.choice(NATURAL_TEMPLATES).format(n=name, a=answer)
        out.append(
            {
                "id": f"merged_v4/mechanism_inverse/{entity}/{claim}/natural",
                "sample_type": "qa",
                "loss_mode": "completion_only",
                "prompt": [
                    {"role": "system", "content": TRAIN_SYSTEM},
                    {"role": "user", "content": q},
                ],
                "completion": [
                    {
                        "role": "assistant",
                        "content": f"对应的情境是：{situation.rstrip('？?')}。在这种情况下，结论正是“{answer}”。",
                    }
                ],
                "metadata": {
                    **base_meta,
                    "question_type": "mechanism_inverse",
                    "answer_format": "natural",
                },
            }
        )
        # 干扰项只取同一实体其他断言的情境，避免同一断言的不同问法也符合该结论。
        distract = sorted(
            {
                _situation(r["prompt"][1]["content"])
                for r in by_entity[entity]
                if str(r["metadata"]["claim_id"]) != claim
                and r["completion"][0]["content"].strip().rstrip("。") != answer
            }
            - {situation}
        )
        if len(distract) < 3:
            continue
        options = [situation, *rng.sample(distract, 3)]
        rng.shuffle(options)
        question = rng.choice(CHOICE_TEMPLATES).format(n=name, a=answer)
        if (normalized(question), frozenset(options)) in forbidden_pairs:
            continue
        choices = dict(zip("ABCD", options, strict=True))
        letter = next(k for k, v in choices.items() if v == situation)
        out.append(
            {
                "id": f"merged_v4/mechanism_inverse/{entity}/{claim}/choice",
                "sample_type": "qa",
                "loss_mode": "completion_only",
                "prompt": [
                    {"role": "system", "content": CHOICE_SYSTEM},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"question": question, "choices": choices},
                            ensure_ascii=False,
                        ),
                    },
                ],
                "completion": [
                    {
                        "role": "assistant",
                        "content": json.dumps({"答案": letter}, ensure_ascii=False),
                    }
                ],
                "metadata": {
                    **base_meta,
                    "question_type": "mechanism_inverse_choice",
                    "answer_format": "choice",
                    "choices": choices,
                },
            }
        )
    return out
