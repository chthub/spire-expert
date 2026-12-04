"""从固定材料生成检查参数；生产流程不要求逐实体提供检查目录。"""

from __future__ import annotations

import json
from typing import Any

from datagen.knowledge.constraints import GAME_VERSION
from datagen.knowledge.lean_checks import run_check

INSTRUCTIONS = (
    "本批没有逐实体检查目录。请在同一次撰写输出中，为可执行规则填写check_specs，"
    "由通用执行器运行，不写程序代码。不能构造可靠夹具的规则填空列表，留给仅复核。"
    "scenario_hint是合法正常开局参考，可修改deck、hp、relics等公开参数，不能直接设置力量、格挡或牌数值。"
    "不得编造材料未提供的其他牌、遗物和敌人；可使用common_fixture_cards给出的普通牌。"
    "模板有card_damage/power_delta/block_delta/heal_cap/draw_count/generated_card/end_turn_retention/sequence。"
    "每条最多2个spec，每个最多16步。op仅play(card,target可省)、choose(card或index)、drink(slot)、end_turn。"
    "有唯一候选时选择自动完成，不要额外choose。drink通常无需target。"
    "checks的path=player_power/enemy_power(需power)、energy/block/hp/max_hp/enemy_hp/enemy_block/hand_count、"
    "card_count(可指定card,pile,upgraded)、card(card,pile,field)、card_pile。"
    "pile=hand/draw_pile/discard_pile/exhaust_pile/play_pile/all。field=count/upgraded/base_cost/cost_override/"
    "base_damage/base_block/calculated_value/stable_idx。measure=value/delta/loss/count/exists。"
    "card_count已经是整数，使用value，不用count。快照0是已完成开局效果的初态，每步后编号加1，after默认final。"
    "end_turn包含敌方行动和下一玩家回合开始。不能用再次抽到证明保留。"
    "验证顺序可观测中间快照，也可用sequence的sequences:[{id,steps,checks},...]对同源原生clone比较。"
    "单个总伤害不能完整验证打击次数；未覆盖的条件会标仅复核。不要为了提高覆盖率把多条规则捆在一起。"
)
SCHEMA = [
    {
        "template": "上述模板之一",
        "scenario": {"deck": ["材料中的牌ID"], "game_version": GAME_VERSION},
        "steps": [{"op": "play", "card": "材料中的牌ID", "target": 0}],
        "checks": [
            {
                "key": "测量名",
                "path": "enemy_hp",
                "measure": "loss",
                "expected": 1,
                "before": 0,
                "after": "final",
            }
        ],
    }
]


def autonomous_materials(materials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from datagen.knowledge.lean_materials import ROOT, _normal_card

    rows = json.loads(json.dumps(materials))
    card_rows = json.loads((ROOT / "gamedb/v0.111.0/cards.json").read_text())
    roles = {r["id"]: r.get("character", "ironclad") for r in card_rows}
    names = {
        "ironclad": "Ironclad",
        "silent": "Silent",
        "necrobinder": "Necrobinder",
        "defect": "Defect",
        "regent": "Regent",
    }
    common = {
        card: _normal_card(card)
        for card in ("DEFEND_IRONCLAD", "STRIKE_IRONCLAD", "ANGER")
    }
    for row in rows:
        entity, category = row["entity_id"], row["category"]
        row["check_catalog"] = []
        row.pop("rule_seeds", None)
        from datagen.knowledge.material_dependencies import names_and_dependencies

        names_and_dependencies(row)
        # 只有已登记的预览偏差保留先前实际执行值；其余规则由本次模型自行提出验证参数。
        if entity != "SQUEEZE":
            row["facts"].pop("execution", None)
        row["notes"].pop("check_failures", None)
        role = names.get(roles.get(entity, "ironclad"), "Ironclad")
        scenario: dict[str, Any] = {
            "game_version": GAME_VERSION,
            "seed": 0,
            "character": role,
            "deck": ([entity] if category == "cards" else [])
            + ["DEFEND_IRONCLAD", "ANGER"],
            "hp": 78,
            "max_hp": 80,
            "relics": [entity] if category == "relics" else [],
            "potions": [entity] if category == "potions" else [],
            "encounter": "NIBBITS_WEAK",
            "monsters": [entity] if category == "monsters" else ["NIBBIT"],
            "ascension": 0,
        }
        if role == "Necrobinder":
            scenario["relics"].append("BOUND_PHYLACTERY")
        row["scenario_hint"] = scenario
        row["common_fixture_cards"] = common
    return rows


def bind_checks(packet: dict[str, Any], draft: dict[str, Any]) -> None:
    """直接消费断言的JSON字段，无实体名称分支、exec、eval或动态检查函数。"""
    materials = {m["entity_id"]: m for m in packet["materials"]}
    generated = []
    for doc in draft["documents"]:
        for claim in doc["claims"]:
            preset = {
                c["id"] for c in materials[doc["entity_id"]].get("check_catalog", [])
            }
            claim["check_ids"] = [k for k in claim.get("check_ids", []) if k in preset]
            specs = claim.get("check_specs", [])
            if not isinstance(specs, list) or len(specs) > 2:
                raise ValueError("每条断言最多2个参数化检查")
            for i, proposed in enumerate(specs):
                spec = json.loads(json.dumps(proposed))
                if len(spec.get("steps", [])) > 16:
                    raise ValueError("单项参数化检查最多16步")
                identity = f"{doc['entity_id'].lower()}.{claim['id']}.{i}"
                spec["id"] = identity
                spec["scenario"] = {
                    **materials[doc["entity_id"]]["scenario_hint"],
                    **spec.get("scenario", {}),
                }
                result = run_check(spec)
                generated.append(
                    {
                        "entity_id": doc["entity_id"],
                        "id": identity,
                        "description": claim["text"],
                        "spec": spec,
                        "status": result["status"],
                        "observations": result.get(
                            "observations", result.get("sequences")
                        ),
                        "reason": result.get("reason"),
                        "execution": result,
                    }
                )
                claim["check_ids"].append(identity)
    packet["generated_checks"] = generated
