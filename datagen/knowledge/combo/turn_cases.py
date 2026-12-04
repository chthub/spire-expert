"""五角色原生整手夹具；每个角色三道训练、两道闭卷。"""

from __future__ import annotations

from typing import Any

Record = dict[str, Any]


def case(
    character: str,
    hand: list[str],
    relics: list[str],
    mechanics: list[str],
    *,
    draw: int = 0,
    minimum_block: int = 0,
    fixed: list[str] | None = None,
    enemy_block: int = 0,
) -> Record:
    return {
        "character": character,
        "hand": hand,
        "relics": relics,
        "mechanics": mechanics,
        "draw_count": draw,
        "minimum_block": minimum_block,
        "fixed": fixed,
        "enemy_block": enemy_block,
    }


TRAIN = [
    case(
        "Ironclad",
        ["INJURY", "TWIN_STRIKE", "BASH", "BODY_SLAM+1", "DEFEND_IRONCLAD+1"],
        ["VAJRA"],
        ["能力", "力量", "多段", "易伤", "零费"],
        enemy_block=5,
    ),
    case(
        "Ironclad",
        ["BATTLE_TRANCE", "TRUE_GRIT+1", "FIEND_FIRE", "ANGER", "IRON_WAVE"],
        ["CHARONS_ASHES"],
        ["抽牌", "消耗", "生成牌", "零费"],
        draw=5,
    ),
    case(
        "Ironclad",
        ["WHIRLWIND", "RAGE", "BREAKTHROUGH", "THUNDERCLAP", "SHRUG_IT_OFF"],
        ["CHEMICAL_X"],
        ["X费", "易伤", "抽牌", "格挡约束"],
        draw=3,
        minimum_block=14,
    ),
    case(
        "Silent",
        ["DEADLY_POISON", "OUTBREAK+1", "MIRAGE", "NEUTRALIZE", "ADRENALINE"],
        ["SNECKO_SKULL"],
        ["中毒", "立即触发中毒", "虚弱", "零费", "抽牌"],
        draw=3,
    ),
    case(
        "Silent",
        ["PREPARED", "MEMENTO_MORI", "DAGGER_SPRAY", "DEFLECT", "DASH"],
        ["TOUGH_BANDAGES"],
        ["抽牌", "弃牌", "弃牌增伤", "格挡约束"],
        draw=3,
        minimum_block=13,
    ),
    case(
        "Silent",
        ["CORROSIVE_WAVE", "BACKFLIP", "SHIV", "POISONED_STAB", "CLOAK_AND_DAGGER"],
        ["SNECKO_SKULL"],
        ["抽牌施毒", "中毒转格挡", "生成牌"],
        draw=3,
    ),
    case(
        "Defect",
        ["DARKNESS", "DUALCAST", "BEAM_CELL", "LEAP", "WOUND"],
        ["DATA_DISK"],
        ["黑暗球", "激发", "集中", "易伤"],
    ),
    case(
        "Defect",
        ["COLD_SNAP", "GLACIER+1", "MULTI_CAST", "HOTFIX+1", "BARRAGE"],
        ["DATA_DISK", "CHEMICAL_X"],
        ["冰霜球", "激发", "X费", "格挡约束"],
        minimum_block=25,
    ),
    case(
        "Defect",
        ["FUSION", "DOUBLE_ENERGY", "SUNDER", "BOOT_SEQUENCE", "CHARGE_BATTERY"],
        ["LETTER_OPENER"],
        ["等离子球", "能量", "零费", "遗物触发"],
    ),
    case(
        "Necrobinder",
        ["BLIGHT_STRIKE", "TIMES_UP", "SHROUD", "DEFY", "DEATHS_DOOR"],
        ["BAG_OF_MARBLES"],
        ["灾厄", "灾厄转伤害", "易伤", "格挡"],
        enemy_block=3,
    ),
    case(
        "Necrobinder",
        ["DOUBT", "UNLEASH", "BONE_SHARDS", "FEAR", "DEFEND_NECROBINDER"],
        ["BOUND_PHYLACTERY"],
        ["奥斯提", "召唤", "易伤", "多段"],
    ),
    case(
        "Necrobinder",
        ["SHROUD", "SCOURGE", "DEATHS_DOOR+1", "ERADICATE", "LANTERN_KEY"],
        ["CHEMICAL_X"],
        ["灾厄", "灾厄转格挡", "X费", "抽牌"],
        draw=3,
    ),
    case(
        "Regent",
        ["GATHER_LIGHT", "GLOW", "FALLING_STAR", "ASTRAL_PULSE", "BURN"],
        ["DIVINE_RIGHT"],
        ["星星", "易伤", "抽牌", "多段"],
        draw=3,
    ),
    case(
        "Regent",
        ["BEAT_INTO_SHAPE", "BULWARK", "CONQUEROR", "SUMMON_FORTH", "STRIKE_REGENT"],
        ["REGALITE"],
        ["铸造", "生成牌", "君王之剑", "格挡"],
    ),
    case(
        "Regent",
        ["BEGONE", "COLLISION_COURSE", "ARSENAL", "FEEDING_FRENZY", "CLOAK_OF_STARS"],
        ["REGALITE"],
        ["选择", "变化", "生成牌", "力量", "星星"],
        draw=3,
    ),
]
EXAM = [
    case(
        "Ironclad",
        ["HEMOKINESIS", "HEADBUTT", "POMMEL_STRIKE", "CLUMSY", "UNRELENTING"],
        ["AKABEKO"],
        ["重放", "选择", "已知抽牌", "多段"],
        draw=5,
    ),
    case(
        "Ironclad",
        [
            "BREAK",
            "UPPERCUT",
            "ASHEN_STRIKE",
            "PERFECTED_STRIKE",
            "DEFEND_IRONCLAD",
        ],
        ["AKABEKO"],
        ["先古", "易伤", "虚弱", "能量分配"],
    ),
    case(
        "Silent",
        ["CLOAK_AND_DAGGER+1", "FINISHER", "BACKSTAB", "DASH", "ACCURACY"],
        ["SHURIKEN"],
        ["生成牌", "零费", "多段", "能力"],
    ),
    case(
        "Silent",
        ["STORM_OF_STEEL", "PREDATOR", "FOOTWORK", "ESCAPE_PLAN", "DODGE_AND_ROLL"],
        ["TOUGH_BANDAGES"],
        ["弃牌", "生成牌", "零费", "敏捷"],
        draw=3,
    ),
    case(
        "Defect",
        ["COOLHEADED", "HOLOGRAM", "CLAW", "HYPERBEAM", "DEFRAGMENT"],
        ["ODDLY_SMOOTH_STONE"],
        ["冰霜球", "抽牌", "选择", "回收"],
        draw=3,
    ),
    case(
        "Defect",
        ["CHILL", "QUADCAST", "GO_FOR_THE_EYES", "GUNK_UP", "SHADOW_SHIELD"],
        ["DATA_DISK"],
        ["冰霜球", "激发", "多段", "生成牌", "格挡约束"],
        minimum_block=35,
    ),
    case(
        "Necrobinder",
        ["DAZED", "FEAR+1", "HANG", "DEFY+1", "DEFILE"],
        ["AKABEKO"],
        ["能力", "灾厄", "易伤", "多段"],
        enemy_block=7,
    ),
    case(
        "Necrobinder",
        ["BODYGUARD+1", "DEFEND_NECROBINDER", "FLATTEN", "FETCH", "BONE_SHARDS+1"],
        ["ORNAMENTAL_FAN"],
        ["奥斯提", "零费", "抽牌", "格挡约束"],
        draw=3,
        minimum_block=21,
    ),
    case(
        "Regent",
        ["HEAVENLY_DRILL", "BIG_BANG", "DYING_STAR", "GUIDING_STAR", "CELESTIAL_MIGHT"],
        ["CHEMICAL_X"],
        ["X费", "星星", "铸造", "选择", "多段"],
        draw=3,
    ),
    case(
        "Regent",
        ["FINESSE", "HEIRLOOM_HAMMER", "LUNAR_BLAST", "BULWARK+1", "HIDDEN_CACHE"],
        ["REGALITE"],
        ["无色", "复制", "生成牌", "铸造", "格挡约束"],
        draw=3,
        minimum_block=16,
    ),
]
