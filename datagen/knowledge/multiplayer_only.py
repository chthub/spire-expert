"""联机专属实体名单（v0.111.0）：单人游戏遇不到，知识数据整批排除。单点维护。

依据：
- 卡牌：上游 ``sts2-content/src/cards/spec_index.rs::is_multiplayer_only``，逐条对应 C#
  ``CardMultiplayerConstraint.MultiplayerOnly``；单人奖励池、商店、变化与事件选牌都用它过滤
  （对应 C# ``CardFactory.FilterForPlayerCount``）。共37张，v0.113.0 的 Fool 联机牌不在本版本数据里。
- 遗物：``MASSIVE_SCROLL``（巨大卷轴，选1张联机牌入组）在单人涅奥选项中被移除
  （上游 ``relics/neow_relics.rs`` “PositiveOptions minus MassiveScroll (multiplayer)”）。
- 能力状态：只由上面的联机牌施加的同名能力，以及拦截（INTERCEPT）对应的被掩护（COVERED）。
- 游戏本体 v0.111.1 导出的联机专属清单（gamedb/raw/game_loc/v0.111.1/联机专属清单.txt）逐 ID 相同：37 张牌、
  巨大卷轴（MassiveScroll.IsAllowed 要求玩家数>1）、药水无专属；另有 4 个联机徽章（不属于知识实体）。
- 药水、事件、敌人行为：按英文描述检索 another/other/all players、ally、everyone、anyone 并读源码，
  未发现单人不可遇到的项；FOUL_POTION（“对所有玩家和敌人造成伤害”）单人也会遇到，保留。
"""

from __future__ import annotations

MULTIPLAYER_CARDS = frozenset(
    {
        "BEACON_OF_HOPE",
        "BELIEVE_IN_YOU",
        "BLADE_SYMPHONY",
        "BLAZE",
        "CACOPHONY",
        "CONCOCT",
        "CONSTELLATION",
        "COORDINATE",
        "DEMONIC_SHIELD",
        "ENERGY_SURGE",
        "FADE",
        "FLANKING",
        "GANG_UP",
        "GLIMPSE_BEYOND",
        "HAMMER_TIME",
        "HIBERNATE",
        "HUDDLE_UP",
        "IGNITION",
        "IMITATION_LEARNING",
        "INTERCEPT",
        "KNOCKDOWN",
        "LARGESSE",
        "LEGION_OF_BONE",
        "LIFT",
        "MIDNIGHT",
        "MIMIC",
        "ONE_FOR_ALL",
        "OUTRAGE",
        "PLOT",
        "RALLY",
        "SNEAKY",
        "SOULBOUND",
        "TAG_TEAM",
        "TANK",
        "THE_BALL",
        "TUTOR",
        "UNDERWORLD",
    }
)
MULTIPLAYER_RELICS = frozenset({"MASSIVE_SCROLL"})
MULTIPLAYER_POWERS = frozenset(
    {
        "BEACON_OF_HOPE",
        "CACOPHONY",
        "CONCOCT",
        "COORDINATE",
        "COVERED",
        "FADE",
        "FLANKING",
        "HAMMER_TIME",
        "HIBERNATE",
        "IMITATION_LEARNING",
        "INTERCEPT",
        "KNOCKDOWN",
        "ONE_FOR_ALL",
        "SNEAKY",
        "SOULBOUND",
        "TAG_TEAM",
        "TANK",
        "UNDERWORLD",
    }
)
# 拿不准、待用户确认，暂不排除：
UNCERTAIN = {
    "LEADERSHIP": "能力“领袖气质”（其他所有盟友额外造成1点伤害）；游戏本体 v0.111.1 源码中除能力定义外没有任何施加来源，属于未启用内容。",
}
MULTIPLAYER_ENTITIES = MULTIPLAYER_CARDS | MULTIPLAYER_RELICS | MULTIPLAYER_POWERS
