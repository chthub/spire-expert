"""机制数据的版本、任务牌与事件纳入约束。"""

GAME_VERSION = "v0.111.0"
EXCLUDED_EVENT_IDS = frozenset(
    {
        "ABYSSAL_BATHS",
        "FAKE_MERCHANT",
        "PUNCH_OFF",
        "SPIRALING_WHIRLPOOL",
        "SUNKEN_TREASURY",
        "TRIAL",
        "WATERLOGGED_SCRIPTORIUM",
        "WELCOME_TO_WONGOS",
        "WOOD_CARVINGS",
    }
)
UNPLAYABLE_QUEST_CARD_IDS = frozenset({"DOWSING"})
PREVIEW_EXECUTION_DISCREPANCY_IDS = frozenset({"SQUEEZE"})


def validate_target(
    category: str, entity_id: str, *, play_question: bool = False
) -> None:
    if category in {"event", "events"} and entity_id in EXCLUDED_EVENT_IDS:
        raise ValueError(f"未完成事件禁止进入训练与题库：{entity_id}")
    if play_question and entity_id in UNPLAYABLE_QUEST_CARD_IDS:
        raise ValueError(f"不可打出的任务牌禁止生成打出类题目：{entity_id}")
