"""事件与任务牌的硬性纳入规则。"""

import pytest

from datagen.knowledge.constraints import (
    EXCLUDED_EVENT_IDS,
    PREVIEW_EXECUTION_DISCREPANCY_IDS,
    UNPLAYABLE_QUEST_CARD_IDS,
    validate_target,
)


def test_unfinished_events_exactly_nine_and_excluded():
    assert EXCLUDED_EVENT_IDS == {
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
    for entity_id in EXCLUDED_EVENT_IDS:
        with pytest.raises(ValueError, match="未完成事件"):
            validate_target("events", entity_id)


def test_quest_card_and_preview_exception():
    assert UNPLAYABLE_QUEST_CARD_IDS == {"DOWSING"}
    assert PREVIEW_EXECUTION_DISCREPANCY_IDS == {"SQUEEZE"}
    with pytest.raises(ValueError, match="不可打出"):
        validate_target("cards", "DOWSING", play_question=True)
    validate_target("cards", "DOWSING")
    validate_target("cards", "SQUEEZE", play_question=True)
