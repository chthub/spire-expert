"""内容分层回归只用人工结构夹具，不包含游戏正文。"""

import copy

import pytest

from release_tools.content_layers import SCHEMAS, field_inventory, project


def test_event_effect_kept_story_removed():
    event = [
        {
            "id": "SAMPLE",
            "zhs": {
                "name": "名称夹具",
                "description": "剧情夹具",
                "epithet": "称号夹具",
                "dialogue": {"role": [{"text": "对白夹具"}]},
                "options": [
                    {
                        "id": "A",
                        "title": "选项夹具",
                        "description": "效果夹具",
                        "flavor": "风味夹具",
                    }
                ],
                "pages": [{"id": "P", "description": "后续剧情夹具", "options": ["A"]}],
            },
        }
    ]
    before = copy.deepcopy(event)
    public = project(event, SCHEMAS["events"])
    assert public == [
        {
            "id": "SAMPLE",
            "zhs": {
                "name": "名称夹具",
                "options": [
                    {"id": "A", "title": "选项夹具", "description": "效果夹具"}
                ],
                "pages": [{"id": "P", "options": ["A"]}],
            },
        }
    ]
    assert event == before
    fields = field_inventory(event, SCHEMAS["events"])
    assert fields["$[].zhs.options[].description"] == "公开"
    assert fields["$[].zhs.pages[].description"] == "本地"


def test_card_new_field_and_flavor_not_published():
    row = {
        "id": "EXAMPLE",
        "cost": 1,
        "flavor": "风味夹具",
        "unknown_future": "新增字段夹具",
        "desc": {"zhs": {"base": "功能夹具", "flavor": "风味夹具"}},
    }
    public = project([row], SCHEMAS["cards"])[0]
    assert public == {"id": "EXAMPLE", "cost": 1, "desc": {"zhs": {"base": "功能夹具"}}}


def test_character_backstory_and_site_images_not_published():
    source = {
        "characters": [
            {
                "id": "X",
                "eng": {
                    "name": "Fixture",
                    "description": "narrative fixture",
                    "quotes": {"a": "quote fixture"},
                    "image_url": "https://example.invalid/x",
                    "starting_hp": 70,
                },
            }
        ]
    }
    assert project(source, SCHEMAS["misc"]) == {
        "characters": [{"id": "X", "eng": {"name": "Fixture", "starting_hp": 70}}]
    }


def test_shape_change_fails():
    with pytest.raises(TypeError):
        project({"id": "X"}, SCHEMAS["cards"])
