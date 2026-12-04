"""共享实体说明的中文机制名不能向页面泄漏英文。"""
from sim.descriptions import Descriptions


def test_boss_mechanic_label_is_localized_only_in_chinese():
    data = Descriptions(lang="zhs").entity_data("relics", "LAVA_ROCK")
    assert "首领" in data["description"] and "Boss" not in data["description"]
    english = Descriptions(lang="eng").entity_data("relics", "LAVA_ROCK")
    assert "首领" not in english["description"]
