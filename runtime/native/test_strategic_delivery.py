"""紧凑续接与默认参数省略不丢样例类别。"""
from sim.compact_view import format_compact_text
from strategic_tool_delivery import room_categories


def test_card_target_category_after_decision_patch():
    room={'room_type':'?事','turns':[
        {'role':'user','page_type':'EVENT','text':format_compact_text({'公开局面':{'当前决策':{'标题':'事件','选项':[]}}})},
        {'role':'user','page_type':'CARD_SELECT','text':format_compact_text({'局面更新':{'当前决策更新':{'更新':{'标题':'选择目标','用途':'变化'}}}})},
    ]}
    categories,_=room_categories(room)
    assert 'TRANSFORM' in categories


def test_omitted_default_potion_action_is_use():
    categories,_=room_categories({'room_type':'店','turns':[{'role':'assistant','text':'{"name":"药水","arguments":{"药水":1}}'}]})
    assert 'OUTSIDE_POTION' in categories
