"""沿用冻结桥的公开可观测状态核对；牌堆未知顺序只比较多重集。"""

from combat_compare import compare_board
from import_state import encode


def differences(a, b):
    result = compare_board(a, b)
    key = "$.deck.draw_pile"
    if key in result:
        x, y = result[key]
        if (
            isinstance(x, list)
            and isinstance(y, list)
            and sorted(x, key=encode) == sorted(y, key=encode)
        ):
            result.pop(key)
    return result
