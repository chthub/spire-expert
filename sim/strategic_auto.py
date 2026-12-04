"""局外唯一合法选择的共用自动执行规则与结果投影。"""
from collections.abc import Sequence
from typing import Any

QUERY_ACTIONS = frozenset({"compact_open_flight", "compact_plan", "compact_fly", "query"})


def single_action_is_automatic(actions: Sequence[dict[str, Any]], target_roots: Sequence[Sequence[int]] = ()) -> bool:
    if any(len(roots)>1 for roots in target_roots):
        return False
    if len(actions) != 1 or actions[0]["action"] in QUERY_ACTIONS:
        return False
    return actions[0]["action"] != "compact_follow" or len(actions[0]["cols"]) == 1


def run_result_facts(run: dict[str, Any]) -> dict[str, Any]:
    """从执行器提交后的公开状态提取结果，不读取菜单或随机状态。"""
    return {"生命":run.get("hp"), "最大生命":run.get("max_hp"), "金币":run.get("gold"),
            "牌组张数":len(run.get("deck", [])),
            "药水数量":sum(p is not None for p in run.get("potions", []))}


def automatic_transition_result(before_run: dict[str, Any], after_state: dict[str, Any]) -> dict[str, Any]:
    if after_state.get("in_combat"):
        return {"自动结果":{"结果":"进入战斗"}}
    if after_state.get("over"):
        return {"自动结果":{"结果":"本局胜利" if after_state.get("won") else "本局结束"}}
    return automatic_result(run_result_facts(before_run), run_result_facts(after_state["run"]))


def automatic_result(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """只保留已发生的公开变化，省略已结束的决策页。"""
    changes = {key:value for key,value in after.items() if key != "当前决策" and before.get(key) != value}
    return {"自动结果": changes or {"结果":"当前界面已结算"}}
