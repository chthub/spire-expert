"""断言 id → 引擎检查函数／不可检查原因的登记表。"""

from __future__ import annotations

from collections.abc import Callable

from .harness import Result

CHECKS: dict[str, Callable[[], Result]] = {}
SKIPS: dict[str, Result] = {}

# 无法实证的原因分类
RANDOM = "依赖随机且无法固定或无法从观测区分"
RUN_FLOW = "需要整局多房间流程且夹具不支持"
HIDDEN = "绑定未暴露所需状态或无法构造所需前提"
NON_COMBAT = "非战斗界面逻辑"
COOP = "需要多人战斗或队友，单人夹具不支持"
REASON_KINDS = (RANDOM, RUN_FLOW, HIDDEN, NON_COMBAT, COOP)


def aid(category: str, entity: str, claim: str) -> str:
    return f"mechanism/{category}/{entity}/{claim}"


def check(
    category: str, entity: str, claim: str = "1"
) -> Callable[[Callable[[], Result]], Callable[[], Result]]:
    def deco(fn: Callable[[], Result]) -> Callable[[], Result]:
        key = aid(category, entity, claim)
        if key in CHECKS or key in SKIPS:
            raise ValueError(f"重复登记：{key}")
        CHECKS[key] = fn
        return fn

    return deco


def cannot(category: str, entity: str, claim: str, kind: str, note: str) -> None:
    """登记无法实证。"""
    if kind not in REASON_KINDS:
        raise ValueError(kind)
    key = aid(category, entity, claim)
    if key in CHECKS or key in SKIPS:
        raise ValueError(f"重复登记：{key}")
    SKIPS[key] = Result("unverifiable", note=note, reason_kind=kind)


def untestable(category: str, entity: str, claim: str, note: str) -> None:
    """登记断言本身不可检验（表述含糊或没有可观察结果）。"""
    key = aid(category, entity, claim)
    if key in CHECKS or key in SKIPS:
        raise ValueError(f"重复登记：{key}")
    SKIPS[key] = Result("untestable", note=note)
