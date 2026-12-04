"""战斗代打协议；宿主始终独占原生状态，后端只返回候选引用。"""

from dataclasses import dataclass, field
from typing import Any, Protocol

import live_env as env


@dataclass(frozen=True)
class CombatDecision:
    action: int
    executor: str
    details: dict[str, Any] = field(default_factory=dict)


class CombatBackend(Protocol):
    def choose(self, observation: Any, context: dict[str, Any]) -> CombatDecision: ...


class AlphaDefectBackend:
    def __init__(self, role):
        self.network = env.load_network(role)

    def choose(self, observation, context):
        return CombatDecision(env.infer(self.network, observation), "AlphaDefect")


class ModelCombatBackend:
    """预留模型战斗入口：未来由战斗工具harness返回原生候选引用。"""

    def choose(self, observation, context):
        raise NotImplementedError("model：待接回合页、战斗工具和模型会话")


class ModelSimulationBackend:
    """预留诚实推演入口：不允许从context传入未来牌序与随机流。"""

    def choose(self, observation, context):
        raise NotImplementedError("model-simulation：待接模型战斗与诚实推演工具")


def make_backend(name, role):
    if name == "alphadefect":
        return AlphaDefectBackend(role)
    if name in {"llm", "llm+rollout", "model", "model-simulation"}:
        from native_combat.backend import Backend

        mode = {"model": "llm", "model-simulation": "llm+rollout"}.get(name, name)
        return Backend(role, mode)
    raise ValueError("未知战斗后端：" + name)
