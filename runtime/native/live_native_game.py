"""原生工具执行器的只读记录扩展；自动动作仍由共用harness选择。"""

from copy import deepcopy

from live_actions import as_call
from sim.native_strategic_game import NativeStrategicGame


def normalized_call(name, args):
    value = deepcopy(args)
    if name == "购买":
        value = {"序列": value.get("序列", []), "离开": value.get("离开", False)}
    elif name == "奖励":
        value = {
            "领取": value.get("领取", []),
            "弃药": value.get("弃药", []),
            "离开": value.get("离开", False),
        }
    return {"name": name, "arguments": value}


class RuntimeGame(NativeStrategicGame):
    def __init__(self, *args, **kwargs):
        self.record_automatic = False
        self.automatic_actions = []
        super().__init__(*args, **kwargs)

    def submit(self, action):
        record = None
        if self.record_automatic:
            surface = self.surface()
            index = next(i for i, a in enumerate(surface.actions) if a == action)
            name, args = as_call(self, index)
            record = {
                "action": deepcopy(action),
                "call": normalized_call(name, args),
                "act": self.row["map"]["act"] + 1,
                "floor": self.row["state"]["run"]["floor"] - 1,
                "used": False,
            }
        steps = super().submit(action)
        if record is not None and steps:
            record["native_steps"] = list(steps)
            self.automatic_actions.append(record)
        return steps

    def consume_source_auto(self, item):
        for record in self.automatic_actions:
            if (
                not record["used"]
                and record["act"] == item["act"]
                and record["floor"] == item["floor"]
                and record["action"] == item.get("action")
            ):
                record["used"] = True
                return record
        return None

    def consume_automatic(self, item):
        wanted = normalized_call(item["name"], item["arguments"])
        for record in self.automatic_actions:
            if (
                not record["used"]
                and record["act"] == item["act"]
                and record["floor"] == item["floor"]
                and record["call"] == wanted
            ):
                record["used"] = True
                return record
        return None
