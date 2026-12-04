"""只探测共用harness的自动动作，不执行原生状态变换。"""

from eval.strategic_tool_harness import StrategicToolHarness
from sim.native_strategic_game import NativeStrategicGame


class AutoFound(Exception):
    def __init__(self, action):
        self.action = action


class NativeFound(Exception):
    def __init__(self, index):
        self.index = index


class Probe:
    def __init__(self, surface):
        self.current = surface

    def surface(self):
        return self.current

    def follow_plan(self):
        return None

    def submit(self, action):
        raise AutoFound(action)


def automatic_native(row, adapter, game=None):
    game = game or NativeStrategicGame(None, adapter, lambda step: row)
    surface = game.surface()
    harness = StrategicToolHarness(Probe(surface), lambda messages: 0, 32768, 768)
    try:
        harness.automatic()
    except AutoFound as chosen:
        # native_groups用于来源动作归组；实际执行统一走submit的动态绑定。
        mirror = NativeStrategicGame(None, adapter, lambda step: row)

        def first_native(index):
            raise NativeFound(index)

        mirror._advance = first_native
        try:
            mirror.submit(chosen.action)
        except NativeFound as native:
            return native.index
        raise ValueError("自动动作未提交任何原生动作")
    return None
