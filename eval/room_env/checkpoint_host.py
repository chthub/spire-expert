"""完整RPC重放与Chaotic随机流校验，仅用于恢复实际对局。"""

import copy
import os
from pathlib import Path

from runtime.native.strategic_json_host import JsonHost
from runtime.native.live_env import W


def canonical(value):
    return {
        k: v
        for k, v in value.items()
        if k not in {"start_time", "run_time", "save_time", "win_time"}
    }


class CheckpointHost(JsonHost):
    def __init__(self, key, dll, root):
        self.key, self.dll, self.root = key, dll, root
        self.tape = []
        self.recording = False
        self.binary = False
        os.environ["STS2_GAME_DIR"] = str(W / 'out/game')
        super().__init__(key, dll=dll, root=root)
        self.recording = True
        initial = self.json("dagger_rng")
        self.request({"op": "dagger_rng_restore", "value": initial})

    def obs(self, args):
        before = self.binary
        self.binary = True
        try:
            return super().obs(args)
        finally:
            self.binary = before

    def request(self, args):
        result = super().request(args)
        if self.recording:
            self.tape.append((self.binary, copy.deepcopy(args)))
        return result

    def checkpoint(self):
        save = self.json("strategic_checkpoint")
        rng = self.json("dagger_rng")
        return dict(tape=copy.deepcopy(self.tape), save=save, rng=rng)

    def restore(self, cp):
        self.close()
        self.recording = False
        JsonHost.__init__(self, self.key, dll=self.dll, root=self.root)
        for binary, command in cp["tape"]:
            if binary:
                self.obs(command)
            else:
                self.request(command)
        self.tape = copy.deepcopy(cp["tape"])
        self.recording = True
        assert canonical(self.json("strategic_checkpoint")) == canonical(cp["save"]), (
            "恢复完整存档不相等"
        )
        assert self.json("dagger_rng") == cp["rng"], "恢复Chaotic随机流不相等"
