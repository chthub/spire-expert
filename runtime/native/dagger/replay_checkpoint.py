"""完整RPC动作带检查点：新建原生宿主重放，原宿主与分支相互隔离。"""

from __future__ import annotations

from release_config import path as release_path

import copy
import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(
    os.environ.get(
        "DAGGER_RUNTIME_ROOT",
        "local/native-runtime"
        if release_path('REPLAY_CHECKPOINT_LOCAL_LIVE_RUN', 'local/native-runtime').exists()
        else str(Path(__file__).resolve().parents[2]),
    )
)
sys.path.insert(0, str(ROOT / "ours"))
import live_env as env
from strategic_json_host import JsonHost

TIMING = {"start_time", "run_time", "save_time", "win_time"}


def canonical(save):
    return {k: v for k, v in save.items() if k not in TIMING}


def digest(save):
    return hashlib.sha256(
        json.dumps(canonical(save), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class ReplayHost(JsonHost):
    def __init__(self, key, *, folder, dll=None, capture=None, global_rng=None):
        self.key = key
        self.folder = Path(folder)
        self.dll = dll
        self.capture = capture
        self.generation = 0
        self.tape = []
        self.recording = True
        self.dll = dll or Path(
            os.environ.get(
                "DAGGER_HOST_DLL",
                str(
                    ROOT
                    / f"out/dagger/host-build/{env.PROFILE}/release/Sts2Headless.dll"
                ),
            )
        )
        # 原生AssemblyLoadContext要求绝对游戏程序集路径；按当前本地部署目录指定。
        os.environ["STS2_GAME_DIR"] = str(ROOT / "out/game")
        super().__init__(key, dll=self.dll, root=folder, capture=capture)
        self.initial_global_rng = global_rng or self.json("dagger_rng")
        self.request({"op": "dagger_rng_restore", "value": self.initial_global_rng})

    step_hook: Callable[..., None] | None = None

    def obs(self, args):
        if self.recording and args.get("op") == "step" and self.step_hook is not None:
            self.step_hook(self, args)
        previous = getattr(self, "last_observation", None)
        result = super().obs(args)
        if args.get("op") == "strategic_observation" and previous is not None:
            # 该只读RPC只重编码候选，不重发同一状态的商店货架等Extra。
            result.extra = copy.deepcopy(previous.extra)
        return result

    def request(self, args):
        result = super().request(args)
        if self.recording:
            self.tape.append(copy.deepcopy(args))
        return result

    def checkpoint(self):
        # 查询本身也在带中，恢复时保持所有只读查询的顺序。
        save = self.json("strategic_checkpoint")
        global_rng = self.json("dagger_rng")
        return {
            "schema": "native-rpc-v2-global-rng",
            "rpc": copy.deepcopy(self.tape),
            "save": save,
            "global_rng": global_rng,
            "digest": digest({"save": canonical(save), "global_rng": global_rng}),
        }

    def restore_into(self, checkpoint):
        self.recording = False
        if getattr(self, "last_observation", None) is not None and not os.environ.get(
            "DAGGER_REUSABLE_RESET"
        ):
            # 原始宿主跨reset保留发现记录；未选修订宿主时用全新进程。
            self.close()
            self.generation += 1
            self.last_observation = None
            JsonHost.__init__(
                self,
                self.key + "-generation-" + str(self.generation),
                root=self.folder,
                dll=self.dll,
            )
        for command in checkpoint["rpc"]:
            if command["op"] in {
                "reset",
                "step",
                "strategic_observation",
                "reseed",
                "resolve",
                "branch",
            }:
                self.obs(command)
            else:
                self.request(command)
        self.tape = copy.deepcopy(checkpoint["rpc"])
        self.recording = True
        actual = self.json("strategic_checkpoint")
        if canonical(actual) != canonical(checkpoint["save"]):
            release_path('REPLAY_CHECKPOINT_LOCAL_RESTORE_INTO_DIFFERENCE_JSON', 'local/restore-into-difference.json').write_text(
                json.dumps(
                    {"expected": checkpoint["save"], "actual": actual},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            raise RuntimeError("复用宿主恢复完整存档不一致")
        if self.json("dagger_rng") != checkpoint["global_rng"]:
            raise RuntimeError("复用宿主恢复全局Chaotic随机流不一致")
        return self

    @classmethod
    def restore(cls, key, checkpoint, *, folder, dll=None):
        host = cls(key, folder=folder, dll=dll)
        host.recording = False
        try:
            for command in checkpoint["rpc"]:
                if command["op"] in {
                    "reset",
                    "step",
                    "strategic_observation",
                    "reseed",
                    "resolve",
                    "branch",
                }:
                    host.obs(command)
                else:
                    host.request(command)
            host.tape = copy.deepcopy(checkpoint["rpc"])
            host.recording = True
            actual = host.json("strategic_checkpoint")
            if canonical(actual) != canonical(checkpoint["save"]):
                path = Path(folder) / key / "restore-difference.json"
                path.write_text(
                    json.dumps(
                        {"expected": checkpoint["save"], "actual": actual},
                        ensure_ascii=False,
                    )
                )
                raise RuntimeError("完整动作恢复存档不一致：" + str(path))
            if host.json("dagger_rng") != checkpoint["global_rng"]:
                raise RuntimeError("恢复全局Chaotic随机流不一致")
            return host
        except BaseException:
            host.close()
            raise
