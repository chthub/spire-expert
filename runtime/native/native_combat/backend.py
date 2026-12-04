"""整局入口的战斗后端：独立harness工作进程返回原子动作，真实宿主逐项执行。"""

# ruff: noqa: BLE001 — 协议边界逐项记录异常，战斗失败整场退回。
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from combat_backends import AlphaDefectBackend, CombatDecision
from native_legacy_combat import bind_action
from native_legacy_combat import observation as legacy_observation

from .binding import native_index, selection_indices, selection_sequence


class Backend:
    native_tools = True

    def __init__(self, role, mode):
        self.role = role
        self.executor = mode
        self.alpha = AlphaDefectBackend(role)
        self.worker = None
        self.records = []
        self.active = False
        self.pending = False
        self.ui = None

    def bind(self, host, job, root, endpoint, key_file, model):
        self.host = host
        self.job = job
        self.root = Path(root)
        self.endpoint = endpoint
        self.key_file = key_file
        self.model = model
        self.log = (self.root / "combat-bridge.jsonl").open("a", buffering=1)

    def emit(self, row):
        self.log.write(json.dumps(row, ensure_ascii=False) + "\n")

    def begin_battle(self):
        self.fallback = False
        self.active = False
        self.pending = False
        self.ui = None
        self.battle = len(self.records)
        self.record = {
            "battle": self.battle,
            "mode": self.executor,
            "fallback": False,
            "requests": 0,
            "forced": 0,
        }
        self.records.append(self.record)

    def start(self):
        if self.worker is None or self.worker.poll() is not None:
            folder = self.root / "combat-worker"
            folder.mkdir(exist_ok=True)
            error = (folder / "stderr.log").open("a")
            python = os.environ.get(
                "NATIVE_COMBAT_PYTHON", "local/python"
            )
            self.worker = subprocess.Popen(
                [python, str(Path(__file__).with_name("worker.py"))],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=error,
                text=True,
                bufsize=1,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "RAYON_NUM_THREADS": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                start_new_session=True,
            )
        raw = self.host.json("native_board")
        context = raw["context"]
        self.send(
            {
                "kind": "start",
                "board": raw,
                "context": {
                    "character": self.role.capitalize(),
                    "ascension": self.job["ascension"],
                    "act": raw["act"],
                    "floor": context["total_floor"],
                    "room_type": context["room_type"].lower(),
                },
                "mode": self.executor,
                "out": str(self.root / "combat-worker" / f"{self.battle:03d}"),
                "endpoint": self.endpoint,
                "key_file": str(self.key_file),
                "model": self.model,
                "scripted": os.environ.get("NATIVE_COMBAT_SCRIPTED") == "1",
            }
        )
        self.active = True

    def send(self, value):
        assert self.worker is not None and self.worker.stdin is not None
        self.worker.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
        self.worker.stdin.flush()

    def after(self, terminal=False):
        self.send(
            {
                "kind": "after",
                "board": self.host.json("native_board"),
                "terminal": terminal,
            }
        )
        self.pending = False

    def read(self):
        assert self.worker is not None and self.worker.stdout is not None
        while True:
            line = self.worker.stdout.readline()
            if not line:
                raise RuntimeError("harness工作进程退出")
            message = json.loads(line)
            self.emit({"battle": self.battle, **message})
            if message["kind"] == "request_record":
                self.record["requests"] += 1
            elif message["kind"] == "forced_end_turn":
                self.record["forced"] += 1
            else:
                return message

    def choose(self, obs, context):
        try:
            if not self.active and not self.fallback:
                self.start()
            if self.fallback:
                return self.alpha_action()
            if self.ui is not None:
                choice = self.host.json("native_board").get("native_choice")
                if choice and self.ui:
                    item = self.ui.pop(0)
                    return CombatDecision(
                        selection_indices(obs, choice, item),
                        self.executor,
                        {"ui_only": True},
                    )
                self.ui = None
            if self.pending:
                self.after()
            message = self.read()
            if message["kind"] == "fallback":
                raise RuntimeError(message["reason"])
            if message["kind"] == "finished":
                raise RuntimeError("本体尚在战斗但harness已结束")
            action = message["action"]
            raw = self.host.json("native_board")
            self.pending = True
            if action["action"] == "choose":
                choice = raw["native_choice"]
                picked = list(action["selection"])
                self.ui = selection_sequence(choice, picked)
                if not self.ui:
                    raise ValueError("空选择未提供确认")
                return CombatDecision(
                    selection_indices(obs, choice, self.ui.pop(0)), self.executor
                )
            return CombatDecision(
                native_index(obs, raw, action), self.executor, {"atomic": action}
            )
        except Exception as error:
            self.record.update(
                fallback=True, reason=type(error).__name__ + ":" + str(error)
            )
            self.emit({"kind": "fallback_committed", **self.record})
            self.fallback = True
            if self.worker is not None and self.worker.poll() is None:
                self.worker.terminate()
                self.worker.wait(timeout=10)
            self.worker = None
            return self.alpha_action()

    def alpha_action(self):
        obs, native, current = legacy_observation(self.host)
        result = self.alpha.choose(obs, {})
        return CombatDecision(
            bind_action(result.action, native, current),
            "AlphaDefect",
            {"fallback": True, "reason": self.record.get("reason")},
        )

    def finish(self):
        if self.active and not self.fallback:
            try:
                if self.pending:
                    self.after(terminal=True)
                message = self.read()
                self.record["result"] = message
                if message["kind"] == "fallback":
                    self.record.update(fallback=True, reason=message["reason"])
            except Exception as error:
                self.record.update(fallback=True, reason=str(error))
        self.emit({"kind": "battle_finished", **self.record})
        self.active = False

    def close(self):
        if self.worker is not None and self.worker.poll() is None:
            self.send({"kind": "close"})
            self.worker.wait(timeout=15)
        if hasattr(self, "log"):
            self.log.close()
