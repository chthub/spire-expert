"""无需Torch/NumPy的原生宿主JSON通道；二进制观察只排空、不解析。"""

from __future__ import annotations

import json
import os
import selectors
import signal
import struct
import subprocess
import time
from pathlib import Path

from release_config import path as release_path

W = release_path('NATIVE_ROOT', 'local/native')
DOTNET = Path(os.environ.get("LIVE_DOTNET", str(W / "out/dotnet/dotnet")))


class JsonHost:
    def __init__(self, key, dll=None, root=None, capture=None, timeout=240):
        self.timeout = timeout
        folder = Path(root or W / "out/hosts") / key
        folder.mkdir(parents=True, exist_ok=True)
        self.log = (folder / "host.log").open("a")
        env = {
            **os.environ,
            "HOME": str(folder),
            "DOTNET_ROOT": str(DOTNET.parent),
            "DOTNET_CLI_HOME": str(folder),
            "DOTNET_PROCESSOR_COUNT": "1",
            "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "XDG_RUNTIME_DIR": str(folder / "tmp"),
            "TMPDIR": str(folder / "tmp"),
            "AD_EXPORTER_DLL": str(W / "out/combat-host/serializer/Sts2Headless.dll"),
            "STS2_LOCALIZATION_DIR": str(W / "out/game/res/localization/eng"),
        }
        env.pop("AD_CAPTURE_PATH", None)
        if capture is not None:
            capture = Path(capture).resolve()
            env["AD_CAPTURE_PATH"] = str(capture)
        (folder / "tmp").mkdir(exist_ok=True)
        local_bindings = []
        if capture is not None:
            capture.parent.mkdir(parents=True, exist_ok=True)
            local_bindings.extend(["--bind", str(capture.parent), str(capture.parent)])
        if env.get("AD_JSON_LOCAL_MIRROR"):
            for binding in json.loads(Path(env["AD_JSON_LOCAL_MIRROR"]).read_text()):
                local_bindings.extend(
                    ["--ro-bind", binding["target"], binding["source"]]
                )
        command = [
            "bwrap",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--unshare-net",
            "--bind",
            str(W),
            str(W),
            *local_bindings,
            "--bind",
            str(folder),
            str(folder),
            "--bind",
            str(folder / "tmp"),
            "/tmp",
            "--tmpfs",
            "/dev/shm",
            "--bind",
            str(W),
            str(W),
            "--chdir",
            str(W),
            str(DOTNET),
            str(
                dll
                or os.environ.get("AD_STRATEGIC_JSON_DLL")
                or W / "out/strategic-host/releases/v11/Sts2Headless.dll"
            ),
            "serve",
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=env,
            cwd=W,
            bufsize=0,
            start_new_session=True,
        )
        assert self.process.stdin and self.process.stdout
        self.input, self.output = self.process.stdin, self.process.stdout
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.output, selectors.EVENT_READ)

    def _read(self, n, deadline):
        chunks = bytearray()
        while len(chunks) < n:
            left = deadline - time.monotonic()
            if left <= 0 or not self.selector.select(left):
                raise TimeoutError(f"原生宿主{self.timeout}秒无响应")
            block = os.read(self.output.fileno(), n - len(chunks))
            if not block:
                raise RuntimeError("原生宿主退出:" + str(self.process.poll()))
            chunks.extend(block)
        return bytes(chunks)

    def request(self, args):
        self.input.write((json.dumps(args, ensure_ascii=False) + "\n").encode())
        self.input.flush()
        deadline = time.monotonic() + self.timeout
        size = struct.unpack("<i", self._read(4, deadline))[0]
        if not 0 <= size <= 100000000:
            raise RuntimeError("宿主返回非法消息长度")
        data = self._read(size, deadline)
        if len(data) >= 4 and struct.unpack_from("<i", data)[0] == -1:
            raise RuntimeError(data[4:].decode())
        return data

    def obs(self, args):
        import sys

        backend_root = W / "out/combat-runtime"
        backend_python = backend_root / "python" if (backend_root / "python-source-manifest.json").is_file() else W / "upstream/python"
        sys.path.insert(0, str(release_path('ALPHA_PYTHON', str(backend_python))))
        from sts2env.protocol import parse

        data = self.request(args)
        if struct.unpack_from("<i", data)[0] >= 28:
            import importlib.util

            name = "_strategic_protocol28"
            if name not in sys.modules:
                protocol_file = os.environ.get("STS2_ALPHA_PROTOCOL")
                if protocol_file is None:
                    raise ValueError("格式 28+ 需要 STS2_ALPHA_PROTOCOL 指向固定 AlphaDefect 的 python/sts2env/protocol.py")
                spec = importlib.util.spec_from_file_location(name, protocol_file)
                assert spec is not None and spec.loader is not None
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
            parse = sys.modules[name].parse
        self.last_observation = parse(data)
        return self.last_observation

    @property
    def last_obs(self):
        return self.last_observation

    def json(self, op):
        return json.loads(self.request({"op": op}))

    def public_row(self, key, character, ascension, seed, step, tool_mode=True):
        state = self.json("state")
        state.pop("rng_counters", None)
        if state.get("in_combat") or state.get("over"):
            return {"state": state}
        details = self.json("strategic_public")
        player = self.json("player")
        player["snapshot"] = json.loads(player["snapshot"])
        info = self.json("runinfo")
        act = info["act"]
        current = info["acts"][act]
        observation = self.last_observation
        raw = {
            field: getattr(observation, field).tolist()
            for field in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats")
        }
        raw["labels"] = observation.labels
        raw["extra"] = {
            key: value
            for key, value in (observation.extra or {}).items()
            if key == "shop"
        }
        if details.get("event_shop") is not None:
            raw["extra"]["shop"] = details["event_shop"]
        import re

        decision = re.sub(r"(?<!^)(?=[A-Z])", "_", state["decision"]).upper()
        graph = {
            "act": act,
            "name": current["id"],
            "boss": current.get("boss"),
            "second_boss": details.get("second_boss"),
            "nodes": info["map"],
        }
        return {
            "key": key,
            "character": character,
            "ascension": ascension,
            "seed": seed,
            "step": step,
            "tool_mode": tool_mode,
            "schema": "native-strategic-tools-v1",
            "decision": decision,
            "state": state,
            "public_details": details,
            "player": player,
            "map": graph,
            "observation": raw,
            "action": 0,
        }

    def close(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.selector.close()
        self.log.close()
