"""Worktree-confined, offline native host protocol used by combat evaluation."""

from __future__ import annotations

from release_config import path as release_path

import json
import os
import selectors
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parents[1]
PY = W / "upstream/game-v0.111.0/python"
sys.path.insert(0, str(PY))
from sts2env.protocol import parse

D = release_path('COMBAT_HOST_LOCAL_DOTNET', 'local/dotnet')
DLL = Path(
    os.environ.get(
        "AD_HOST_DLL", str(W / "out/combat-host/releases/v2/Sts2Headless.dll")
    )
)


class Host:
    def __init__(self, key: str, capture: Path | None = None, timeout: float = 180):
        root = W / "out/combat-vs-mcts"
        profile = root / "profiles" / key
        profile.mkdir(parents=True, exist_ok=True)
        log_path = root / "logs" / f"{key}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log_path.open("a")
        self.timeout = timeout
        env = dict(
            os.environ,
            HOME=str(profile),
            DOTNET_CLI_HOME=str(profile),
            DOTNET_ROOT=str(D.parent),
            DOTNET_CLI_TELEMETRY_OPTOUT="1",
            DOTNET_NOLOGO="1",
            DOTNET_PROCESSOR_COUNT="1",
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            TMPDIR=str(W / "out/tmp"),
            XDG_RUNTIME_DIR=str(W / "out/tmp"),
            AD_EXPORTER_DLL=str(W / "out/combat-host/serializer/Sts2Headless.dll"),
            STS2_LOCALIZATION_DIR=str(W / "out/game/res/localization/eng"),
        )
        env.pop("AD_CAPTURE_PATH", None)
        if capture is not None:
            env["AD_CAPTURE_PATH"] = str(capture)
        cmd = [
            "bwrap",
            "--die-with-parent",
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
            "--bind",
            str(W / "out/tmp"),
            "/tmp",
            "--bind",
            str(W / "out/shm"),
            "/dev/shm",
            "--chdir",
            str(W),
            str(D),
            str(DLL),
            "serve",
        ]
        if os.environ.get("AD_IN_SANDBOX") == "1":
            cmd = [str(D), str(DLL), "serve"]
        self.p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=env,
            bufsize=0,
            start_new_session=True,
        )
        assert self.p.stdin is not None and self.p.stdout is not None
        self.stdin, self.stdout = self.p.stdin, self.p.stdout
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.stdout, selectors.EVENT_READ)

    def _read(self, n: int, deadline: float) -> bytes:
        out = bytearray()
        while len(out) < n:
            left = deadline - time.monotonic()
            if left <= 0 or not self.selector.select(left):
                raise TimeoutError(
                    f"Native host timeout after {self.timeout}s; pid={self.p.pid}"
                )
            block = os.read(self.stdout.fileno(), n - len(out))
            if not block:
                raise RuntimeError(f"Native host exited: {self.p.poll()}")
            out.extend(block)
        return bytes(out)

    def request(self, req: dict) -> bytes:
        self.stdin.write((json.dumps(req, ensure_ascii=False) + "\n").encode())
        self.stdin.flush()
        deadline = time.monotonic() + self.timeout
        (n,) = struct.unpack("<i", self._read(4, deadline))
        if not 0 <= n <= 100_000_000:
            raise RuntimeError(f"Invalid frame length: {n}")
        body = self._read(n, deadline)
        if len(body) >= 4 and struct.unpack_from("<i", body)[0] == -1:
            raise RuntimeError(body[4:].decode())
        return body

    def obs(self, req: dict):
        return parse(self.request(req))

    def json(self, op: str):
        return json.loads(self.request({"op": op}))

    def close(self, force: bool = False):
        def kill_owned_host():
            try:
                os.killpg(self.p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if self.p.poll() is None:
                self.p.kill()

        try:
            if self.p.poll() is None:
                if force:
                    kill_owned_host()
                else:
                    self.stdin.write(b'{"op":"close"}\n')
                    self.stdin.flush()
                    self.p.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            kill_owned_host()
        finally:
            # Reap the owned process even when kernel/NFS IO delays SIGKILL;
            # cleanup latency must not discard an already-written case result.
            self.p.wait()
            self.selector.close()
            self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
