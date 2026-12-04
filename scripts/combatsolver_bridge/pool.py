"""真 CombatSolver 离线宿主的常驻进程池。

每个工作进程只初始化一次游戏与模组（约 2.2 秒），之后逐场从标准输入读任务（宿主补丁 SpireResident），
免去每场新进程的约 3 秒开销与 1—6 秒即时编译预热；默认用服务器 GC（堆数＝并行度）。同配置同并行度下
结果与 ``spec.run_harness``（每场一个新进程）相同。上帝视角诊断（NOSL）：结果只用于战斗上限诊断与局外
选项的战损估计，不进入模型输入、训练标签或正式评测。

用法::

    with HarnessPool(workers=48) as pool:
        res = pool.run(spec, ["--profile", "Medium", ...], milestone=None)

``run`` 可在多个线程里同时调用，空闲进程按先到先得分配；返回值与 ``run_harness`` 同形（exit、wall、
turn1、metrics、solver_metrics_wall、plan、steps…）。单场超时或进程崩溃时该进程被杀掉并在下一场重启。
"""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from scripts.combatsolver_bridge.spec import (
    DOTNET,
    ROOT,
    collect_outputs,
    harness_env,
    harness_path,
)

DONE = "@@SPIRE_JOB_DONE"
DEFAULT_WORKDIR = ROOT / "runtime/combatsolver/pool"


class ResidentWorker:
    """一个常驻宿主进程（固定 CombatSolver 版本与并行度对应的 GC 堆数）。"""

    def __init__(self, workdir: Path, *, rev: str | None = None, dop: int = 1, gc_server: bool = True,
                 extra_env: dict[str, str] | None = None) -> None:
        self.workdir, self.rev, self.dop, self.gc_server = workdir, rev, dop, gc_server
        self.extra_env = dict(extra_env or {})
        self.proc: subprocess.Popen[str] | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.jobs = 0
        self.restarts = 0

    def _start(self) -> None:
        self.workdir.mkdir(parents=True, exist_ok=True)
        env = harness_env(dop=self.dop, gc_server=self.gc_server)
        env.update(SPIRE_BRIDGE_RESIDENT="1", **self.extra_env)
        self.proc = subprocess.Popen([str(DOTNET), str(harness_path(self.rev))], env=env, cwd=str(ROOT),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1)
        self.lines = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc, self.lines), daemon=True).start()

    @staticmethod
    def _pump(proc: subprocess.Popen[str], lines: queue.Queue[str | None]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        self.proc = None

    def _kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.proc = None
        self.restarts += 1

    def run(self, spec: dict[str, Any], args: list[str], *, milestone: str | None = None, dump: bool = True,
            prefix: dict[str, Any] | None = None, timeout: float = 1800) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        assert self.proc is not None and self.proc.stdin is not None
        # 首场的输出目录同时是模组日志目录，常驻期间保留；每场只清掉上一场的产物文件。
        out = self.workdir / "job"
        out.mkdir(parents=True, exist_ok=True)
        for child in out.iterdir():
            if child.name != "logs":
                shutil.rmtree(child) if child.is_dir() else child.unlink()
        (out / "spec.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
        job: dict[str, Any] = {"spec": str(out / "spec.json"), "out": str(out),
                               "args": [*args, *(["--milestone", milestone] if milestone else [])]}
        if dump:
            job["dump"] = str(out / "turn1.json")
        if prefix is not None:
            (out / "prefix.json").write_text(json.dumps(prefix, ensure_ascii=False), encoding="utf-8")
            job["prefix"] = str(out / "prefix.json")
        started = time.monotonic()
        self.proc.stdin.write(json.dumps(job, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        tail: list[str] = []
        code: int | None = None
        while True:
            remaining = timeout - (time.monotonic() - started)
            try:
                line = self.lines.get(timeout=max(0.1, remaining))
            except queue.Empty:
                self._kill()
                code = -9
                tail.append("timeout")
                break
            if line is None:  # 进程退出（原生崩溃等）
                code = self.proc.wait() if self.proc else -1
                self.proc = None
                self.restarts += 1
                code = code if code not in (None, 0) else -1
                break
            if line.startswith(DONE):
                code = int(line.split("rc=")[1].split()[0])
                break
            tail.append(line)
            del tail[:-60]
        self.jobs += 1
        result: dict[str, Any] = {"exit": code, "wall": time.monotonic() - started, "resident": True}
        if code != 0:
            result["tail"] = "".join(tail)[-3000:]
        result = collect_outputs(out, result)
        if prefix is not None and (out / "prefix.json.out.json").exists():
            result["prefix"] = json.loads((out / "prefix.json.out.json").read_text(encoding="utf-8"))
        return result


class HarnessPool:
    """固定数量的常驻宿主进程；``run`` 线程安全，阻塞到有空闲进程并跑完该场。"""

    @property
    def size(self) -> int:
        return len(self._all)

    def __init__(self, workers: int, *, dop: int = 1, rev: str | None = None, workdir: Path | None = None,
                 gc_server: bool = True, extra_env: dict[str, str] | None = None) -> None:
        base = Path(workdir or DEFAULT_WORKDIR).resolve() / f"{rev or 'default'}_dop{dop}_{time.strftime('%H%M%S')}_{id(self):x}"
        self.dop, self.rev = dop, rev
        self._all = [ResidentWorker(base / f"w{i:03d}", rev=rev, dop=dop, gc_server=gc_server, extra_env=extra_env)
                     for i in range(workers)]
        self._free: queue.Queue[ResidentWorker] = queue.Queue()
        for worker in self._all:
            self._free.put(worker)
        self.base = base

    def run(self, spec: dict[str, Any], args: list[str], **kwargs: Any) -> dict[str, Any]:
        """args 不含 --dop（由池统一给）；其余同 ``ResidentWorker.run``。"""
        worker = self._free.get()
        try:
            return worker.run(spec, [*args, "--dop", str(self.dop)], **kwargs)
        finally:
            self._free.put(worker)

    def close(self) -> None:
        for worker in self._all:
            worker.close()
        shutil.rmtree(self.base, ignore_errors=True)

    def __enter__(self) -> HarnessPool:  # noqa: PYI034
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
