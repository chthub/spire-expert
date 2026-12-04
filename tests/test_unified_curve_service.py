"""共享GPU时只选空闲设备，不检查或停止其它设备上的服务。"""

import os
from types import SimpleNamespace

from train.sft import unified_curve_service as service


def test_busy_cards_not_selected():
    module = SimpleNamespace(
        gpu_snapshot=lambda: {i: (f"GPU-{i}", 0 if i < 6 else 71000) for i in range(8)}
    )
    assert service.wait_free(module, 2) == list(range(6))


def test_foreign_card_does_not_abort_our_wave(monkeypatch):
    instance = service.Services.__new__(service.Services)
    instance.children = []
    instance.uuids = {"GPU-OWN"}
    monkeypatch.setattr(
        service.subprocess,
        "check_output",
        lambda *a, **k: f"GPU-BUSY, {os.getpid()}\nGPU-OWN, {os.getpid()}\n",
    )
    monkeypatch.setattr(service, "own_process_count", lambda root: 75)
    instance.check()
