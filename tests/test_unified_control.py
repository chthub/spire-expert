"""角色进阶配额、整数token微调与任务进程回收。"""
import random
import signal

import pytest

from train.sft.unified_balance import near, waterfill
from train.sft.unified_control import wait_managed


def test_equal_category_budget_and_sparse_category_capacity():
    result = waterfill({'商店': 10, '篝火': 100, '奖励': 100}, 100)
    assert result == {'商店': 10, '篝火': 45, '奖励': 45}
    assert sum(result.values()) == 100


def test_integer_token_replacement_reaches_exact_budget():
    items = [({}, {}, {'input_ids': [0]*size}) for size in (30, 30, 40)]
    for seed in range(10):
        selected = near(items, 60, random.Random(seed))
        assert sum(len(x[-1]['input_ids']) for x in selected) == 60


def test_service_waits_without_touching_busy_gpu(monkeypatch):
    from train.sft import unified_eval, unified_gpu

    monkeypatch.setenv('STS2_UNIFIED_GPUS', '0,1,2,3')
    states = iter([{g: (f'gpu-{g}', 3400 if g == 3 else 0) for g in range(8)}, {g: (f'gpu-{g}', 0) for g in range(8)}])
    apps = iter([[('gpu-3', 42)], []])
    sleeps = []
    monkeypatch.setattr(unified_gpu, 'snapshot', lambda: next(states))
    monkeypatch.setattr(unified_gpu, 'applications', lambda: next(apps))
    monkeypatch.setattr(unified_gpu.time, 'sleep', sleeps.append)
    assert unified_eval.wait_for_gpus() == list(range(8))
    assert sleeps == [30]


def test_stop_service_removes_only_its_scratch(monkeypatch, tmp_path):
    from train.sft import unified_eval

    monkeypatch.setattr(unified_eval, 'LIVE', tmp_path)
    cache = tmp_path / 'service/cache'
    ours = cache / 'scratch-1234-0-1'
    other = cache / 'scratch-5678-0-2'
    ours.mkdir(parents=True)
    other.mkdir()
    (cache / 'model').mkdir()

    class Worker:
        pid = 1234

        def poll(self):
            return 0

        def wait(self, timeout):
            assert timeout == 180
            return 0

    unified_eval.stop_service(Worker())
    assert not ours.exists()
    assert other.is_dir()
    assert (cache / 'model').is_dir()


def test_interruption_stops_only_started_process_group(monkeypatch):
    signals = []
    monkeypatch.setattr('os.killpg', lambda pid, sig: signals.append((pid, sig)))

    class Worker:
        pid = 12345
        args = ('测试子进程',)
        done = False
        calls = 0

        def wait(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise KeyboardInterrupt
            self.done = True
            return 0

        def poll(self):
            return 0 if self.done else None

    worker = Worker()
    with pytest.raises(KeyboardInterrupt):
        wait_managed(worker)
    assert signals == [(12345, signal.SIGTERM)]
    assert worker.done
