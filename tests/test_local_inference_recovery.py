import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.local_vllm_service import Startup, device_minors, docker_preflight
from scripts.local_weight_cache import GIB, cache
from scripts.run_phase_guard import PhaseGuard


class TestLocalRecovery(unittest.TestCase):
    def test_disk_guard(self):
        with patch('scripts.local_weight_cache.shutil.disk_usage') as usage:
            usage.return_value.free = 907 * (1 << 20)
            with self.assertRaisesRegex(RuntimeError, str(GIB)):
                docker_preflight()
            usage.return_value.free = GIB
            docker_preflight()

    def test_device_minor_is_not_smi_index(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'pci-address'
            p.mkdir()
            (p/'information').write_text('Model: A100\nGPU UUID: \tGPU-test\nDevice Minor: \t4\n')
            self.assertEqual(device_minors(Path(d)), {'GPU-test': 4})

    def test_slow_loading_advances_after_old_deadline(self):
        state = Startup(0, 0)
        for minute, shard in ((5, 1), (18, 13), (33, 16), (40, 17), (50, 18)):
            state.observe(f'\rLoading safetensors checkpoint shards (eager): 95% Completed | {shard}/18 [01:00]',
                          minute * 60)
            self.assertIsNone(state.timeout(minute * 60, 1800, 7200))
        state.observe('readiness heartbeat\rLoading safetensors checkpoint shards | 18/18', 51 * 60)
        self.assertEqual(state.timeout(80 * 60, 1800, 7200), '启动有效进度停滞')
        state.observe('Application startup complete', 119 * 60)
        self.assertEqual(state.timeout(120 * 60, 1800, 7200), '启动总时限')

    def test_failures_are_stage_scoped_and_survive_restart(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            journal, alert = root/'journal.json', root/'alert.json'
            guard = PhaseGuard(journal, alert, 'same')
            self.assertIsNone(guard.failure('readiness', 'one', 'first'))
            self.assertIsNone(guard.failure('rollout', 'two', 'different phase'))
            guard = PhaseGuard(journal, alert, 'same')
            self.assertIsNone(guard.failure('readiness', 'one', 'same attempt'))
            block = guard.failure('readiness', 'three', 'second')
            self.assertEqual(block['failures'], 2)
            self.assertEqual(json.loads(alert.read_bytes())['cause'], 'repeated_stage_failure')
            guard = PhaseGuard(journal, alert, 'same')
            self.assertEqual(guard.blocker('readiness'), block)
            self.assertIsNone(PhaseGuard(journal, alert, 'new verified backend').blocker('readiness'))

    def test_stall_guard_ignores_repeated_heartbeats(self):
        clock = [0]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            guard = PhaseGuard(root/'journal.json', root/'alert.json', 'rev', now=lambda: clock[0])
            for t in (0, 1790, 3580, 5370):
                clock[0] = t
                self.assertIsNone(guard.observe('rollout', {'finished': t//1790 + 1}))
            clock[0] += 1799
            self.assertIsNone(guard.observe('rollout', {'finished': 4}))
            clock[0] += 1
            self.assertEqual(guard.observe('rollout', {'finished': 4})['cause'], 'effective_progress_stalled')

    def test_read_only_cache_with_reverification(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as srcdir, tempfile.TemporaryDirectory(dir='/dev/shm') as local:
            source, parent = Path(srcdir), Path(local)
            (source/'model.safetensors').write_bytes(b'weights')
            path = parent/'model'
            with (patch('scripts.local_weight_cache.check_space', side_effect=RuntimeError('low disk')),
                  self.assertRaisesRegex(RuntimeError, 'low disk')):
                cache(source, path, parent/'progress.json', 1, 1)
            self.assertFalse(path.exists())
            try:
                manifest = cache(source, path, parent/'progress.json', 1, 1)
                self.assertEqual(manifest, cache(source, path, parent/'progress.json', 1, 1))
                self.assertEqual(path.stat().st_mode & 0o222, 0)
                self.assertEqual((path/'model.safetensors').stat().st_mode & 0o222, 0)
                self.assertEqual((source/'model.safetensors').read_bytes(), b'weights')
                (path/'model.safetensors').chmod(0o600)
                (path/'model.safetensors').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, '缓存损坏'):
                    cache(source, path, parent/'progress.json', 1, 1)
            finally:
                if path.is_dir():
                    path.chmod(0o700)
