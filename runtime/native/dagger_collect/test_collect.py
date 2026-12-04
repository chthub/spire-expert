"""种子隔离、整数配额与固定服务卡号的最小回归。"""
from release_config import path as release_path
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from runtime.native.dagger_collect import batch

class CollectionTests(unittest.TestCase):

    def test_seed_isolation_and_allocation(self):
        jobs = batch.jobs()
        self.assertEqual(len(jobs), 2000)
        seeds = {j['seed'] for j in jobs}
        self.assertEqual(len(seeds), 2000)
        self.assertEqual(set(Counter((j['character'] for j in jobs)).values()), {400})
        blocked = set(json.loads(Path(str(release_path('DATA_ROOT', 'data') / 'strategic_teacher_v1/exclusions.json')).read_text())['excluded_seeds'])
        used = set()
        for root in [Path(str(release_path('NATIVE_ROOT', 'local/native') / 'out/dagger')), Path(str(release_path('DAGGER_OUTPUT', 'outputs/dagger') / ''))]:
            for path in [*root.glob('jobs/*.json'), *root.glob('*/jobs/*.json')]:
                row = json.loads(path.read_text())
                if 'seed' in row:
                    used.add(row['seed'])
        self.assertFalse(seeds & (used | blocked | {str(i) for i in range(20)} | {'913', '914'}))
        for seed in seeds:
            self.assertNotEqual(int(hashlib.sha256(seed.encode()).hexdigest(), 16) % 20, 0)
        with Path(str(release_path('DATA_ROOT', 'data') / 'strategic_teacher_v1/training-rooms.jsonl')).open() as stream:
            for line in stream:
                seed = json.loads(line)['dialogue'].split('/')[-2]
                self.assertNotIn(seed, seeds)
        evidence = {'new_seeds': len(seeds), 'excluded_seeds': len(blocked), 'cpu_previous_seeds': len(used), 'overlap': 0}
        batch.write(batch.BASE / 'seed-isolation.json', evidence)

    def test_completed_job_not_restarted(self):
        import os
        import subprocess
        import sys
        root = batch.BASE / 'test-completed'
        job = {'key': 'already-completed'}
        path = root / 'job.json'
        result = root / 'runs/already-completed/result.json'
        batch.write(path, job)
        batch.write(result, {'complete': True})
        before = result.stat().st_mtime_ns
        subprocess.run([sys.executable, str(Path(__file__).with_name('collect.py')), str(path), str(root / 'runs'), 'http://127.0.0.1:1/v1'], check=True, timeout=30, env=os.environ | {'DAGGER_RUNTIME_ROOT': str(batch.RUNTIME), 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
        self.assertEqual(before, result.stat().st_mtime_ns)

    def test_publish_resumes_partial_file(self):
        import tempfile
        from unittest.mock import patch
        from runtime.native.dagger_collect import publish
        with tempfile.TemporaryDirectory(dir=batch.BASE) as folder:
            root = Path(folder)
            local, destination = (root / 'local', root / 'destination')
            source = local / 'rooms/one.json'
            source.parent.mkdir(parents=True)
            source.write_text('{"usable":true}')
            target = destination / 'rooms/one.json'
            target.parent.mkdir(parents=True)
            target.write_text('partial')
            with patch.multiple(publish, LOCAL=local, DEST=destination):
                self.assertEqual(publish.copy(source), 'copied')
                self.assertEqual(source.read_bytes(), target.read_bytes())
                before = target.stat().st_mtime_ns
                self.assertEqual(publish.copy(source), 'cached')
                self.assertEqual(before, target.stat().st_mtime_ns)

    def test_trim_keeps_comparison_and_zero_distance(self):
        import tempfile
        from runtime.native.dagger_collect.trim_artifact import trim
        with tempfile.TemporaryDirectory(dir=batch.BASE) as folder:
            root = Path(folder)
            batch.write(root / 'games.json', [{'win': True, 'terminal_state': {}, 'baseline': None}])
            path = root / 'decisions/one.json'
            batch.write(path, [{'prior_divergence': False, 'net_equal': False, 'steps_since_first_divergence': None, 'compile_audit': {}, 'probabilities': [0.5]}])
            self.assertEqual(trim(root), 1)
            tag = json.loads(path.read_text())[0]
            self.assertEqual(tag['steps_since_first_divergence'], 0)
            self.assertEqual(tag['probabilities'], [0.5])
            self.assertNotIn('compile_audit', tag)
            self.assertNotIn('terminal_state', json.loads((root / 'games.json').read_text())[0])

    def test_service_cards(self):
        from runtime.native.dagger_collect import service
        self.assertEqual(service.module.range(2), [4, 5])
        self.assertEqual(list(service.module.range(0, 2, 2)), [0])
if __name__ == '__main__':
    unittest.main()
