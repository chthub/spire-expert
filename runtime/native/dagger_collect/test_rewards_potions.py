"""Saved xver checkpoints: drinking is a real tool boundary, not a discard."""
from release_config import path as release_path
import gzip
import json
import os
import sys
import unittest
from pathlib import Path
os.environ.setdefault('DAGGER_RUNTIME_ROOT', str(release_path('NATIVE_ROOT', 'local/native') / ''))
os.environ.update(CUDA_VISIBLE_DEVICES='', LIVE_PROFILE='xver', DAGGER_REUSABLE_RESET='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime.native.dagger_collect.rewards_fix import FixedTeacher
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
KEY = 'v2-IRONCLAD-A10-R803_2000365'

class PotionBoundaryTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        job = next((j for j in json.loads((BASE / 'jobs.json').read_text()) if j['key'] == KEY))
        cls.teacher = FixedTeacher(job, BASE / 'fix-rewards/test-potion-hosts')

    @classmethod
    def tearDownClass(cls):
        cls.teacher.close()

    def label(self, point):
        with gzip.open(BASE / 'runs' / KEY / 'checkpoints' / f'{point:04d}.json.gz', 'rt') as reader:
            checkpoint = json.load(reader)
        return self.teacher.reward_label(checkpoint)

    def test_stop_before_drinking(self):
        for point, take, prefix in [(6, [2], 1), (13, [2, [4, 1]], 2), (14, [2], 1)]:
            with self.subTest(point=point):
                result = self.label(point)
                self.assertTrue(result['usable'], result.get('error'))
                self.assertTrue(result['full_state_equal'])
                self.assertEqual(result['label'], {'name': '奖励', 'arguments': {'领取': take}})
                self.assertEqual(result['matched_source_prefix'], prefix)
                self.assertEqual(result['reward_boundary'], 'before_potion_action')

    def test_first_action_drinks(self):
        result = self.label(53)
        self.assertTrue(result['usable'], result.get('error'))
        self.assertTrue(result['full_state_equal'])
        self.assertEqual(result['label'], {'name': '药水', 'arguments': {'药水': 1}})
        self.assertEqual(result['matched_source_prefix'], 1)

    def test_unmatched_random_reveal_stays_unusable(self):
        result = self.label(17)
        self.assertFalse(result['usable'])
        self.assertFalse(result['full_state_equal'])
        self.assertEqual(result['error'], '奖励净调用与原生整屏终态不同:随机结果已揭晓')
if __name__ == '__main__':
    unittest.main()
