"""Run in a separate process: the frozen loader permits one network per process."""
from release_config import path as release_path
import gzip
import json
import os
import sys
import unittest
from pathlib import Path
os.environ.setdefault('DAGGER_RUNTIME_ROOT', str(release_path('NATIVE_ROOT', 'local/native') / ''))
os.environ.update(CUDA_VISIBLE_DEVICES='', LIVE_PROFILE='native', DAGGER_REUSABLE_RESET='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime.native.dagger_collect.rewards_fix import FixedTeacher
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))

class RandomRewardExitTests(unittest.TestCase):

    def test_saved_event_reward_stops_before_random_exit(self):
        key = 'v2-SILENT-A00-R802_2000007'
        job = next((j for j in json.loads((BASE / 'jobs.json').read_text()) if j['key'] == key))
        teacher = FixedTeacher(job, BASE / 'fix-rewards/test-random-exit-hosts')
        try:
            with gzip.open(BASE / 'runs' / key / 'checkpoints/0051.json.gz', 'rt') as reader:
                checkpoint = json.load(reader)
            result = teacher.reward_label(checkpoint)
            self.assertTrue(result['usable'], result.get('error'))
            self.assertTrue(result['full_state_equal'])
            self.assertEqual(result['reward_boundary'], 'before_random_reward_exit')
            self.assertEqual(result['label'], {'name': '奖励', 'arguments': {'领取': [[1, 3], [2, 2], [3, 3]]}})
            self.assertTrue(all((action['d'] != 2 for action in result['source_actions'])))
        finally:
            teacher.close()
if __name__ == '__main__':
    unittest.main()
