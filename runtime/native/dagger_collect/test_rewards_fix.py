"""奖励整屏、自动遗物领取顺序和真实检查点回归。"""
from release_config import path as release_path
import gzip
import json
import os
import sys
import unittest
from pathlib import Path
os.environ.setdefault('DAGGER_RUNTIME_ROOT', str(release_path('NATIVE_ROOT', 'local/native') / ''))
os.environ.update(CUDA_VISIBLE_DEVICES='', LIVE_PROFILE='native', DAGGER_REUSABLE_RESET='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime.native.dagger_collect import rewards_fix as bootstrap
RUNTIME_ROOT = bootstrap.ROOT
from runtime.native.dagger_collect.rewards_fix import FixedTeacher, reward_compile_rows
from sim.strategic_presentation import minimal_arguments
from strategic_net_plan import net_reward_arguments
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))

class RewardFixTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.job = json.loads((BASE / 'jobs.json').read_text())[0]
        cls.teacher = FixedTeacher(cls.job, BASE / 'fix-rewards/test-hosts')

    @classmethod
    def tearDownClass(cls):
        cls.teacher.close()

    def test_full_saved_reward(self):
        self.teacher.job = self.job
        with gzip.open(BASE / 'runs' / self.job['key'] / 'checkpoints/0002.json.gz', 'rt') as stream:
            checkpoint = json.load(stream)
        result = self.teacher.reward_label(checkpoint)
        self.assertTrue(result['usable'], result.get('error'))
        self.assertEqual(result['label'], {'name': '奖励', 'arguments': {'领取': [[2, 3]], '离开': True}})
        self.assertGreaterEqual(len(result['source_actions']), 3)

    def test_saved_automatic_relic_order(self):
        folder = BASE / 'fix-rewards/validation/train-DEFECT-A00-R800_100059'
        self.teacher.job = json.loads((folder / 'job.json').read_text())
        with gzip.open(folder / 'checkpoints/0016.json.gz', 'rt') as stream:
            checkpoint = json.load(stream)
        result = self.teacher.reward_label(checkpoint)
        self.assertTrue(result['usable'], result.get('error'))
        self.assertEqual(result['label'], {'name': '奖励', 'arguments': {'领取': [3, 2, [4, 3]], '离开': True}})
        self.assertTrue(result['native_auto_actions'])
        self.assertIsNone(result['native_auto_actions'][0]['probability'])

    def test_network_keeps_manual_relic_order(self):
        folder = BASE / 'fix-rewards/validation/train-DEFECT-A05-R800_100772'
        self.teacher.job = json.loads((folder / 'job.json').read_text())
        with gzip.open(folder / 'checkpoints/0017.json.gz', 'rt') as stream:
            checkpoint = json.load(stream)
        result = self.teacher.reward_label(checkpoint)
        self.assertTrue(result['usable'], result.get('error'))
        self.assertEqual(result['label'], {'name': '奖励', 'arguments': {'领取': [2, 3, [4, 1]], '离开': True}})
        self.assertEqual(result['native_auto_actions'], [])

    def test_net_order_auto_before_manual(self):
        potion = {'slot': 1, 'kind': 'PotionReward', 'selected': False, 'potion': {'id': 'ENERGY_POTION'}}
        relic = {'slot': 2, 'kind': 'RelicReward', 'selected': False, 'relic': {'id': 'KUNAI'}}
        card = {'slot': 3, 'kind': 'CardReward', 'selected': False}
        entry = {'state': {'run': {'potions': [None], 'relics': []}}, 'public_details': {'reward_items': [potion, relic, card]}}
        rows = [{'step': 0, 'decision': 'REWARDS', 'public_details': {'reward_items': [{**potion, 'selected': True}, {**relic, 'selected': True}]}}, {'step': 1, 'decision': 'CARD_REWARD', 'action': 1, 'state': {'choices': [['card_reward', 'A', 0], ['card_reward', 'B', 0]]}, 'public_details': {'reward_items': [], 'reward_active_slot': 3}}]
        compiled, _, slots = reward_compile_rows(entry, rows, {'run': {'relics': ['KUNAI']}})
        args = net_reward_arguments(entry, compiled, {'potions': ['ENERGY_POTION'], 'relics': ['KUNAI']})
        self.assertEqual(minimal_arguments('奖励', args), {'领取': [3, 2, [4, 2]], '离开': True})
        self.assertEqual(slots, [2])
if __name__ == '__main__':
    unittest.main()
