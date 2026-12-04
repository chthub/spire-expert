"""训练过滤与真实房间身份的最小回归。"""
from release_config import path as release_path
import unittest
from collections import Counter
from runtime.native.dagger_collect.fix_training_entry import exclusion_reasons, filter_whole_rooms, room_identity

class TrainingEntryTests(unittest.TestCase):

    def test_minigame(self):
        self.assertEqual(len(exclusion_reasons('MINIGAME', 'model')), 1)
        self.assertEqual(exclusion_reasons('REWARDS', 'model'), [])

    def test_fallback_and_overlap(self):
        self.assertEqual(len(exclusion_reasons('SHOP', 'fallback')), 1)
        self.assertEqual(len(exclusion_reasons('MINIGAME', 'fallback')), 2)

    def test_minigame_excludes_other_pages_in_same_room(self):
        identity = [0, 5, [4, 2]]
        event = {'source_game': 'a', 'room_identity': identity, 'page_type': 'EVENT'}
        mini = {**event, 'page_type': 'MINIGAME', 'training_usable': False}
        other = {**event, 'source_game': 'b'}
        kept, rejected, rooms = filter_whole_rooms([event, other], [mini])
        self.assertEqual(kept, [other])
        self.assertEqual(len(rejected), 2)
        self.assertEqual(len(rooms), 1)
        self.assertFalse(rejected[-1]['training_usable'])

    def test_missing_executor_is_not_fabricated(self):
        self.assertEqual(exclusion_reasons('EVENT', None), [])

    def test_room_ordinal_includes_prior_excluded_call(self):
        visits = Counter()
        first = room_identity({'act': 0, 'floor': 5, 'coord': [4, 2]})
        visits[first] += 1
        same = room_identity({'act': 0, 'floor': 5, 'coord': [4, 2]})
        visits[same] += 1
        self.assertEqual(visits[same], 2)
        self.assertNotEqual(first, room_identity({'act': 1, 'floor': 5, 'coord': [4, 2]}))
        self.assertNotEqual(first, room_identity({'act': 0, 'floor': 6, 'coord': [4, 2]}))
if __name__ == '__main__':
    unittest.main()
