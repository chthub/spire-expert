"""检查点、种子隔离、观察Extra和概率记录的最小回归。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import replay_checkpoint as bootstrap

ROOT = bootstrap.ROOT
from batch import jobs
from collect import validate_training_job
from replay_checkpoint import JsonHost, ReplayHost, canonical, digest


class Tests(unittest.TestCase):
    def test_only_clock_is_excluded(self):
        a = {
            "rng": {"counter": 3},
            "players": [{"hp": 40}],
            "start_time": 1,
            "run_time": 2,
            "save_time": 3,
            "win_time": 4,
        }
        b = {**a, "start_time": 9, "run_time": 10, "save_time": 11, "win_time": 12}
        self.assertEqual(canonical(a), canonical(b))
        self.assertEqual(digest(a), digest(b))
        self.assertNotEqual(digest(a), digest({**b, "rng": {"counter": 4}}))
        self.assertNotEqual(digest(a), digest({**b, "players": [{"hp": 39}]}))

    def test_checkpoint_captures_global_rng(self):
        host = cast(Any, ReplayHost.__new__(ReplayHost))
        host.tape = []
        global_rng = {"counter": 2, "s0": 1, "s1": 2, "s2": 3, "s3": 4}
        host.json = lambda op: (
            global_rng
            if op == "dagger_rng"
            else {"rng": {"shuffle": 1}, "start_time": 3}
        )
        a = host.checkpoint()
        self.assertEqual(a["global_rng"], global_rng)
        global_rng["s0"] = 100
        b = host.checkpoint()
        self.assertNotEqual(a["digest"], b["digest"])

    def test_training_seeds_and_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            entries = [job for job, _ in jobs(Path(folder))]
        self.assertEqual(len(entries), 70)
        self.assertEqual(len({e["seed"] for e in entries}), 70)
        self.assertTrue(all(e["holdout_hash_mod20"] != 0 for e in entries))
        for role in ("DEFECT", "REGENT", "SILENT", "IRONCLAD", "NECROBINDER"):
            proxy = [
                e for e in entries if e["character"] == role and e["cohort"] == "proxy"
            ]
            self.assertEqual(len(proxy), 10)
            self.assertEqual({e["ascension"] for e in proxy}, {0, 5, 10})

    def test_reserved_and_holdout_are_rejected(self):
        for seed in ("0", "19", "R913_900000", "R914_900000", "R800_100000"):
            with self.assertRaises(ValueError):
                validate_training_job({"seed": seed, "character": "DEFECT"})
        import hashlib

        held = next(
            s
            for i in range(900000, 901000)
            if int(hashlib.sha256((s := f"R800_{i}").encode()).hexdigest(), 16) % 20
            == 0
        )
        with self.assertRaises(ValueError):
            validate_training_job({"seed": held, "character": "DEFECT"})

    def test_read_only_observation_keeps_shop_extra(self):
        host = cast(Any, ReplayHost.__new__(ReplayHost))
        host.recording = True
        host.last_observation = SimpleNamespace(
            extra={"shop": {"items": [{"id": "card"}]}}
        )

        def frame(owner, args):
            owner.last_observation = SimpleNamespace(extra=None)
            return owner.last_observation

        with patch.object(JsonHost, "obs", new=frame):
            result = host.obs({"op": "strategic_observation"})
        self.assertEqual(result.extra, {"shop": {"items": [{"id": "card"}]}})

    def test_normal_step_does_not_reuse_old_extra(self):
        host = cast(Any, ReplayHost.__new__(ReplayHost))
        host.recording = True
        host.last_observation = SimpleNamespace(extra={"shop": {"items": [1]}})

        def frame(owner, args):
            owner.last_observation = SimpleNamespace(extra={"shop": {"items": []}})
            return owner.last_observation

        with patch.object(JsonHost, "obs", new=frame):
            result = host.obs({"op": "step", "action": 0})
        self.assertEqual(result.extra, {"shop": {"items": []}})

    def test_replay_does_not_run_probability_hook(self):
        host = ReplayHost.__new__(ReplayHost)
        host.recording = False
        host.last_observation = None
        called = []
        host.step_hook = lambda owner, args: called.append(args)
        with patch.object(JsonHost, "obs", return_value=SimpleNamespace(extra=None)):
            host.obs({"op": "step", "action": 0})
        self.assertEqual(called, [])

    def test_active_step_runs_hook(self):
        host = ReplayHost.__new__(ReplayHost)
        host.recording = True
        host.last_observation = None
        called = []
        host.step_hook = lambda owner, args: called.append(args["action"])
        with patch.object(JsonHost, "obs", return_value=SimpleNamespace(extra=None)):
            host.obs({"op": "step", "action": 3})
        self.assertEqual(called, [3])


if __name__ == "__main__":
    unittest.main()
