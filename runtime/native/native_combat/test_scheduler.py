"""单进程监控的扩容条件，避免控制器中断后与残留进程叠加。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import monitor


class Scheduler(unittest.TestCase):
    def test_live_llm_never_expands(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(monitor, "ROOT", Path(directory)),
            patch.object(monitor, "identity", return_value="same"),
            patch.object(monitor.subprocess, "Popen") as spawn,
        ):
            monitor.expand_rollout(123, "same")
            spawn.assert_not_called()

    def test_dead_llm_with_incomplete_panel_never_expands(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(monitor, "ROOT", Path(directory)),
            patch.object(monitor, "identity", return_value=None),
            patch.object(monitor.subprocess, "Popen") as spawn,
        ):
            monitor.expand_rollout(123, "past")
            spawn.assert_not_called()

    def test_three_hundred_results_expand_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i in range(300):
                folder = root / "formal/llm" / str(i)
                folder.mkdir(parents=True)
                (folder / "panel-result.json").write_text("{}")
            with (
                patch.object(monitor, "ROOT", root),
                patch.object(monitor, "identity", return_value=None),
                patch.object(
                    monitor.subprocess, "Popen", return_value=SimpleNamespace(pid=456)
                ) as spawn,
            ):
                monitor.expand_rollout(123, "past")
                monitor.expand_rollout(123, "past")
                self.assertEqual(spawn.call_count, 1)
                self.assertEqual((root / "rollout-controller.pid").read_text(), "456\n")
                self.assertTrue((root / "formal/rollout-expanded.json").exists())


if __name__ == "__main__":
    unittest.main()
