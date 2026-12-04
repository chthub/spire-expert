"""实时采集的修复入口：原回路保持不变，奖励标签改为整屏净调用。"""
from release_config import path as release_path
import os
import runpy
import sys
from pathlib import Path
ROOT = Path(os.environ['DAGGER_RUNTIME_ROOT'])
sys.path.insert(0, str(ROOT / 'ours/dagger'))
import replay_checkpoint as bootstrap
RUNTIME_ROOT = bootstrap.ROOT
import teacher
from runtime.native.dagger_collect.rewards_fix import FixedTeacher
if __name__ == '__main__':
    teacher.Teacher = FixedTeacher
    runpy.run_path(str(Path(__file__).with_name('collect.py')), run_name='__main__')
