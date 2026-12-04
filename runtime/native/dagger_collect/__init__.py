"""模型纠偏采集与整屏奖励重标；源码和运行资源分别定位。"""
import os
import sys
from pathlib import Path
from release_config import path

# 旧采集器的动态模块名保留；只从本仓库导入，运行资源根不参与代码查找。
code = Path(__file__).resolve().parents[1]
for directory in (code, code/'dagger'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
os.environ.setdefault('DAGGER_RUNTIME_ROOT', str(path('NATIVE_ROOT', 'local/native')))
