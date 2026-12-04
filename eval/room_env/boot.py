"""CPU限制与配置化产物目录；不加载其它项目或用户缓存。"""
import os
from release_config import ROOT as PROJECT_ROOT, path

ROOT = path('EVAL_OUTPUT', 'outputs/room-env')
ROOT.mkdir(parents=True, exist_ok=True)
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
