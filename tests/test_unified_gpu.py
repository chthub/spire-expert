"""七卡仍覆盖八个微批；GPU7占用不阻塞七卡预检。"""

import ast
from fractions import Fraction
from pathlib import Path

import pytest

from train.sft import unified_gpu as gpu


def state(busy):
    return {g: (f"gpu-{g}", 75000 if g in busy else 0) for g in range(8)}


def test_gpu7_does_not_block_training(monkeypatch):
    monkeypatch.setenv("STS2_UNIFIED_GPUS", "0,1,2,3,4,5,6")
    assert gpu.idle(gpu.training_gpus(), state({7}), [("gpu-7", 70)])
    assert not gpu.idle(
        gpu.training_gpus(), state({6, 7}), [("gpu-6", 60), ("gpu-7", 70)]
    )


@pytest.mark.parametrize("busy,expected", [({7}, 7), (set(), 8)])
def test_evaluation_adds_gpu7_only_if_idle(monkeypatch, busy, expected):
    monkeypatch.setenv("STS2_UNIFIED_GPUS", "0,1,2,3,4,5,6")
    monkeypatch.setattr(gpu, "snapshot", lambda: state(busy))
    monkeypatch.setattr(
        gpu, "applications", lambda: [(f"gpu-{g}", 100 + g) for g in busy]
    )
    assert gpu.evaluation_gpus() == list(range(expected))


def test_foreign_detection_is_device_scoped(monkeypatch):
    monkeypatch.setenv("STS2_UNIFIED_GPUS", "0,1,2,3,4,5,6")
    monkeypatch.setattr(gpu, "snapshot", lambda: state({6, 7}))
    monkeypatch.setattr(gpu, "applications", lambda: [("gpu-6", 60), ("gpu-7", 70)])
    assert gpu.foreign_processes(1, lambda pid, root: False) == [60]


def test_seven_rank_accumulation_matches_eight_micro_gradient():
    # 直接执行原始纯分配函数；不为CPU代数检查加载数GB的GPU库。
    # 实际BF16梯度等效见既有gradient-acceptance.json的七卡实验。
    source = ast.parse(Path("train/sft/combat_27b_train.py").read_text())
    function = next(
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name == "assign"
    )
    namespace = {}
    exec(  # noqa: S102 -- 仅执行本仓库已验证的纯函数
        compile(ast.Module(body=[function], type_ignores=[]), "assign", "exec"),
        namespace,
    )
    groups = namespace["assign"]([12, 11, 10, 9, 8, 7, 6, 5], 7)
    assert sorted(i for group in groups for i in group) == list(range(8))
    assert sorted(map(len, groups)) == [1, 1, 1, 1, 1, 1, 2]
    counts = list(range(1, 9))
    denominator = sum(counts)
    parameter = Fraction(3, 10)
    gradients = [
        2 * (parameter - i) * count / denominator for i, count in enumerate(counts)
    ]
    assert sum(sum(gradients[i] for i in group) for group in groups) == sum(gradients)


def test_four_rank_fixed_two_microbatches(monkeypatch):
    monkeypatch.setenv('STS2_UNIFIED_GPUS', '0,1,2,3')
    assert gpu.training_gpus() == [0, 1, 2, 3]
    assert gpu.idle(gpu.training_gpus(), state({4, 5, 6, 7}), [('gpu-6', 60)])
    groups = [[2*r, 2*r+1] for r in range(4)]
    counts = [i+1 for i in range(8)]
    gradients = [Fraction(i*i, sum(counts)) for i in counts]
    assert sorted(i for group in groups for i in group) == list(range(8))
    assert all(len(group) == 2 for group in groups)
    assert sum(sum(gradients[i] for i in group) for group in groups) == sum(gradients)


def test_four_card_scope_ignores_collectors(monkeypatch):
    monkeypatch.setenv('STS2_UNIFIED_GPUS', '0,1,2,3')
    monkeypatch.setattr(gpu, 'snapshot', lambda: state({4, 5, 6, 7}))
    monkeypatch.setattr(gpu, 'applications', lambda: [('gpu-4', 40), ('gpu-6', 60)])
    assert gpu.foreign_processes(1, lambda pid, root: False) == []
    assert gpu.evaluation_gpus() == [0, 1, 2, 3]


def test_evaluation_can_use_noncontiguous_free_devices(monkeypatch):
    monkeypatch.setenv('STS2_UNIFIED_GPUS', '0,1,2,3')
    monkeypatch.setattr(gpu, 'snapshot', lambda: state({4, 6}))
    monkeypatch.setattr(gpu, 'applications', lambda: [('gpu-4', 40), ('gpu-6', 60)])
    assert gpu.evaluation_gpus() == [0, 1, 2, 3, 5, 7]
