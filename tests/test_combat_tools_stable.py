"""稳定复跑：更新计数、监督 token 分母与验证时间点。"""
import math

from train.sft.combat_tools_stable import LR, gradient_scale, schedule, validation_steps
from train.sft.combat_tools_stable_data import grouped_plan


def test_plan_keeps_every_example_without_crossing_epoch():
    lengths = [4096] * 13
    plan = list(grouped_plan(lengths, 2))
    assert [len(group) for group in plan] == [8, 5, 8, 5]
    for i in (0, 2):
        assert sorted(j for group in plan[i:i+2] for micro in group for j in micro) == list(range(13))


def test_gradient_accumulation_uses_shared_token_denominator():
    counts = (10, 1, 17)
    losses = (30, 10, 10)
    denominator = gradient_scale(iter(counts))
    assert denominator == 28
    assert math.isclose(sum(n / denominator for n in losses), sum(losses) / sum(counts))


def test_lr_and_validation_use_optimizer_updates():
    assert math.isclose(schedule(0, 5997, 300), LR / 300)
    assert schedule(299, 5997, 300) == LR
    assert schedule(400, 5997, 300) < LR
    assert schedule(5996, 5997, 300) == 0
    assert len(validation_steps(5997)) == 20
    assert min(validation_steps(5997)) == 300
    assert max(validation_steps(5997)) == 5997
