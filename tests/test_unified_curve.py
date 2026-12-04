"""存档曲线的平台判定与SVG回归，不访问GPU。"""

from train.sft.unified_curve_report import plateau, svg


def test_plateau_requires_future_point():
    rows = [
        {"step": 500, "correct": 500, "n": 1000},
        {"step": 1000, "correct": 600, "n": 1000},
        {"step": 1500, "correct": 610, "n": 1000},
    ]
    point = plateau(rows)
    assert point is not None and point["step"] == 1000
    assert plateau(rows[-1:]) is None


def test_late_decline_not_plateau():
    assert plateau([{"correct": 90, "n": 100}, {"correct": 80, "n": 100}]) is None


def test_svg_preserves_denominators(tmp_path):
    target = tmp_path / "curve.svg"
    svg(
        target,
        "曲线",
        [
            (
                "v1",
                [
                    {"step": 0, "tokens": 0, "correct": 4, "n": 10},
                    {"step": 1, "tokens": 100, "correct": 8, "n": 10},
                ],
            )
        ],
    )
    text = target.read_text()
    assert "8/10" in text and "<svg" in text
