"""公开迁移汇总的最小回归。"""
import json

import pytest

from release_tools.gap_results import Export, pct, ratio, weighted


def test_weighted_keeps_unknown_bounds_and_negative_values():
    rows = [{'sample_weight': 2, 'net_loss': -.125}, {'sample_weight': 3, 'net_loss': None, 'net_loss_bounds': [0, .125]}]
    result = weighted(rows)
    assert result['population'] == 5
    assert result['weighted_loss_bounds'] == [-.25, .125]
    assert result['mean_loss_bounds'] == [-.05, .025]


def test_rounding_is_one_step_half_up():
    assert pct(1355 / 2684, 0) == '50%'
    assert pct(1355 / 2684) == '50.5%'
    assert '16/20' in ratio(16, 20)
    assert pct(.125) == '12.5%'


def test_export_only_selected_numeric_summary(tmp_path):
    source = {'metrics': {'mean': .4933333, 'ci95': [.46, .52]}, 'private_records': ['not-public']}
    (tmp_path / 'input.json').write_text(json.dumps(source))
    e = Export(tmp_path)
    d = e.load('input.json')
    e.numeric('测试', 'input.json', {'/metrics': d['metrics']})
    e.save(tmp_path, 'out.json')
    text = (tmp_path / 'out.json').read_text()
    assert 'not-public' not in text
    assert str(tmp_path) not in text
    published = json.loads(text)
    assert published['schema'] == 'spire-expert-numeric-tables-v1'
    cell = published['tables'][0]['rows'][0]['cells'][1]
    assert cell['source']['json_pointer'] == '/metrics/mean'
    assert len(cell['source']['sha256']) == 64
    assert len(text) < 20000


def test_negative_loss_fraction_bounds_are_ordered():
    from release_tools.gap_results import fraction_bounds
    assert fraction_bounds([-1, -1], [2, 4]) == [-.5, -.25]
    assert fraction_bounds([-1, 1], [2, 4]) == [-.5, .5]
    assert fraction_bounds([1, 1], [-1, 1]) is None


def test_empty_weighted_group():
    assert weighted([])['weighted_loss_bounds'] == [0, 0]
    assert '无该类' in ratio(0, 0)


def test_nonfinite_export_rejected(tmp_path):
    from release_tools.gap_results import dump
    with pytest.raises(ValueError):
        dump(tmp_path / 'bad.json', {'x': float('nan')})
