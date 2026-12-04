"""Numeric evidence lookup keeps exact values and reports missing claims."""
import json
from release_tools.check_report_numbers import check


def test_exact_ratios_and_percentages(tmp_path):
    results = tmp_path/'results'
    results.mkdir()
    (results/'values.json').write_text(json.dumps({'table':'synthetic','cells':['24/50', '48.0%', '1,234/2,000']}))
    prose = tmp_path/'report.md'
    prose.write_text('胜率48%，24 / 50；1,234/2,000。另有6/50与49%。')
    report = check([prose], results)
    assert report['checked'] == 5
    assert report['matched'] == 3
    assert [r['number'] for r in report['unmatched']] == ['6/50', '49%']
    assert report['numbers'][0]['evidence'][0]['json_pointer'] == '/cells/1'


def test_no_fractional_substring_match(tmp_path):
    (tmp_path/'numbers.json').write_text(json.dumps(['124/500']))
    prose = tmp_path/'report.md'
    prose.write_text('24/50')
    assert check([prose], tmp_path)['matched'] == 0
