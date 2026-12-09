"""晚期结果导出的最小回归核对。"""
import json

from release_tools.late_results import Export, coordinate, enrich_sources, full_rows, percent, reward_counts


def test_percent_half_up():
    assert percent(1631, 2000) == '81.6'


def test_coordinate_nested_repeated_keys():
    text = '{"run": {"act": 2}, "act": 9}'
    location = coordinate(text, '/run/act')
    assert text[location['column'] - 1] == '2'
    assert coordinate('[0, {"n": 3}]', '/1/n')['column'] == 11


def test_reward_counts():
    trace = dict(rooms=[dict(turns=[
        dict(role='user', text='当前决策: 奖励\n'),
        dict(role='assistant', text=json.dumps(dict(name='奖励', arguments={'领取': [[1, 0], [2, 0]], '离开': True}))),
        dict(role='tool', text='无效'),
    ])])
    assert reward_counts(trace) == dict(calls=1, invalid=1, multi=1, leave=1)


def test_full_rows():
    games = {f'{c}-A{a:02}-seed': True for c in ['DEFECT', 'IRONCLAD', 'NECROBINDER', 'REGENT', 'SILENT'] for a in [0, 5, 10]}
    rows = dict(full_rows(games, {k for k in games if '-A10-' in k}))
    assert rows['整局'] == '15/15'
    assert rows['DEFECT/A10'] == '1/1'


def test_summary_coordinate_with_slash_key(tmp_path):
    path = tmp_path / 'result.json'
    path.write_text('{"groups":{"A10/<30%":{"n":138}}}')
    export = Export({'runs': tmp_path})
    export.load(path, ['/groups'])
    export.table('汇总', [('/groups/A10/<30%/n', 138)], ['runs/result.json'], '读取')
    enrich_sources(export.tables, export.groups, export.sources, export.roots)
    source = export.tables[0]['rows'][0]['cells'][1]['source']
    assert source['json_pointer'] == '/groups/A10~1<30%/n'
    assert path.read_text()[source['column'] - 1:].startswith('138')


def test_export_has_only_summary_and_source(tmp_path):
    path = tmp_path / 'result.json'
    path.write_text('{"win":true,"secret":"不导出"}')
    export = Export({'runs': tmp_path})
    assert export.load(path, ['/win'])['win'] is True
    export.table('测试', [('胜局', '1/1')], ['runs/result.json'], '求和')
    assert 'secret' not in json.dumps(export.sources)
    assert '不导出' not in json.dumps(export.tables, ensure_ascii=False)
    assert export.sources['runs/result.json']['fields'][0]['column'] == 8
